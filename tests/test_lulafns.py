from types import SimpleNamespace

import torch
from transformers import BatchEncoding

from slea.lulafns import (
    CachedDelta,
    GateDeltaPatch,
    SubjectDeltaCache,
    collect_lafn_masks,
    optimize_lafn_delta,
    subject_last_index,
)


class TinyTokenizer:
    """Whitespace tokenizer sufficient for LU-LAFNs structural tests."""

    def __init__(self):
        self.vocab = {"<pad>": 0, "S": 1, "A": 2, "B": 3, "T": 4, "is": 5, "a": 6, "x": 7}

    def encode(self, text, **_kwargs):
        return [self.vocab.setdefault(token, len(self.vocab)) for token in text.split()]

    def decode(self, ids, **_kwargs):
        reverse = {value: key for key, value in self.vocab.items()}
        return " ".join(reverse[int(index)] for index in ids)

    def __call__(self, text, return_tensors=None, padding=False, **_kwargs):
        rows = [text] if isinstance(text, str) else list(text)
        ids = [self.encode(row) for row in rows]
        width = max(len(row) for row in ids)
        data = torch.tensor([row + [0] * (width - len(row)) for row in ids], dtype=torch.long)
        attention = data.ne(0).long()
        if return_tensors == "pt":
            return BatchEncoding({"input_ids": data, "attention_mask": attention})
        return {"input_ids": ids[0] if isinstance(text, str) else ids}


class TinyMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(2, 3, bias=False)
        self.up_proj = torch.nn.Linear(2, 3, bias=False)
        self.down_proj = torch.nn.Linear(3, 2, bias=False)
        self.act_fn = torch.nn.ReLU()
        with torch.no_grad():
            self.gate_proj.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [1., -1.]]))
            self.up_proj.weight.fill_(0.5)
            self.down_proj.weight.fill_(0.25)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class TinyLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = TinyMLP()


class TinyCore(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([TinyLayer()])


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(32, 2)
        self.model = TinyCore()
        self.lm_head = torch.nn.Linear(2, 32, bias=False)
        self.config = SimpleNamespace(intermediate_size=3)
        with torch.no_grad():
            self.embedding.weight.fill_(1.0)
            self.embedding.weight[2] = torch.tensor([2.0, 0.0])
            self.embedding.weight[3] = torch.tensor([1.0, 1.0])

    def forward(self, input_ids, attention_mask=None):
        hidden = self.embedding(input_ids)
        for layer in self.model.layers:
            hidden = layer.mlp(hidden)
        return SimpleNamespace(logits=self.lm_head(hidden))


def test_strict_lafn_intersection_counts_every_token():
    model, tok = TinyModel(), TinyTokenizer()
    masks, diagnostic = collect_lafn_masks(
        model, tok, {"en": ["A A"], "zh": ["B B"]}, layers=[0], beta=0.0, batch_size=1,
    )
    # Neuron 0 fires in both languages; neuron 1 only in zh; neuron 2 in en only.
    assert masks[0].tolist() == [True, False, False]
    assert diagnostic["strict"]["0"]["selected"] == 1
    assert diagnostic["per_language"]["en"]["0"]["max_token_count"] == 2


def test_subject_cache_is_fail_closed_on_collision():
    one = CachedDelta(1, ("Alice", "艾丽斯"), {0: torch.ones(3)})
    two = CachedDelta(2, ("Alice B",), {0: torch.ones(3)})
    cache = SubjectDeltaCache([one, two])
    assert cache.route("艾丽斯 is here").status == "hit"
    assert cache.route("Nobody here").status == "miss"
    route = cache.route("Alice B is here")
    assert route.status == "collision"
    assert route.entry is None


def test_gate_patch_changes_only_a_matched_call_and_restores_forward():
    model, tok = TinyModel(), TinyTokenizer()
    ids = tok("S A", return_tensors="pt")
    baseline = model(**ids).logits.detach().clone()
    original = model.model.layers[0].mlp.forward
    index = subject_last_index(tok, "S A", "S")
    with GateDeltaPatch(model, {0: torch.tensor([1., 0., 0.])}, [index]):
        changed = model(**ids).logits.detach().clone()
    restored = model(**ids).logits.detach().clone()
    assert not torch.equal(baseline, changed)
    assert torch.equal(baseline, restored)
    assert model.model.layers[0].mlp.forward.__func__ is original.__func__
    assert "forward" not in model.model.layers[0].mlp.__dict__


def test_masked_delta_remains_zero_outside_lafns():
    model, tok = TinyModel(), TinyTokenizer()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    deltas, audit = optimize_lafn_delta(
        model,
        tok,
        {"en": {"prompt": "S A", "subject": "S", "target_new": "T"}},
        {0: torch.tensor([True, False, False])},
        {"en": ["{}", "x {}", "A {}", "B {}", "is {}"]},
        {"en": "{} is"},
        v_num_grad_steps=2,
        stop_loss=-1.0,
    )
    assert audit["history"]
    assert torch.count_nonzero(deltas[0][1:]) == 0
