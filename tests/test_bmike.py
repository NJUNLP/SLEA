from types import SimpleNamespace

import pytest
import torch

from slea import bmike, memit_write, pipeline, requests, value_opt
from slea.benchmarks import BMIKE_LANGUAGES
from slea.prompts import FEW_SHOT_PREFIXES, LANGUAGES
from slea.report import verify_result


class Batch(dict):
    def to(self, device):
        return Batch({key: value.to(device) for key, value in self.items()})


class Tokenizer:
    bos_token_id = 0
    unk_token_id = None

    def encode(self, text, **kwargs):
        return torch.tensor([[1]])

    def __call__(self, prompts, **kwargs):
        self.prompts = prompts
        return Batch(input_ids=torch.ones(len(prompts), 2, dtype=torch.long),
                     attention_mask=torch.ones(len(prompts), 2, dtype=torch.long))


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(8, 2)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)])
        self.ln_f = torch.nn.Identity()
        self.lm_head = torch.nn.Linear(2, 8, bias=False)
        self.config = SimpleNamespace(hidden_size=2, vocab_size=8)
        self.batch_sizes = []

    def forward(self, input_ids, attention_mask):
        self.batch_sizes.append(len(input_ids))
        return SimpleNamespace(logits=self.lm_head(self.ln_f(self.layers[0](self.embed(input_ids)))))


def test_value_and_alignment_cover_explicit_fifteen_languages(monkeypatch):
    monkeypatch.setattr(value_opt, "find_fact_lookup_idx", lambda *args, **kwargs: 0)
    monkeypatch.setattr(requests, "find_fact_lookup_idx", lambda *args, **kwargs: 0)
    reqs = {lang: {"prompt": "Entity knows", "subject": "Entity", "target_new": "new"} for lang in BMIKE_LANGUAGES}
    hp = SimpleNamespace(device="cpu", layer_module_tmp="layers.{}", lm_head_module="lm_head", ln_f_module="ln_f",
                         v_loss_layer=0, fact_token="subject_last", v_lr=.5, v_num_grad_steps=1,
                         kl_factor=.0625, v_weight_decay=.001, clamp_norm_factor=4)
    model, tokenizer = Model(), Tokenizer()
    target = value_opt.compute_z_multilingual(model, tokenizer, reqs, hp, 0, None)
    assert target.shape == (2,)
    assert model.batch_sizes == [30]
    assert all(tokenizer.prompts[i].startswith(FEW_SHOT_PREFIXES[lang]) for i, lang in enumerate(BMIKE_LANGUAGES))
    rows = requests.build_align_rows(tokenizer, reqs, hp)
    assert [row[0] for row in rows] == BMIKE_LANGUAGES
    assert LANGUAGES == ["en", "zh", "fr", "ja", "de"]


def test_value_anchor_selects_only_the_requested_rewriting_row(monkeypatch):
    monkeypatch.setattr(value_opt, 'find_fact_lookup_idx', lambda *args, **kwargs: 0)

    class RowTokenizer(Tokenizer):
        def __call__(self, prompts, **kwargs):
            ids = torch.arange(len(prompts)).remainder(8).unsqueeze(1).expand(-1, 2)
            return Batch(input_ids=ids, attention_mask=torch.ones_like(ids))

    model, tok = Model(), RowTokenizer()
    reqs = {lang: {'prompt': 'Entity knows', 'subject': 'Entity', 'target_new': 'new'} for lang in LANGUAGES}
    hp = SimpleNamespace(device='cpu', layer_module_tmp='layers.{}', lm_head_module='lm_head', ln_f_module='ln_f',
                         v_loss_layer=0, fact_token='subject_last', v_lr=.5, v_num_grad_steps=1,
                         kl_factor=.0625, v_weight_decay=.001, clamp_norm_factor=4)
    original = {name: value.detach().clone() for name, value in model.named_parameters()}
    expected = model.layers[0](model.embed(torch.tensor([0, 1]))).detach()
    english = value_opt.compute_z_multilingual(model, tok, reqs, hp, 0, None)
    chinese = value_opt.compute_z_multilingual(model, tok, reqs, hp, 0, None, anchor_lang='zh')
    torch.testing.assert_close(english, expected[0], atol=0, rtol=0)
    torch.testing.assert_close(chinese, expected[1], atol=0, rtol=0)
    assert model.batch_sizes == [10, 10]
    for name, value in model.named_parameters():
        torch.testing.assert_close(value, original[name], atol=0, rtol=0)


def test_value_language_subset_is_explicit_not_global(monkeypatch):
    data = {lang: {"prompt": "Entity knows", "subject": "Entity", "target_new": "new"} for lang in BMIKE_LANGUAGES}
    entries = [{"case_id": 7, "eval": data}]
    seen = []

    def optimize(model, tok, reqs, *args):
        seen.append(list(reqs))
        return torch.ones(2)

    monkeypatch.setattr(pipeline, "compute_z_multilingual", optimize)
    monkeypatch.setattr(pipeline, "build_align_rows", lambda tok, reqs, hp: list(reqs))
    monkeypatch.setattr(pipeline, "probe_hidden", lambda model, tok, rows, *args: torch.zeros(len(rows), 2))
    for languages in (LANGUAGES, BMIKE_LANGUAGES):
        hp = SimpleNamespace(value_languages=languages, layers=[0], layer_module_tmp="layers.{}")
        facts = pipeline.fit_values(None, None, entries, hp, {"en": None}, "cpu")
        assert facts[0]["Vw"].shape == (len(languages), 2)
    assert seen == [LANGUAGES, BMIKE_LANGUAGES]
    assert len(LANGUAGES) == 5


def test_fifteen_language_aggregate_and_report():
    row = {"case_id": 1, "lang_results": {}, "prompt_details": {}}
    for index, lang in enumerate(BMIKE_LANGUAGES):
        success = float(index >= 5)
        row["lang_results"][lang] = {"efficacy": success, "generality": success, "locality": success}
        row["prompt_details"][lang] = {
            "edit": {"ll_new": 1. if success else -1., "ll_true": 0.},
            "paraphrases": [{"margin": 1. if success else -1.}],
            "neighbors": [{"pre_prediction": "x", "post_prediction": "x" if success else "y"}],
        }
    result = {"benchmark": "bmike15", "languages": BMIKE_LANGUAGES, "n_edit": 1, "n_eval": 1,
              "per_entry": [row], "aggregate": pipeline.aggregate([row])}
    assert verify_result(result)["mean"]["efficacy"] == pytest.approx(10 / 15)
    result["languages"] = LANGUAGES
    with pytest.raises(ValueError, match="language order"):
        verify_result(result)


@pytest.mark.parametrize("arm,weak,precision", [("slea", 0, "float64"), ("fallback", 1, "float64"),
                                                ("bmike_qp", 0, "float32"), ("mean_protected", 0, "float32")])
def test_bmike_pair_order_and_preservation_precision(monkeypatch, arm, weak, precision):
    generator = torch.Generator().manual_seed(5)
    layers = list(range(5))
    keys = [{layer: torch.randn(15, 16, generator=generator) for layer in layers}]
    matrices = {layer: torch.eye(16, dtype=torch.float64) for layer in layers}
    nb = [{"lens": torch.ones(15, dtype=torch.long), "keys": {
        layer: torch.randn(15, 1, 16, generator=generator).half() for layer in layers}}]
    data = {lang: {"prompt": "Entity knows", "subject": "Entity", "target_new": "new"} for lang in BMIKE_LANGUAGES}
    entries = [{"case_id": 7, "edit": data["en"], "eval": data}]
    facts = [{"target_align": torch.ones(2, dtype=torch.bfloat16), "Vw": torch.arange(30).reshape(15, 2).float(), "delta": torch.ones(2)}]
    hp = SimpleNamespace(layers=layers, tau_weak=2., tau=.05, cap=8, alpha=1., value_languages=BMIKE_LANGUAGES)
    captured = {}
    monkeypatch.setattr(bmike, "opt_key_of", lambda ks, metric: ks[0] / ks[0].norm())

    def current(model, tok, requests, *args):
        captured["requests"] = requests
        return None

    def solve(model, tok, hp, edit, targets, protection, *args):
        captured.update(edit=edit, targets=targets, protection=protection)
        return {}

    monkeypatch.setattr(memit_write, "make_cur_zs_fn", current)
    monkeypatch.setattr(memit_write, "execute_pairs_solve", solve)
    diagnostic = bmike.apply_bmike(None, None, entries, facts, keys, nb, matrices, hp, arm, "cpu")
    assert len(diagnostic["weak_facts"]) == weak
    assert diagnostic["protection_key_precision"] == precision
    assert diagnostic["pins_per_fact"] == [15]
    assert captured["targets"].shape[1] == (15 if weak else 1)
    if weak:
        assert [request["lang"] for request in captured["requests"]] == BMIKE_LANGUAGES
        torch.testing.assert_close(captured["targets"], (facts[0]["Vw"] + facts[0]["delta"]).T)
    else:
        assert [request["lang"] for request in captured["requests"]] == ["en"]


def test_exact_qp_handles_fifteen_constraints():
    from slea.qp import opt_key_of
    identity = torch.eye(15, dtype=torch.float64)
    key = opt_key_of(identity, identity)
    torch.testing.assert_close(key, torch.full((15,), 15 ** -.5, dtype=torch.float64), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('pins', [1, 5, 10])
def test_fused_pins_follow_rank_per_language_and_repeat_last_available(monkeypatch, pins):
    layers, n_lang, slots, width = [7, 8], 15, 2, 16
    generator = torch.Generator().manual_seed(81)
    lengths = torch.tensor([1, 2, 4] * 10)
    neighbor = {'lens': lengths, 'keys': {layer: torch.randn(n_lang * slots, 4, width, generator=generator).half() for layer in layers}}
    scores = torch.tensor([[.2, .8, .4, .6]] * 30)
    monkeypatch.setattr(bmike, 'fire_smap', lambda *args: scores)
    captured = []

    def fuse(keys, metric, stats):
        captured.append(keys.clone())
        return keys.mean(0)

    monkeypatch.setattr(bmike, 'fused_key_of', fuse)
    matrices = {layer: torch.eye(width, dtype=torch.float64) for layer in layers}
    stars = [{layer: torch.ones(width) for layer in layers}]
    protection, diagnostic = bmike.fused_protection([neighbor], stars, matrices, layers, 'cpu', n_lang, pins)
    assert diagnostic['pins_per_fact'] == [slots * pins]
    assert len(captured) == len(layers) * slots * pins
    for slot in range(slots):
        for rank in range(pins):
            selected = diagnostic['fused_source_positions'][0][slot * pins + rank]
            assert len(selected) == n_lang
            for li, (p, position) in enumerate(selected):
                assert p == li * slots + slot
                indices = scores[p, :int(lengths[p])].topk(min(pins, int(lengths[p]))).indices
                assert position == int(indices[min(rank, len(indices) - 1)])
            expected = torch.stack([neighbor['keys'][7][p, t].double() for p, t in selected]).mean(0).float()
            torch.testing.assert_close(protection[7][:, slot * pins + rank], expected)
    assert protection[7].shape == (width, slots * pins)


def test_fused_dispatch_uses_one_shared_edit_and_fifteen_value_languages(monkeypatch):
    generator = torch.Generator().manual_seed(31)
    layers = [7, 8, 9, 10, 11]
    keys = [{layer: torch.randn(15, 16, generator=generator) for layer in layers}]
    matrices = {layer: torch.eye(16, dtype=torch.float64) for layer in layers}
    neighbors = [{'lens': torch.ones(15, dtype=torch.long), 'keys': {layer: torch.randn(15, 1, 16, generator=generator).half() for layer in layers}}]
    data = {lang: {'prompt': 'Entity knows', 'subject': 'Entity', 'target_new': 'new'} for lang in BMIKE_LANGUAGES}
    entries = [{'case_id': 7, 'edit': data['en'], 'eval': data}]
    facts = [{'target_align': torch.ones(2, dtype=torch.bfloat16), 'Vw': torch.zeros(15, 2), 'delta': torch.ones(2)}]
    hp = SimpleNamespace(layers=layers, tau_weak=2., tau=.05, cap=8, alpha=2., pins=5, value_languages=BMIKE_LANGUAGES)
    monkeypatch.setattr(bmike, 'opt_key_of', lambda ks, metric: ks[0] / ks[0].norm())
    monkeypatch.setattr(bmike, 'fused_key_of', lambda ks, metric, stats: ks.mean(0))
    monkeypatch.setattr(memit_write, 'make_cur_zs_fn', lambda *args: None)
    captured = {}

    def solve(model, tok, hp, edit, targets, protection, *args):
        captured.update(edit=edit, targets=targets, protection=protection)
        return {}

    monkeypatch.setattr(memit_write, 'execute_pairs_solve', solve)
    diagnostic = bmike.apply_bmike(None, None, entries, facts, keys, neighbors, matrices, hp, 'fused', 'cpu')
    assert diagnostic['weak_facts'] == [] and diagnostic['edit_pairs'] == 1
    assert diagnostic['pins_per_fact'] == [5]
    assert diagnostic['value_languages'] == BMIKE_LANGUAGES
    assert captured['targets'].dtype == torch.bfloat16
    assert captured['protection'][7].shape == (16, 5)
    assert captured['edit'][7].shape == (16, 1)
    torch.testing.assert_close(captured['protection'][7][:, 0], neighbors[0]['keys'][7][:, 0].double().mean(0).float() * hp.alpha)
