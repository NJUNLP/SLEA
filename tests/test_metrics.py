from types import SimpleNamespace

import torch

from slea.metrics import compute_token_log_likelihood, compute_locality, wrap_qa_prompt


class Tokenizer:
    def __call__(self, text, **kwargs):
        ids = [int(x) for x in text.split()]
        return {"input_ids": torch.tensor([ids])}

    def decode(self, ids, **kwargs):
        return " answer "


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, ids):
        logits = torch.tensor([0., 1., 2., 3.]).expand(1, ids.shape[1], 4)
        return SimpleNamespace(logits=logits)


def test_log_likelihood_is_sum_not_length_normalized():
    actual = compute_token_log_likelihood(Model(), Tokenizer(), "1 2", "2 3", "cpu")
    expected = torch.log_softmax(torch.tensor([0., 1., 2., 3.]), -1)[torch.tensor([2, 3])].sum().item()
    assert actual == expected


def test_locality_compares_stripped_decoded_strings():
    score = compute_locality(Model(), Tokenizer(), ["1 2"], ["answer"], "cpu", use_few_shot=False)
    assert score["locality"] == 1
    assert score["per_prompt"][0]["post_prediction"] == " answer "


def test_language_specific_two_shot():
    for lang, suffix in {"en": "\nA:", "zh": "\n答：", "fr": "\nR :", "ja": "\n回答：", "de": "\nA:"}.items():
        assert wrap_qa_prompt("example", lang=lang).endswith("example" + suffix)
