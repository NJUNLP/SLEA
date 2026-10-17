import pytest
import torch

from slea.pipeline import aggregate
from slea.prompts import LANGUAGES
from slea.qa import aggregate_qa, alias_scores, evaluate_qa, normalize_answer, verify_qa
from slea.report import display_score, verify_result


def test_alias_contains_normalization_and_empty_aliases():
    assert normalize_answer(" New\n York \t") == "newyork"
    assert alias_scores("It is NEW\nYORK", "New York", "Old", [""], ["   "]) == {"qa_e": 1., "qa_o": 0.}
    assert alias_scores("prefixAliasSuffix", "New", "Old", ["Alias"], ["Alias"]) == {"qa_e": 1., "qa_o": 1.}
    assert alias_scores("Nothing", "", "", [" "], []) == {"qa_e": 0., "qa_o": 0.}


def test_greedy_qa_scores_continuation_not_prompt():
    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        eos_token_id = 0

        def __call__(self, prompts, **kwargs):
            assert kwargs == {"return_tensors": "pt", "add_special_tokens": False}
            return Batch(input_ids=torch.tensor([[1, 2]]), attention_mask=torch.tensor([[1, 1]]))

        def decode(self, tokens, **kwargs):
            assert tokens.tolist() == [3, 4]
            assert kwargs == {"skip_special_tokens": True}
            return "the ALIAS"

    class Model:
        def generate(self, **kwargs):
            assert kwargs["max_new_tokens"] == 20
            assert kwargs["do_sample"] is False
            assert kwargs["pad_token_id"] == 0
            return torch.tensor([[1, 2, 3, 4]])

    entry = {"case_id": 7, "eval": {}, "mlake": {}}
    for lang in LANGUAGES:
        entry["eval"][lang] = {"prompt": "Entity?", "target_new": "new", "target_true": "old"}
        entry["mlake"][lang] = {"e_aliases": ["alias"], "o_aliases": []}
    result = evaluate_qa(Model(), Tokenizer(), [entry], "cpu")
    assert verify_qa(result, [7])["mean"] == {"qa_e": 1., "qa_o": 0.}
    result["per_entry"][0]["prompt_details"]["en"]["continuation"] = "old"
    with pytest.raises(ValueError, match="continuations"):
        verify_qa(result, [7])


def test_mlake_report_generality_is_not_applicable():
    row = {"case_id": 1, "lang_results": {}, "prompt_details": {}}
    qa_row = {"case_id": 1, "lang_results": {}, "prompt_details": {}}
    for lang in LANGUAGES:
        row["lang_results"][lang] = {"efficacy": 1., "generality": None, "locality": 1.}
        row["prompt_details"][lang] = {
            "edit": {"ll_new": -1., "ll_true": -2.}, "paraphrases": [],
            "neighbors": [{"pre_prediction": " x", "post_prediction": "x"}],
        }
        detail = {"continuation": "new", "target_new": "new", "target_true": "old", "new_aliases": [], "old_aliases": []}
        qa_row["prompt_details"][lang] = detail
        qa_row["lang_results"][lang] = alias_scores(**detail)
    result = {"benchmark": "mlake", "n_edit": 1, "n_eval": 1, "per_entry": [row], "aggregate": aggregate([row]),
              "qa": {"aggregate": aggregate_qa([qa_row]), "per_entry": [qa_row]}}
    assert verify_result(result)["mean"]["generality"] is None
    assert display_score(None) == "N/A"
    row["lang_results"]["en"]["generality"] = 0.
    with pytest.raises(ValueError, match="Per-prompt"):
        verify_result(result)
