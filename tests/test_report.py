from copy import deepcopy

import pytest

from slea.pipeline import aggregate
from slea.prompts import LANGUAGES
from slea.report import display_score, verify_result


def example_result():
    row = {"case_id": 1, "lang_results": {}, "prompt_details": {}}
    for lang in LANGUAGES:
        row["lang_results"][lang] = {"efficacy": 1., "generality": .5, "locality": .5}
        row["prompt_details"][lang] = {
            "edit": {"ll_new": -1., "ll_true": -2.},
            "paraphrases": [{"success": True, "margin": 1.}, {"success": False, "margin": -1.}],
            "neighbors": [{"pre_prediction": " a", "post_prediction": "a "},
                          {"pre_prediction": "a", "post_prediction": "b"}],
        }
    rows = [row]
    return {"n_edit": 1, "n_eval": 1, "per_entry": rows, "aggregate": aggregate(rows)}


def test_recompute_from_prompt_evidence():
    data = example_result()
    assert verify_result(data)["mean"]["locality"] == .5
    broken = deepcopy(data)
    broken["per_entry"][0]["prompt_details"]["en"]["edit"]["ll_new"] = -3.
    with pytest.raises(ValueError, match="Per-prompt"):
        verify_result(broken)


def test_reject_edit_eval_size_substitution():
    data = example_result()
    data["n_edit"] = 200
    with pytest.raises(ValueError, match="Edit count"):
        verify_result(data)


def test_report_rounding_is_explicit():
    assert display_score(.8055) == "0.806"
    assert display_score(.9225) == "0.923"
    assert display_score(.00648) == "0.006"


def test_heldout_preserves_raw_string_comparison():
    from slea.pipeline import heldout_locality
    data = example_result()
    for lang in LANGUAGES:
        details = data["per_entry"][0]["prompt_details"][lang]
        details["neighbors"] = [{"pre_prediction": "x", "post_prediction": "x"}] * 5 + [
            {"pre_prediction": " x", "post_prediction": "x"}] * 5
        data["per_entry"][0]["lang_results"][lang]["locality"] = 1.
    data["aggregate"] = aggregate(data["per_entry"])
    data["heldout_locality"] = heldout_locality(data["per_entry"])
    assert data["heldout_locality"] == {lang: 0. for lang in LANGUAGES}
    verify_result(data)
    data["heldout_locality"]["en"] = 1.
    with pytest.raises(ValueError, match="Held-out"):
        verify_result(data)


@pytest.mark.parametrize("full_precision", [False, True])
def test_csv_precision_protocol_and_hashes(tmp_path, monkeypatch, capsys, full_precision):
    import csv
    import io
    import sys
    from slea.report import main
    result = example_result()
    result.update(run_id="sample", condition="slea", result_origin="new_execution", heldout_locality=dict.fromkeys(LANGUAGES, .123456789))
    result["aggregate"]["mean"]["efficacy"] = .9123456789
    manifest = {"config": {"model_id": "test-model", "protection_split": "half", "context_seed": 4},
                "seconds": 1.25, "code_sha256": "source"}
    monkeypatch.setattr("slea.report.load_run", lambda path: (result, manifest))
    monkeypatch.setattr("slea.report.sha256_file", lambda path: path.name + "-hash")
    argv = ["report", str(tmp_path / "result.json")]
    monkeypatch.setattr(sys, "argv", argv + (["--full-precision"] if full_precision else []))
    main()
    row, = csv.DictReader(io.StringIO(capsys.readouterr().out))
    if full_precision:
        assert row["efficacy"] == "0.9123456789"
        assert row["model_id"] == "test-model" and row["benchmark"] == "multi_counterfact"
        assert row["protection_split"] == "half" and row["context_seed"] == "4"
        assert float(row["heldout_raw_locality"]) == pytest.approx(.123456789)
        assert row["result_sha256"] == "result.json-hash" and row["manifest_sha256"] == "manifest.json-hash"
        assert row["languages"] == row["value_languages"] == ";".join(LANGUAGES)
    else:
        assert row["efficacy"] == "0.912" and "result_sha256" not in row
