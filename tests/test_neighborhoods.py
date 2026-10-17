from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from slea.artifacts import digest_json
from slea.neighborhoods import build_n_eval, evaluation_entries, extract_span, rel_signature
from slea.pipeline import aggregate
from slea.prompts import LANGUAGES
from slea.report import verify_result


def source_entries():
    entries = []
    for index, subject in enumerate(("Alpha", "Bravo", "Charlie", "Delta")):
        languages = {}
        for lang in LANGUAGES:
            prompt = "capital of " + subject
            neighbors = (["Paris的首都", "Rome的首都"] if lang == "zh" else
                         ["Parisの首都", "Romeの首都"] if lang == "ja" else
                         ["capital of Paris", "capital of Rome"])
            languages[lang] = {"subject": subject, "prompt": prompt, "target_new": "new", "target_true": "old",
                               "rephrase_prompts": ["where is " + subject], "locality_prompts": neighbors * 5}
        entries.append({"case_id": [19, 3, 11, 7][index], "edit": dict(languages["en"]), "eval": languages})
    return entries


def fresh_result():
    source = source_entries()
    prompts, stats = build_n_eval(source)
    entries, record = evaluation_entries(source, prompts, 2, 1)
    identity = {"source_entries_sha256": digest_json(source), "source_fact_count": len(source),
                "seed": 20260721, "n_per_lang": 10, "code_sha256": "test-code", "dataset_assets": {}}
    record.update(protocol="local_string_disjoint_original_protection", empty_locality=1.0,
                  requested_per_language=10, seed=20260721, generator_stats=stats, generator_identity=identity,
                  source_full_entries_sha256=identity["source_entries_sha256"], source_fact_count=len(source), selection_offset=1)
    rows = []
    for entry in entries:
        row = {"case_id": entry["case_id"], "lang_results": {}, "prompt_details": {}}
        for lang in LANGUAGES:
            row["lang_results"][lang] = {"efficacy": 1., "generality": 1., "locality": 1.}
            row["prompt_details"][lang] = {
                "edit": {"ll_new": -1., "ll_true": -2.}, "paraphrases": [{"margin": 1.}],
                "neighbors": [{"prompt": prompt, "pre_prediction": "x", "post_prediction": "x"}
                              for prompt in entry["eval"][lang]["locality_prompts"]]}
        rows.append(row)
    return {"n_edit": 2, "n_eval": 2, "per_entry": rows, "aggregate": aggregate(rows),
            "evaluation_neighborhood": "fresh", "fresh_neighborhoods": record}


def test_fresh_builder_preserves_local_scope_rng_and_offset():
    source = source_entries()
    before = deepcopy(source)
    prompts, stats = build_n_eval(source)
    assert (prompts, stats) == build_n_eval(source)
    entries, record = evaluation_entries(source, prompts, 2, 1)
    assert source == before
    assert [entry["case_id"] for entry in entries] == [3, 11]
    assert entries[0]["eval"]["en"]["locality_prompts"] == prompts[1]["en"]
    assert record["summary"]["overlap"] == stats["overlap"] == 0
    assert record["summary"]["short"] > 0
    assert any("Alpha" in prompt for prompt in prompts[1]["en"])
    assert rel_signature("  CAPITAL of Alpha", "Alpha") == "capital of {}"


@pytest.mark.parametrize("lang,prompt,expected", [
    ("en", "capital of New York", "New York"), ("de", "Die Sprache", None),
    ("zh", "巴黎的首都", "巴黎"), ("ja", "東京の首都", "東京"), ("fr", "no capital entity", None)])
def test_entity_span_heuristics(lang, prompt, expected):
    span = extract_span(prompt, lang)
    assert (prompt[slice(*span)] if span else None) == expected


def test_empty_groups_score_one_only_with_evidence():
    data = fresh_result()
    row = data["per_entry"][0]
    group = data["fresh_neighborhoods"]["groups"][0]
    count = len(group["languages"]["en"]["evaluation_prompts"])
    group["languages"]["en"]["evaluation_prompts"] = []
    row["prompt_details"]["en"]["neighbors"] = []
    record = data["fresh_neighborhoods"]
    record["selected_prompt_sha256"] = digest_json(record["groups"])
    record["summary"]["total"] -= count
    record["summary"]["empty"] += 1
    assert verify_result(data)["mean"]["locality"] == 1.
    row["lang_results"]["en"]["locality"] = 0.
    with pytest.raises(ValueError, match="Per-prompt"):
        verify_result(data)
    del data["evaluation_neighborhood"], data["fresh_neighborhoods"]
    with pytest.raises(ValueError, match="Empty locality"):
        verify_result(data)


@pytest.mark.parametrize("corruption", ["prompt", "overlap", "count", "ids", "label"])
def test_report_rejects_fresh_evidence_substitution(corruption):
    data = fresh_result()
    verify_result(data)
    record = data["fresh_neighborhoods"]
    if corruption == "prompt":
        data["per_entry"][0]["prompt_details"]["en"]["neighbors"][0]["prompt"] = "substituted"
    elif corruption == "overlap":
        group = record["groups"][0]["languages"]["en"]
        group["evaluation_prompts"][0] = group["protection_prompts"][0]
        record["selected_prompt_sha256"] = digest_json(record["groups"])
    elif corruption == "count":
        record["summary"]["empty"] += 1
    elif corruption == "ids":
        record["groups"][0]["case_id"] = 999
    else:
        data["evaluation_neighborhood"] = "original"
    with pytest.raises(ValueError):
        verify_result(data)


@pytest.mark.parametrize("corruption", ["source", "bounds", "missing", "unbound"])
def test_report_requires_bound_full_source_identity(tmp_path, corruption):
    import json
    from slea.report import load_run

    result = fresh_result()
    result["run_id"] = "test"
    record = result["fresh_neighborhoods"]
    manifest = {"status": "completed", "weights_restored": True, "run_id": "test", "case_ids": [3, 11],
                "config": {"evaluation_neighborhood": "fresh", "neighbor_seed": 20260721, "offset": 1},
                "evaluation_prompt_sha256": record["selected_prompt_sha256"], "code_sha256": "test-code", "assets": {},
                "cache_events": [{"name": "fresh_neighbors", "artifact_identity_sha256": digest_json(record["generator_identity"])}]}
    path = tmp_path / "result.json"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    path.write_text(json.dumps(result))
    load_run(path)
    if corruption == "source":
        record["source_full_entries_sha256"] = "substitute"
    elif corruption == "bounds":
        record["source_fact_count"] = record["generator_identity"]["source_fact_count"] = 1
    elif corruption == "missing":
        del record["source_full_entries_sha256"], record["source_fact_count"]
    else:
        record["source_full_entries_sha256"] = record["generator_identity"]["source_entries_sha256"] = "substitute"
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        load_run(path)


def test_no_templates_preserves_empty_group_convention():
    entries = source_entries()[:1]
    for lang in LANGUAGES:
        entries[0]["eval"][lang]["locality_prompts"] = ["lowercase"] * 10
    prompts, stats = build_n_eval(entries)
    assert all(not group for group in prompts[0].values())
    assert stats["short"] == 5 and stats["total"] == 0


@pytest.mark.parametrize("arm", ["en_key", "en_protected"])
def test_runner_edits_original_neighborhood_and_evaluates_fresh(tmp_path, monkeypatch, arm):
    import sys
    import yaml
    from slea import pipeline, run

    source = source_entries()
    selected = source[:2]
    paths = {key: tmp_path / key for key in ("model", "dataset", "covariance_dir", "cache_root", "output_root")}
    for path in paths.values():
        path.mkdir()
    config = {"model_id": "Qwen/Qwen3-8B-Base", "layers": [7, 8, 9, 10, 11], "v_loss_layer": 35,
              "fact_token": "subject_last", "rewrite_module_tmp": "layer.{}", "n": 2, "offset": 0,
              "seed": 20261014, "mom2_update_weight": 15000, "alpha": 1., "tau": .05, "cap": 8}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(run, "load_paths", lambda path: paths)
    monkeypatch.setattr(run, "load_entries", lambda path, n, offset=0: source if n is None else source[offset:offset + n])
    monkeypatch.setattr(run, "identify_assets", lambda *args: {"dataset/test/data": "hash"})
    inputs = {"contexts": {}, "phase_a": [{"case_id": entry["case_id"], "Vw": torch.zeros(5, 2)} for entry in selected],
              "keys": [None, None], "neighbors": ["original-one", "original-two"],
              "pre_predictions": {str(entry["case_id"]): {} for entry in selected}}
    prepared = SimpleNamespace(manifest={"run_id": "prepare", "code_sha256": "source"}, events=[], get=inputs.__getitem__, resample_contexts=False)
    monkeypatch.setattr(run, "PreparedInputs", lambda *args, **kwargs: prepared)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "mock")
    monkeypatch.setattr(pipeline, "load_model", lambda *args: (SimpleNamespace(config=SimpleNamespace(_attn_implementation="mock")), None))
    monkeypatch.setattr(pipeline, "load_covariances", lambda path, hp: {f"layer.{layer}": torch.eye(2) for layer in config["layers"]})
    observed = []
    def pre_predictions(model, tok, entries, device):
        observed.append("pre")
        assert entries != selected
        return {str(entry["case_id"]): {lang: ["before"] * len(entry["eval"][lang]["locality_prompts"])
                                        for lang in LANGUAGES} for entry in entries}
    monkeypatch.setattr(pipeline, "pre_predictions", pre_predictions)
    monkeypatch.setattr(run.memit_write, "snapshot_weights", lambda *args: {})
    def edit_variant(model, tok, entries, facts, keys, neighbors, *args):
        assert observed == ["pre"] and entries == selected and neighbors == inputs["neighbors"]
        observed.append("edit")
        return {"pins_per_fact": [1, 1]}
    monkeypatch.setattr(run, "apply_variant", edit_variant)
    def targets(entries, *args):
        assert observed == ["pre"] and entries == selected
        observed.append("edit")
        return [], torch.zeros(2, 2), []
    monkeypatch.setattr(pipeline, "baseline_targets", targets)
    monkeypatch.setattr(run.memit_write, "apply_zs_write", lambda *args: None)
    def evaluate(model, tok, entries, pre, device):
        assert observed == ["pre", "edit"] and entries != selected
        assert selected == source[:2]
        observed.append("evaluate")
        return {"aggregate": {"mean": {"locality": 1.}}, "per_entry": []}
    monkeypatch.setattr(pipeline, "evaluate", evaluate)
    monkeypatch.setattr(pipeline, "restore_and_verify", lambda *args: observed.append("restored"))
    monkeypatch.setattr(sys, "argv", ["run", "--config", str(config_path), "--paths", str(tmp_path / "paths.yaml"),
                                    "--prepared-run", str(tmp_path / "prepare"), "--arm", arm, "--device", "cpu",
                                    "--evaluation-neighborhood", "fresh", "--run-id", "test"])
    run.main()
    assert observed == ["pre", "edit", "evaluate", "restored"]
