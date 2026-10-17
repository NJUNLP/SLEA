import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml

from slea.artifacts import Cache, digest_json, write_json
from slea.prepared import KINDS
from slea.prompts import LANGUAGES
from slea.value_geometry import analyze_values, main


def values(n=24, width=32):
    generator = torch.Generator().manual_seed(73)
    hidden = torch.randn(n, 5, width, generator=generator)
    delta = torch.randn(n, width, generator=generator) * 2
    return [{"case_id": i + 10, "Vw": hidden[i], "delta": delta[i],
             "target_align": hidden[i, 0] + delta[i]} for i in range(n)]


def test_geometry_preserves_centering_and_global_language_subspace():
    facts = values()
    result = analyze_values(facts)
    delta = torch.stack([row["delta"] for row in facts])
    hidden = torch.stack([row["Vw"] for row in facts])
    singular = torch.linalg.svdvals(delta - delta.mean(0, keepdim=True))
    expected = torch.cumsum(singular.square(), 0) / singular.square().sum()
    assert np.allclose(result["delta_svd"]["cumvar"], expected[:20], atol=1e-6, rtol=0)
    means = hidden.mean(0)
    basis = torch.linalg.svd(means - means.mean(0, keepdim=True), full_matrices=False)[2][:4]
    fraction = (delta @ basis.T).square().sum(1) / delta.square().sum(1)
    assert np.allclose(result["frac_lang"], fraction, atol=1e-6, rtol=0)
    assert result["rel_norm"] == (delta.norm(dim=1) / hidden[:, 0].norm(dim=1)).tolist()
    assert len(result["r2_joint_devs"]) == len(facts)
    assert set(result["alpha_per_lang"]) == set(LANGUAGES[1:])


def test_geometry_is_cpu_float32_and_does_not_modify_inputs():
    facts = values(2)
    before = copy.deepcopy(facts)
    result = analyze_values(facts)
    assert len(result["delta_svd"]["cumvar"]) == 2
    for fact, original in zip(facts, before):
        for key in ("Vw", "delta", "target_align"):
            assert torch.equal(fact[key], original[key])
    target = facts[0]["target_align"]
    offset = facts[0]["delta"]
    expected = float(offset @ target / (offset.norm() * target.norm() + 1e-12))
    assert result["cos_delta_target"][0] == expected


@pytest.mark.parametrize("invalid", ["single", "rows", "reconstruction", "nonfinite", "zero", "constant"])
def test_geometry_rejects_invalid_values(invalid):
    facts = values(3)
    if invalid == "single":
        facts = facts[:1]
    elif invalid == "rows":
        for fact in facts:
            fact["Vw"] = fact["Vw"][:4]
    elif invalid == "reconstruction":
        facts[0]["target_align"] += 1
    elif invalid == "nonfinite":
        facts[0]["delta"][0] = float("nan")
    elif invalid == "zero":
        facts[0]["delta"].zero_()
        facts[0]["target_align"] = facts[0]["Vw"][0].clone()
    else:
        for fact in facts:
            fact["delta"] = facts[0]["delta"].clone()
            fact["target_align"] = fact["Vw"][0] + fact["delta"]
    with pytest.raises(ValueError):
        analyze_values(facts)


def test_cli_validates_artifact_and_never_overwrites(tmp_path, monkeypatch):
    paths = {key: str(tmp_path / key) for key in ("model", "dataset", "covariance_dir", "cache_root", "output_root")}
    for path in paths.values():
        Path(path).mkdir()
    paths["read_only_roots"] = []
    paths_file = tmp_path / "paths.yaml"
    paths_file.write_text(yaml.safe_dump(paths))
    facts = values(3)
    entries = [{"case_id": fact["case_id"]} for fact in facts]
    config = {"model_id": "Qwen/Qwen3-8B-Base", "layers": [7, 8, 9, 10, 11], "n": 3, "offset": 0}
    assets = {"model": "test-hash"}
    identity = {"config": config, "case_ids": [row["case_id"] for row in entries],
                "entries_sha256": digest_json(entries), "assets": assets, "code_sha256": "test-source"}
    cache = Cache(tmp_path / "cache_root/artifacts", identity)
    for kind in KINDS:
        cache.get(kind, lambda: facts)
    run = tmp_path / "output_root/prepare"
    run.mkdir()
    write_json(run / "manifest.json", {**identity, "run_id": "prepare", "status": "prepared", "cache_events": cache.events})
    monkeypatch.setattr("slea.value_geometry.load_entries", lambda *args: entries)
    monkeypatch.setattr("slea.value_geometry.identify_assets", lambda *args: assets)
    output = tmp_path / "output_root/geometry.json"
    monkeypatch.setattr(sys, "argv", ["value_geometry", "--run", str(run), "--paths", str(paths_file), "--output", str(output)])
    main()
    result = json.loads(output.read_text())
    assert result["case_ids"] == identity["case_ids"]
    assert result["summary"]["centered_svd_rank"] == 3
    assert len(result["input_artifacts"]) == 1
    assert result["input_artifacts"][0]["name"] == "phase_a"
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        main()
    assert output.read_bytes() == before
    monkeypatch.setattr(sys, "argv", ["value_geometry", "--run", str(run), "--paths", str(paths_file), "--output", str(tmp_path / "outside.json")])
    with pytest.raises(ValueError, match="external output root"):
        main()


def weighted_values(facts):
    generator = torch.Generator().manual_seed(109)
    n, width = len(facts), facts[0]["delta"].numel()
    weights = torch.softmax(torch.randn(n, 5, generator=generator), dim=1).tolist()
    result = {}
    for mode in ("qp_nllkl", "qpcomb"):
        records = []
        for fact in facts:
            field, shape = ("deltas", (5, width)) if mode == "qpcomb" else ("delta", (width,))
            records.append({"case_id": fact["case_id"], "Vw0": fact["Vw"][0].clone(),
                            field: torch.randn(*shape, generator=generator)})
        result[mode] = {"records": records, "weights": weights, "weights_last": weights,
                        "mode": mode, "languages": LANGUAGES}
    return result


def test_weighted_geometry_reconstructs_offsets_and_targets():
    from slea.value_geometry import analyze_weighted_values, weighted_cosine
    facts = values(4)
    weighted = weighted_values(facts)
    before = copy.deepcopy(weighted)
    result = analyze_weighted_values(facts, weighted, [0, 1, 2, 3])
    offsets = torch.stack([r["deltas"] for r in weighted["qpcomb"]["records"]])
    common = offsets.mean(1)
    assert result["exp2_norms"]["mean_norm_common"] == float(common.norm(dim=1).mean())
    weights = torch.tensor(weighted["qpcomb"]["weights"])
    for i, fact in enumerate(facts):
        target = fact["Vw"][0] + (weights[i, :, None] * offsets[i]).sum(0)
        assert result["exp3"]["cos_comb_mean"][i] == weighted_cosine(target, fact["target_align"])
        assert result["exp2"]["cos_common_mean"][i] == weighted_cosine(common[i], fact["delta"])
    assert len(result["exp2"]["common_over_l"]) == 20
    assert len(result["exp2"]["pair_cos"]) == 10
    for mode in weighted:
        field = "deltas" if mode == "qpcomb" else "delta"
        assert all(torch.equal(a[field], b[field]) for a, b in zip(weighted[mode]["records"], before[mode]["records"]))


@pytest.mark.parametrize("invalid", ["mode", "ids", "anchor", "nonfinite", "shape", "weights", "worst"])
def test_weighted_geometry_rejects_incompatible_inputs(invalid):
    from slea.value_geometry import analyze_weighted_values
    facts = values(3)
    weighted = weighted_values(facts)
    worst = [0, 1, 2]
    if invalid == "mode":
        weighted.pop("qpcomb")
    elif invalid == "ids":
        weighted["qp_nllkl"]["records"].reverse()
    elif invalid == "anchor":
        weighted["qp_nllkl"]["records"][0]["Vw0"] += 1
    elif invalid == "nonfinite":
        weighted["qp_nllkl"]["records"][0]["delta"][0] = float("nan")
    elif invalid == "shape":
        weighted["qpcomb"]["weights"] = [[0.2] * 4] * 3
    elif invalid == "weights":
        weighted["qp_nllkl"]["weights"] = [[0.2] * 5] * 3
    else:
        worst[0] = 5
    with pytest.raises(ValueError):
        analyze_weighted_values(facts, weighted, worst)


def test_worst_language_matches_per_fact_metric_calculation():
    from slea.value_geometry import mean_key_worst_languages
    generator = torch.Generator().manual_seed(82)
    keys = [{11: torch.randn(5, 16, generator=generator)} for _ in range(8)]
    factor = torch.randn(16, 16, generator=generator, dtype=torch.float64)
    matrix = factor @ factor.T + torch.eye(16)
    expected = []
    for fact in keys:
        K = fact[11].double()
        mean = K.mean(0)
        normalized = mean / torch.sqrt(mean @ matrix @ mean)
        expected.append(int((normalized @ (matrix @ K.T)).argmin()))
    assert mean_key_worst_languages(keys, matrix, 11) == expected


def test_anchor_fit_reuses_hidden_states_and_only_optimizes_values(monkeypatch):
    from types import SimpleNamespace
    from slea.value_anchor import compare_anchors, fit_anchor_values
    facts = values(2)
    entries = [{'case_id': fact['case_id'], 'eval': {lang: {'prompt': 'Entity is', 'subject': 'Entity', 'target_new': 'New'} for lang in LANGUAGES}} for fact in facts]
    calls = []

    def optimize(model, tok, requests, hp, layer, templates, anchor_lang=None):
        assert list(requests) == LANGUAGES and templates is None
        calls.append(anchor_lang)
        return facts[len(calls) - 1]['Vw'][1] + 2

    monkeypatch.setattr('slea.value_anchor.compute_z_multilingual', optimize)
    swapped = fit_anchor_values(None, None, entries, facts, SimpleNamespace(layers=[11]), 'zh', 'cpu')
    assert calls == ['zh', 'zh']
    for original, new in zip(facts, swapped):
        assert new['Vw'] is original['Vw']
        torch.testing.assert_close(new['delta'], torch.full_like(new['delta'], 2))
    measurements, summary = compare_anchors(facts, swapped, 'zh')
    assert len(measurements['v_cos']) == 2
    assert summary['v_cos']['mean'] == np.mean(measurements['v_cos'])
    expected = float(torch.nn.functional.cosine_similarity(facts[0]['target_align'], swapped[0]['target_align'], dim=0))
    assert measurements['v_cos'][0] == expected
    swapped[0]['case_id'] += 1
    with pytest.raises(ValueError, match='ordered facts'):
        compare_anchors(facts, swapped, 'zh')
