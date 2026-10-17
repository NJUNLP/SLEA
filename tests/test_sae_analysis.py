from copy import deepcopy
import json
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("scipy")
from scipy.stats import spearmanr

from slea.prompts import LANGUAGES
from slea.sae_analysis import MS, analyze_profiles, main


@pytest.fixture(scope="module")
def profiles():
    generator = torch.Generator().manual_seed(19)
    width = 1100
    md = torch.randn(5, width, generator=generator)
    act = torch.rand(5, width, generator=generator) + .1
    act[-1] *= 100
    freq = torch.rand(5, width, generator=generator)
    a = {"d_sae": width, "layer": 11, "topk_sae": 100, "n_per_lang": {lang: 2 for lang in LANGUAGES},
         "mean_diff": {lang: md[i] for i, lang in enumerate(LANGUAGES)},
         "mean_absdiff": {lang: md[i].abs() + .2 for i, lang in enumerate(LANGUAGES)}}
    b = {"n": {lang: 3 for lang in LANGUAGES}, "mean_act": {lang: act[i] for i, lang in enumerate(LANGUAGES)},
         "freq": {lang: freq[i] for i, lang in enumerate(LANGUAGES)}}
    return a, b


@pytest.fixture(scope="module")
def analyzed(profiles):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    a, b = profiles
    before = deepcopy((a, b))
    result = analyze_profiles(a, b)
    for current, previous in zip((a, b), before):
        for field, values in current.items():
            if isinstance(values, dict):
                for lang, value in values.items():
                    assert torch.equal(value, previous[field][lang]) if isinstance(value, torch.Tensor) else value == previous[field][lang]
    yield result
    torch.set_num_threads(threads)


def test_profile_normalization_and_spearman_scope(profiles, analyzed):
    a, b = profiles
    act = torch.stack([b["mean_act"][lang] for lang in LANGUAGES])
    normalized = act / act.sum(1, keepdim=True)
    spec = normalized[-1] - normalized[:-1].max(0).values
    residual = a["mean_absdiff"]["de"]
    for count in MS:
        first = set(residual.topk(count).indices.tolist())
        second = set(spec.topk(count).indices.tolist())
        assert analyzed["per_lang"]["de"]["jaccard"][count]["act"] == len(first & second) / len(first | second)
    union = sorted(set(residual.topk(1000).indices.tolist()) | set(spec.topk(1000).indices.tolist()))
    rho, p = spearmanr(residual[union].numpy(), spec[union].numpy())
    assert analyzed["per_lang"]["de"]["spearman"] == {"rho": rho, "p": p, "n": len(union)}
    cross = np.array(analyzed["xlang_diff_jaccard"][200])
    np.testing.assert_array_equal(cross, cross.T)
    np.testing.assert_array_equal(cross.diagonal(), np.ones(5))


def test_random_sequence_retains_intersection_fraction_not_jaccard(profiles, analyzed):
    a, b = profiles
    rng = np.random.RandomState(0)
    for count in MS:
        first = set(np.argsort(rng.randn(a["d_sae"]))[-count:])
        second = set(np.argsort(rng.randn(a["d_sae"]))[-count:])
        assert analyzed["random_baseline"][count] == len(first & second) / count
    act = torch.stack([b["mean_act"][lang] for lang in LANGUAGES])
    normalized = act / act.sum(1, keepdim=True)
    spec = normalized[0] - normalized[1:].max(0).values
    signed = a["mean_diff"]["en"]
    observed = signed[spec.topk(50).indices].mean().item()
    random_means = np.array([signed[torch.tensor(rng.choice(a["d_sae"], 50, replace=False))].mean() for _ in range(1000)])
    expected = float((observed - random_means.mean()) / (random_means.std() + 1e-12))
    assert analyzed["identity_feature_direction"]["en"][50]["z"] == expected


@pytest.mark.parametrize("invalid", ["layer", "topk", "width", "language", "nonfinite", "count", "empty_profile", "frequency", "dtype"])
def test_invalid_aggregate_boundaries(profiles, invalid):
    a, b = deepcopy(profiles)
    if invalid == "layer":
        a["layer"] = 10
    elif invalid == "topk":
        a["topk_sae"] = 50
    elif invalid == "width":
        a["d_sae"] = 500
    elif invalid == "language":
        del b["mean_act"]["ja"]
    elif invalid == "nonfinite":
        a["mean_diff"]["en"][0] = float("nan")
    elif invalid == "count":
        b["n"]["fr"] = 0
    elif invalid == "empty_profile":
        b["mean_act"]["de"].zero_()
    elif invalid == "frequency":
        b["freq"]["zh"][0] = 2
    else:
        a["mean_diff"]["en"] = a["mean_diff"]["en"].half()
    with pytest.raises(ValueError):
        analyze_profiles(a, b)


def test_cli_records_inputs_without_claiming_model_execution(tmp_path, monkeypatch, profiles, analyzed):
    a_path, b_path = tmp_path / "a.pt", tmp_path / "b.pt"
    torch.save(profiles[0], a_path)
    torch.save(profiles[1], b_path)
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    output = output_root / "analysis.json"
    monkeypatch.setattr("slea.sae_analysis.load_paths", lambda path: {"output_root": output_root})
    monkeypatch.setattr("slea.sae_analysis.analyze_profiles", lambda *args: analyzed)
    argv = ["sae_analysis", "--residuals", str(a_path), "--profiles", str(b_path),
            "--paths", str(tmp_path / "paths.yaml"), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    result = json.loads(output.read_text())
    assert result["result_origin"] == "analysis_of_provided_aggregate_tensors"
    assert len(result["inputs"]["residuals"]["sha256"]) == 64
    assert "not Jaccard" in result["protocol"]["random_baseline_statistic"]
    with pytest.raises(FileExistsError):
        main()
    monkeypatch.setattr(sys, "argv", [*argv[:-1], str(tmp_path / "outside.json")])
    with pytest.raises(ValueError, match="external output root"):
        main()
