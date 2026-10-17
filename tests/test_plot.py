import pytest

from slea.plot import ALPHAS, SCALES, frontier_points
from slea.prepared import INPUT_DEFAULTS, INPUT_FIELDS


def install_runs(monkeypatch, specs):
    runs = {}
    for key, n, alpha in specs:
        config = {field: 1 for field in INPUT_FIELDS}
        config.update(INPUT_DEFAULTS)
        config.update(n=n, alpha=alpha, mom2_update_weight=15000, tau=.05, cap=8)
        result = {"n_edit": n, "aggregate": {"mean": {"efficacy": .9, "generality": .8, "locality": .7}}}
        manifest = {"run_id": key, "arm": "slea", "config": config, "assets": {"model": "hash"},
                    "case_ids": list(range(n)), "code_sha256": "code"}
        runs[key] = result, manifest
    monkeypatch.setattr("slea.plot.load_run", lambda path: runs[path])
    monkeypatch.setattr("slea.plot.sha256_file", lambda path: "hash")
    return runs


def test_frontier_records_missing_points_without_filling_scores(monkeypatch):
    install_runs(monkeypatch, [("a", 200, 1.), ("b", 500, 1.)])
    points, missing = frontier_points(["b", "a"])
    assert len(points) == 2 and len(missing) == 16
    assert points[0]["n"] == 200
    assert points[0]["efficacy"] == .9
    assert {tuple(point.values()) for point in missing} == {(n, a) for n in SCALES for a in ALPHAS} - {(200, 1.), (500, 1.)}


def test_frontier_rejects_duplicate_and_mismatched_inputs(monkeypatch):
    runs = install_runs(monkeypatch, [("a", 200, 1.), ("b", 500, 1.)])
    with pytest.raises(ValueError, match="Duplicate"):
        frontier_points(["a", "a"])
    runs["b"][1]["config"]["mom2_update_weight"] = 30000
    with pytest.raises(ValueError, match="differ"):
        frontier_points(["a", "b"])


def test_frontier_rejects_non_nested_fact_sets(monkeypatch):
    runs = install_runs(monkeypatch, [("a", 200, 1.), ("b", 500, 1.)])
    runs["b"][1]["case_ids"][0] = 999
    with pytest.raises(ValueError, match="nested"):
        frontier_points(["a", "b"])


def test_frontier_rejects_fresh_neighborhood_results(monkeypatch):
    runs = install_runs(monkeypatch, [("a", 200, 1.)])
    runs["a"][1]["config"]["evaluation_neighborhood"] = "fresh"
    with pytest.raises(ValueError, match="full-neighborhood"):
        frontier_points(["a"])


def test_frontier_baselines_require_matching_facts_and_inputs(monkeypatch):
    from slea.plot import frontier_baselines
    runs = install_runs(monkeypatch, [("a", 200, 1.), ("b", 200, 1.)])
    runs["b"][1]["arm"] = "en_key"
    points = frontier_baselines(["b"], ["a"])
    assert points[0]["arm"] == "en_key"
    with pytest.raises(ValueError, match="Duplicate"):
        frontier_baselines(["b", "b"], ["a"])
    runs["b"][1]["case_ids"][0] = -1
    with pytest.raises(ValueError, match="differ"):
        frontier_baselines(["b"], ["a"])


@pytest.fixture(scope="module")
def sae_inputs():
    import json
    import torch
    from slea.prompts import LANGUAGES
    from slea.sae_analysis import analyze_profiles
    generator = torch.Generator().manual_seed(838)
    differences = torch.randn(5, 1100, generator=generator)
    residuals = {"d_sae": 1100, "layer": 11, "topk_sae": 100, "n_per_lang": dict.fromkeys(LANGUAGES, 2),
                 "mean_diff": dict(zip(LANGUAGES, differences)),
                 "mean_absdiff": dict(zip(LANGUAGES, differences.abs().round(decimals=1)))}
    profiles = {"n": dict.fromkeys(LANGUAGES, 3),
                "mean_act": dict(zip(LANGUAGES, torch.rand(5, 1100, generator=generator))),
                "freq": dict(zip(LANGUAGES, torch.rand(5, 1100, generator=generator)))}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    measured = json.loads(json.dumps(analyze_profiles(residuals, profiles)))
    torch.set_num_threads(threads)
    return residuals, profiles, measured


def saved_sae(tmp_path, sae_inputs):
    import json
    import torch
    from slea.artifacts import sha256_file
    paths = [tmp_path / name for name in ("analysis.json", "residual.pt", "profile.pt")]
    torch.save(sae_inputs[0], paths[1])
    torch.save(sae_inputs[1], paths[2])
    report = {"measurements": sae_inputs[2], "result_origin": "synthetic_test", "analysis_code_sha256": "producer",
              "inputs": {name: {"path": "old-location-not-used", "sha256": sha256_file(path)}
                         for name, path in zip(("residuals", "profiles"), paths[1:])}}
    paths[0].write_text(json.dumps(report))
    return paths


def test_sae_scatter_uses_tied_ranks_inside_selected_union(sae_inputs):
    import numpy as np
    import torch
    from scipy.stats import rankdata
    from slea.plot import sae_scatter_points
    from slea.prompts import LANGUAGES
    a, b, _ = sae_inputs
    actual = sae_scatter_points(a, b)
    act = torch.stack([b["mean_act"][lang] for lang in LANGUAGES])
    act /= act.sum(1, keepdim=True)
    for i, lang in enumerate(LANGUAGES):
        specific = act[i] - act[[j for j in range(5) if j != i]].max(0).values
        mad = a["mean_absdiff"][lang]
        union = sorted(set(mad.topk(1000).indices.tolist()) | set(specific.topk(1000).indices.tolist()))
        assert actual[lang]["feature_ids"] == union
        np.testing.assert_array_equal(actual[lang]["specificity_rank"], rankdata(specific[union].numpy()))
        np.testing.assert_array_equal(actual[lang]["mean_absdiff_rank"], rankdata(mad[union].numpy()))


def test_sae_cli_renders_six_figures_and_relocatable_provenance(tmp_path, monkeypatch, sae_inputs):
    import csv
    import json
    import sys
    from matplotlib import image
    from slea.artifacts import sha256_file
    from slea.plot import main
    paths = saved_sae(tmp_path, sae_inputs)
    output = tmp_path / "figures"
    argv = ["plot", str(paths[0]), "--kind", "sae", "--residuals", str(paths[1]), "--profiles", str(paths[2]), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    assert sorted(p.name for p in output.glob("*.png")) == sorted([
        "fire_matrix.png", "jaccard.png", "scatter_ranks.png", "direction.png", "diff_magnitude.png", "identity_direction_z.png"])
    for path in output.glob("*.png"):
        pixels = image.imread(path)
        assert pixels.shape[0] > 300 and pixels.shape[1] > 500 and pixels.std() > .01
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["input_origin"] == "synthetic_test"
    assert metadata["producer_analysis_code_sha256"] == "producer"
    assert metadata["renderer_code_sha256"] != "producer"
    for name, digest in metadata["outputs"].items():
        assert sha256_file(output / name) == digest
    with (output / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5 and rows[0]["n_facts"] == "2" and rows[0]["n_sentences"] == "3"
    assert float(rows[0]["jaccard_act_top100"]) == sae_inputs[2]["per_lang"]["en"]["jaccard"]["100"]["act"]
    with pytest.raises(FileExistsError):
        main()


@pytest.mark.parametrize("invalid", ["hash", "count", "symlink", "outside"])
def test_sae_rejects_inconsistent_inputs_and_outputs(tmp_path, sae_inputs, invalid):
    import json
    from slea.plot import sae_figures
    paths = saved_sae(tmp_path, sae_inputs)
    output = tmp_path / "figures"
    if invalid in ("hash", "count"):
        report = json.loads(paths[0].read_text())
        if invalid == "hash":
            report["inputs"]["residuals"]["sha256"] = "bad"
        else:
            report["measurements"]["n_facts"]["en"] = 3
        paths[0].write_text(json.dumps(report))
    elif invalid == "symlink":
        (tmp_path / "link").symlink_to(tmp_path, target_is_directory=True)
        output = tmp_path / "link" / "figures"
    else:
        output = tmp_path.parent / "outside-figures"
    with pytest.raises(ValueError):
        sae_figures(*paths, output)
    assert not output.exists()


def test_frontier_plot_uses_paper_axes_and_baseline_markers(tmp_path, monkeypatch):
    import json
    import sys
    from matplotlib.figure import Figure
    from slea.plot import main
    first, second = tmp_path / "slea" / "result.json", tmp_path / "en" / "result.json"
    runs = install_runs(monkeypatch, [(first, 200, 1.), (second, 200, 1.)])
    for path in (first, second):
        runs[path][1]["run_id"] = path.parent.name
    runs[second][1]["arm"] = "en_key"
    seen = {}
    savefig = Figure.savefig
    def capture(figure, *args, **kwargs):
        axes = figure.axes[0]
        seen.update(x=axes.get_xlabel(), y=axes.get_ylabel(), line=axes.lines[0].get_xydata().tolist(),
                    baseline=axes.collections[0].get_offsets().tolist())
        return savefig(figure, *args, **kwargs)
    monkeypatch.setattr(Figure, "savefig", capture)
    output = tmp_path / "frontier.png"
    monkeypatch.setattr(sys, "argv", ["plot", str(first), "--baselines", str(second), "--allow-partial", "--output", str(output)])
    main()
    assert seen == {"x": "Locality", "y": "Efficacy", "line": [[.7, .9]], "baseline": [[.7, .9]]}
    metadata = json.loads(output.with_suffix(".json").read_text())
    assert metadata["axes"] == {"x": "locality", "y": "efficacy"}
    assert len(metadata["baselines"]) == 1 and not metadata["complete_baselines"]
