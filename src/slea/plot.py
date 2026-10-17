import argparse
import csv
import io
import json
import os
from pathlib import Path

from .artifacts import code_identity, guard_write_path, sha256_file
from .prepared import INPUT_DEFAULTS, INPUT_FIELDS
from .report import load_run


ALPHAS = (0.0, 0.1, 0.3, 0.5, 1.0, 2.0)
SCALES = (200, 500, 1000)


def frontier_points(paths):
    points, seen, reference, cases = [], set(), None, {}
    fields = (*[field for field in INPUT_FIELDS if field != "n"], "mom2_update_weight", "tau", "cap")
    for path in paths:
        result, manifest = load_run(path)
        config = manifest["config"]
        if (manifest["arm"] != "slea" or config.get("dataset_format", "multi_counterfact") != "multi_counterfact"
                or config.get("protection_split", "all") != "all" or config.get("value_mode", "uniform") != "uniform"
                or config.get("evaluation_neighborhood", "original") != "original"):
            raise ValueError("The alpha frontier requires full-neighborhood Multi-CounterFact SLEA runs")
        signature = {field: config.get(field, INPUT_DEFAULTS.get(field)) for field in fields}
        signature["assets"] = manifest["assets"]
        if reference is None:
            reference = signature
        if signature != reference:
            raise ValueError("Frontier runs differ in inputs or settings besides edit scale and alpha")
        n, alpha = result["n_edit"], float(config["alpha"])
        if (n, alpha) in seen:
            raise ValueError("Duplicate scale/alpha operating point")
        if n not in SCALES or alpha not in ALPHAS:
            raise ValueError("Operating point is outside the paper's alpha frontier grid")
        ids = manifest["case_ids"]
        if n in cases and ids != cases[n]:
            raise ValueError("Frontier points at the same scale use different facts")
        for other_n, other_ids in cases.items():
            prefix = min(n, other_n)
            if ids[:prefix] != other_ids[:prefix]:
                raise ValueError("Frontier edit sets are not nested prefixes")
        cases[n] = ids
        seen.add((n, alpha))
        points.append({"n": n, "alpha": alpha, "efficacy": result["aggregate"]["mean"]["efficacy"],
                       "generality": result["aggregate"]["mean"]["generality"],
                       "locality": result["aggregate"]["mean"]["locality"], "run_id": manifest["run_id"],
                       "result_sha256": sha256_file(path), "run_code_sha256": manifest["code_sha256"]})
    missing = [{"n": n, "alpha": alpha} for n in SCALES for alpha in ALPHAS if (n, alpha) not in seen]
    return sorted(points, key=lambda point: (point["n"], point["alpha"])), missing


def frontier_baselines(paths, frontier_paths):
    references = {}
    for path in frontier_paths:
        result, manifest = load_run(path)
        references[result["n_edit"]] = manifest
    points, seen = [], set()
    fields = (*INPUT_FIELDS, "mom2_update_weight")
    for path in paths:
        result, manifest = load_run(path)
        n, arm = result["n_edit"], manifest["arm"]
        if arm not in {"en_key", "pl_key"} or n not in references:
            raise ValueError("Baseline must be EN-Key or PL-Key at a plotted scale")
        reference = references[n]
        if (manifest["case_ids"] != reference["case_ids"] or manifest["assets"] != reference["assets"]
                or any(manifest["config"].get(field, INPUT_DEFAULTS.get(field)) !=
                       reference["config"].get(field, INPUT_DEFAULTS.get(field)) for field in fields)
                or manifest["config"].get("evaluation_neighborhood", "original") != "original"):
            raise ValueError("Baseline inputs differ from the frontier")
        if (n, arm) in seen:
            raise ValueError("Duplicate baseline operating point")
        seen.add((n, arm))
        points.append({"n": n, "arm": arm, **result["aggregate"]["mean"], "run_id": manifest["run_id"],
                       "result_sha256": sha256_file(path), "run_code_sha256": manifest["code_sha256"]})
    return sorted(points, key=lambda point: (point["n"], point["arm"]))


def sae_scatter_points(residuals, profiles):
    import torch
    from scipy.stats import rankdata
    from .prompts import LANGUAGES
    from .sae_analysis import validate_profiles

    _, mad, act, _ = validate_profiles(residuals, profiles)
    normalized = act / act.sum(1, keepdim=True)
    points = {}
    for i, lang in enumerate(LANGUAGES):
        specificity = normalized[i] - normalized[[j for j in range(5) if j != i]].max(0).values
        union = sorted(set(torch.topk(mad[i], 1000).indices.tolist()) |
                       set(torch.topk(specificity, 1000).indices.tolist()))
        indices = torch.tensor(union)
        points[lang] = {"feature_ids": union, "specificity_rank": rankdata(specificity[indices].numpy()).tolist(),
                        "mean_absdiff_rank": rankdata(mad[i][indices].numpy()).tolist()}
    return points


def load_sae_inputs(analysis_path, residual_path, profile_path):
    import torch

    analysis = json.loads(analysis_path.read_text())
    tensors = []
    for name, path in (("residuals", residual_path), ("profiles", profile_path)):
        if sha256_file(path) != analysis["inputs"][name]["sha256"]:
            raise ValueError(f"SAE {name} hash differs from the analysis")
        tensors.append(torch.load(path, map_location="cpu", weights_only=True))
    residuals, profiles = tensors
    scatter = sae_scatter_points(residuals, profiles)
    measured = analysis["measurements"]
    if (measured["n_facts"] != residuals["n_per_lang"] or measured["n_sent"] != profiles["n"]
            or measured["d_sae"] != residuals["d_sae"]):
        raise ValueError("SAE analysis counts or feature dimensions differ from its inputs")
    if any(len(points["feature_ids"]) != measured["per_lang"][lang]["spearman"]["n"]
           for lang, points in scatter.items()):
        raise ValueError("SAE analysis rank-union sizes differ from its inputs")
    return analysis, scatter


def render_sae(measured, scatter, caption, output):
    import numpy as np
    from matplotlib import pyplot as plt
    from .prompts import LANGUAGES
    from .sae_analysis import MS

    def save(figure, name):
        figure.tight_layout()
        figure.text(.5, 1.005, caption, ha="center", va="bottom", fontsize=9)
        figure.savefig(output / name, dpi=150, bbox_inches="tight")
        plt.close(figure)

    fire = np.array(measured["fire_matrix_top50"])
    normalized = np.array(measured["fire_matrix_top50_rownorm"])
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    first = axes[0].imshow(fire, cmap="viridis")
    axes[0].set_title("mean profile-norm act of lang-i top-50 residual\nfeatures on lang-j monolingual text")
    second = axes[1].imshow(normalized, cmap="viridis", vmin=0, vmax=1)
    axes[1].set_title("row-normalized")
    for panel in (0, 1):
        axes[panel].set_xticks(range(5), LANGUAGES)
        axes[panel].set_yticks(range(5), LANGUAGES)
        axes[panel].set_xlabel("text language")
        axes[panel].set_ylabel("residual features of")
        for i in range(5):
            for j in range(5):
                value = fire[i, j] if panel == 0 else normalized[i, j]
                axes[panel].text(j, i, f"{value:.4f}" if panel == 0 else f"{value:.2f}",
                                 ha="center", va="center", color="w", fontsize=8)
    figure.colorbar(first, ax=axes[0], fraction=.046)
    figure.colorbar(second, ax=axes[1], fraction=.046)
    save(figure, "fire_matrix.png")

    figure, axes = plt.subplots(figsize=(8, 4.5))
    width, x = .15, np.arange(len(MS))
    for i, lang in enumerate(LANGUAGES):
        axes.bar(x + (i - 2) * width, [measured["per_lang"][lang]["jaccard"][str(m)]["act"] for m in MS], width, label=lang)
    axes.plot(x, [measured["random_baseline"][str(m)] for m in MS], "k--", label="random overlap/M (not Jaccard)")
    axes.set_xticks(x, [f"M={m}" for m in MS])
    axes.set_ylabel("Jaccard(residual top-M, identity top-M)")
    axes.legend(ncol=3, fontsize=9)
    axes.set_title("Overlap: residual-diff features vs language-specificity features")
    save(figure, "jaccard.png")

    figure, axes = plt.subplots(1, 5, figsize=(19, 4), sharey=False)
    for i, lang in enumerate(LANGUAGES):
        points = scatter[lang]
        axes[i].scatter(points["specificity_rank"], points["mean_absdiff_rank"], s=3, alpha=.3)
        axes[i].set_xlabel("specificity rank")
        axes[i].set_ylabel("mean |diff| rank")
        axes[i].set_title(f"{lang} (rho={measured['per_lang'][lang]['spearman']['rho']:.3f})")
    figure.suptitle("Residual-feature importance vs language specificity (union top-1000)")
    save(figure, "scatter_ranks.png")

    figure, axes = plt.subplots(figsize=(8, 4.5))
    for i, lang in enumerate(LANGUAGES):
        axes.bar(x + (i - 2) * width, [measured["per_lang"][lang]["dir_neg_frac"][str(m)] for m in MS], width, label=lang)
    axes.axhline(.5, color="k", ls="--", label="0.5 (no direction)")
    axes.set_xticks(x, [f"M={m}" for m in MS])
    axes.set_ylabel("fraction with diff < 0\n(cached-key counterfactual larger)")
    axes.set_ylim(0, 1)
    axes.legend(ncol=3, fontsize=9)
    axes.set_title("Direction of top residual features (hypothesis: >0.5 negative)")
    save(figure, "direction.png")

    figure, axes = plt.subplots(figsize=(6, 4))
    axes.bar(LANGUAGES, [measured["mean_top200_absdiff"][lang] for lang in LANGUAGES])
    axes.set_ylabel("mean |diff| of top-200 features")
    axes.set_title("Residual diff magnitude per language")
    save(figure, "diff_magnitude.png")

    figure, axes = plt.subplots(figsize=(8, 4.5))
    for i, m in enumerate((50, 100, 200)):
        axes.bar(np.arange(5) + (i - 1) * .25,
                 [measured["identity_feature_direction"][lang][str(m)]["z"] for lang in LANGUAGES], .25, label=f"M={m}")
    axes.axhline(0, color="k", ls="--", lw=1)
    axes.set_xticks(np.arange(5), LANGUAGES)
    axes.set_ylabel("z-score of mean signed diff\n(vs random feature sets)")
    axes.set_title("Direction on language-identity features\n(negative = cached-key counterfactual larger)")
    axes.legend()
    save(figure, "identity_direction_z.png")


def sae_figures(analysis_path, residual_path, profile_path, destination):
    import torch
    from .prompts import LANGUAGES

    output = guard_write_path(destination).resolve()
    if (output.is_relative_to(Path(__file__).resolve().parents[2])
            or not output.is_relative_to(analysis_path.resolve().parent)):
        raise ValueError("SAE figures must stay under the analysis file's external directory")
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    analysis, scatter = load_sae_inputs(analysis_path, residual_path, profile_path)
    measured = analysis["measurements"]
    output.mkdir()
    cache = guard_write_path(output / ".matplotlib-cache")
    cache.mkdir()
    os.environ["MPLCONFIGDIR"] = str(cache)
    import matplotlib
    matplotlib.use("Agg")
    counts = {}
    for field in ("n_facts", "n_sent"):
        values = [measured[field][lang] for lang in LANGUAGES]
        counts[field] = str(values[0]) + "/language" if len(set(values)) == 1 else "/".join(map(str, values))
    caption = f"Recorded aggregates | facts={counts['n_facts']} | profiles={counts['n_sent']}"
    render_sae(measured, scatter, caption, output)
    rows = [{"language": lang, "n_facts": measured["n_facts"][lang], "n_sentences": measured["n_sent"][lang],
             "jaccard_act_top100": measured["per_lang"][lang]["jaccard"]["100"]["act"],
             "spearman_rho": measured["per_lang"][lang]["spearman"]["rho"],
             "identity_z_top100": measured["identity_feature_direction"][lang]["100"]["z"],
             "mean_top200_absdiff": measured["mean_top200_absdiff"][lang]} for lang in LANGUAGES]
    with (output / "summary.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "scatter_points.json").open("x") as stream:
        json.dump(scatter, stream, allow_nan=False)
    metadata = {"origin": "figures_from_recorded_aggregate_analysis", "input_origin": analysis["result_origin"],
                "analysis_sha256": sha256_file(analysis_path), "producer_analysis_code_sha256": analysis["analysis_code_sha256"],
                "renderer_code_sha256": code_identity(), "matplotlib": matplotlib.__version__,
                "inputs": {name: {"sha256": sha256_file(path)} for name, path in (("residuals", residual_path), ("profiles", profile_path))},
                "outputs": {path.name: sha256_file(path) for path in output.iterdir() if path.is_file()},
                "limitations": ["Input hashes bind the recorded aggregates, not their original model execution.",
                                "The random overlap/M line is not Jaccard; scatter ranks use only the top-1000 union.",
                                "No model execution or SAE fitting is performed."]}
    with (output / "metadata.json").open("x") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--kind", choices=("frontier", "sae"), default="frontier")
    parser.add_argument("--baselines", type=Path, nargs="+", default=[])
    parser.add_argument("--residuals", type=Path)
    parser.add_argument("--profiles", type=Path)
    args = parser.parse_args()
    if args.kind == "sae":
        if len(args.results) != 1 or not args.residuals or not args.profiles or args.baselines or args.allow_partial:
            parser.error("SAE plotting requires one analysis JSON, --residuals and --profiles, without frontier options")
        print(sae_figures(args.results[0], args.residuals, args.profiles, args.output))
        return
    if args.residuals or args.profiles:
        parser.error("Aggregate tensor options require --kind sae")
    points, missing = frontier_points(args.results)
    baselines = frontier_baselines(args.baselines, args.results) if args.baselines else []
    if missing and not args.allow_partial:
        raise ValueError(f"Missing alpha-frontier measurements: {missing}")
    output = guard_write_path(args.output).resolve()
    roots = {path.resolve().parent.parent for path in args.results}
    if output.is_relative_to(Path(__file__).resolve().parents[2]) or not any(output.is_relative_to(root) for root in roots):
        raise ValueError("Generated figures must stay under an input run's external output root")
    if output.suffix not in {".png", ".pdf", ".svg"}:
        raise ValueError("Choose a PNG, PDF, or SVG output")
    csv_path, metadata_path = output.with_suffix(".csv"), output.with_suffix(".json")
    for path in (output, csv_path, metadata_path):
        guard_write_path(path)
        if path.exists():
            raise FileExistsError(path)
    cache = guard_write_path(output.parent / ".matplotlib-cache")
    cache.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(figsize=(6.6, 4.3), layout="constrained")
    for n in SCALES:
        selected = [point for point in points if point["n"] == n]
        if not selected:
            continue
        line, = axes.plot([point["locality"] for point in selected], [point["efficacy"] for point in selected],
                          marker="o", label=f"n={n}")
        for point in selected:
            axes.annotate(f"{point['alpha']:g}", (point["locality"], point["efficacy"]),
                          xytext=(4, 5), textcoords="offset points", fontsize=8)
        for point in baselines:
            if point["n"] == n:
                label = "EN-Key" if point["arm"] == "en_key" else "PL-Key"
                axes.scatter(point["locality"], point["efficacy"], color=line.get_color(),
                             marker="s" if point["arm"] == "en_key" else "^", label=f"{label} n={n}")
    axes.set(xlabel="Locality", ylabel="Efficacy", title="New-run alpha frontier" + (" (partial)" if missing else ""))
    axes.grid(alpha=.2)
    axes.legend(title="Numbers denote alpha", fontsize=7)
    buffer = io.BytesIO()
    figure.savefig(buffer, format=output.suffix[1:], dpi=200)
    plt.close(figure)
    with output.open("xb") as stream:
        stream.write(buffer.getvalue())
    with csv_path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    with metadata_path.open("x") as stream:
        json.dump({"origin": "measured_new_execution_results", "points": points, "missing_points": missing,
                   "complete_paper_grid": not missing, "baselines": baselines, "complete_baselines": len(baselines) == 6,
                   "axes": {"x": "locality", "y": "efficacy"}, "analysis_code_sha256": code_identity(),
                   "matplotlib": matplotlib.__version__, "figure_sha256": sha256_file(output)}, stream, indent=2)
    print(output)


if __name__ == "__main__":
    main()
