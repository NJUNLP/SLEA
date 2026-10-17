import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .artifacts import code_identity, digest_json, file_identity, guard_write_path, identify_assets, load_paths, sha256_file
from .data import load_entries
from .prepared import PreparedInputs, check_config, successful_manifest
from .prompts import LANGUAGES
from .report import load_run


def cosine(a, b):
    return float(a @ b / (a.norm() * b.norm() + 1e-12))


def analyze_values(facts):
    n = len(facts)
    if n < 2:
        raise ValueError("Centered value geometry requires at least two facts")
    target_align = torch.stack([f["target_align"].float().cpu() for f in facts])
    delta = torch.stack([f["delta"].float().cpu() for f in facts])
    Vw = torch.stack([f["Vw"].float().cpu() for f in facts])
    if (delta.ndim != 2 or delta.shape[1] < 5 or target_align.shape != delta.shape
            or Vw.shape != (n, 5, delta.shape[1])):
        raise ValueError("Expected aligned targets/offsets and five ordered hidden-state rows")
    if not all(torch.isfinite(value).all() for value in (target_align, delta, Vw)):
        raise ValueError("Value artifacts must be finite")
    h_en = Vw[:, 0, :]
    if not torch.allclose(target_align, h_en + delta, atol=1e-3):
        raise ValueError("Shared target reconstruction mismatch")
    if (h_en.norm(dim=1) == 0).any() or (delta.norm(dim=1) == 0).any():
        raise ValueError("Anchor and offset norms must be nonzero")
    if torch.equal(delta, delta[:1].expand_as(delta)):
        raise ValueError("Offsets have no across-fact variation")
    non_en = LANGUAGES[1:]
    h_l = {name: Vw[:, i + 1, :] for i, name in enumerate(non_en)}
    result = {"cos_hv": [cosine(h_en[i], target_align[i]) for i in range(n)],
              "cos_delta_target": [cosine(delta[i], target_align[i]) for i in range(n)],
              "rel_norm": (delta.norm(dim=1) / h_en.norm(dim=1)).tolist(),
              "delta_norm": delta.norm(dim=1).tolist(), "h_en_norm": h_en.norm(dim=1).tolist()}
    devs = {name: h_l[name] - h_en for name in non_en}
    result["cos_delta_per_lang"] = {
        name: [cosine(delta[i], devs[name][i]) for i in range(n)] for name in non_en}
    pull = Vw[:, 1:, :].mean(dim=1) - h_en
    result["cos_delta_pull"] = [cosine(delta[i], pull[i]) for i in range(n)]
    proj_scalar = (delta * pull).sum(1) / (pull * pull).sum(1).clamp_min(1e-12)
    result["frac_multi"] = ((proj_scalar ** 2) * (pull * pull).sum(1)
                            / delta.pow(2).sum(1).clamp_min(1e-12)).tolist()
    result["pull_proj_scalar"] = proj_scalar.tolist()
    H_means = Vw.mean(dim=0)
    H_mc = H_means - H_means.mean(dim=0, keepdim=True)
    _, S, Vt = torch.linalg.svd(H_mc, full_matrices=False)
    if (S ** 2).sum() == 0:
        raise ValueError("Language means have no variation")
    result["lang_svd"] = {"singular_values": S.tolist(), "var_ratio": (S ** 2 / (S ** 2).sum()).tolist()}
    proj = delta @ Vt[:4, :].T
    result["frac_lang"] = (proj.pow(2).sum(1) / delta.pow(2).sum(1).clamp_min(1e-12)).tolist()
    dc = delta - delta.mean(dim=0, keepdim=True)
    _, S_d, _ = torch.linalg.svd(dc, full_matrices=False)
    if (S_d ** 2).sum() == 0:
        raise ValueError("Offsets have no across-fact variation")
    cumvar = torch.cumsum(S_d ** 2, 0) / (S_d ** 2).sum()
    result["delta_svd"] = {"singular_values": S_d[:20].tolist(), "cumvar": cumvar[:20].tolist(),
                           "mean_delta_norm": float(delta.mean(0).norm()),
                           "centered_var_total": float((S_d ** 2).sum() / n)}
    result["alpha_per_lang"] = {}
    for name in non_en:
        dev = devs[name]
        alpha = (delta * dev).sum(1) / (dev * dev).sum(1).clamp_min(1e-12)
        result["alpha_per_lang"][name] = alpha.tolist()
    r2 = []
    for i in range(n):
        A = torch.stack([devs[name][i] for name in non_en], dim=1)
        coef = torch.linalg.lstsq(A, delta[i]).solution
        resid = delta[i] - A @ coef
        r2.append(float(1 - resid.pow(2).sum() / delta[i].pow(2).sum().clamp_min(1e-12)))
    result["r2_joint_devs"] = r2
    return result


def weighted_cosine(a, b):
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-30))


def svd_pc1(D):
    return torch.linalg.svd(D, full_matrices=False)[2][0]


def frac_in_span(D, v):
    coef = torch.linalg.lstsq(D.T, v).solution
    resid = v - D.T @ coef
    return float(1 - resid.pow(2).sum() / v.pow(2).sum().clamp_min(1e-30))


def mean_key_worst_languages(keys, matrix, layer):
    natural = torch.stack([fact[layer].double().cpu() for fact in keys])
    mean = natural.mean(1)
    metric_mean = mean @ matrix.double().cpu()
    normalized = metric_mean / (mean * metric_mean).sum(1).sqrt().unsqueeze(1)
    return (natural * normalized.unsqueeze(1)).sum(2).argmin(1).tolist()


def analyze_weighted_values(facts, weighted, worst):
    n = len(facts)
    ids = [fact["case_id"] for fact in facts]
    if n < 2 or set(weighted) != {"qp_nllkl", "qpcomb"}:
        raise ValueError("Weighted geometry requires both paper objectives and at least two facts")
    d_mean = torch.stack([f["delta"].float().cpu() for f in facts])
    Vw = torch.stack([f["Vw"].float().cpu() for f in facts])
    v_mean_star = torch.stack([f["target_align"].float().cpu() for f in facts])
    if Vw.shape != (n, 5, d_mean.shape[1]) or v_mean_star.shape != d_mean.shape:
        raise ValueError("Weighted geometry requires five ordered hidden-state rows")
    if len(worst) != n or any(not isinstance(w, int) or not 0 <= w < 5 for w in worst):
        raise ValueError("Worst-language indices must cover the ordered facts")
    for mode, data in weighted.items():
        if (data["mode"] != mode or data["languages"] != LANGUAGES
                or [record["case_id"] for record in data["records"]] != ids):
            raise ValueError("Weighted artifact objective, languages or fact order mismatch")
        anchors = torch.stack([r["Vw0"].float().cpu() for r in data["records"]])
        if not torch.equal(anchors, Vw[:, 0]):
            raise ValueError("Weighted values used a different English anchor")
    d_qp = {scope: torch.stack([r["delta"].float().cpu() for r in weighted["qp_" + scope]["records"]])
            for scope in ("nllkl",)}
    d_l = torch.stack([r["deltas"].float().cpu() for r in weighted["qpcomb"]["records"]])
    W = torch.tensor(np.array(weighted["qpcomb"]["weights"]), dtype=torch.float32)
    if (d_l.shape != Vw.shape or W.shape != (n, 5)
            or any(value.shape != d_mean.shape for value in d_qp.values())):
        raise ValueError("Weighted offsets or coefficients have invalid shapes")
    if not all(torch.isfinite(value).all() for value in (d_mean, Vw, v_mean_star, d_l, W, *d_qp.values())):
        raise ValueError("Weighted geometry inputs must be finite")
    if not np.allclose(weighted["qp_nllkl"]["weights"], weighted["qpcomb"]["weights"], rtol=1e-10, atol=1e-12):
        raise ValueError("Weighted objectives used different language coefficients")
    if (d_mean.norm(dim=1) == 0).any() or (d_l.norm(dim=2) == 0).any() or (v_mean_star.norm(dim=1) == 0).any():
        raise ValueError("Geometry norm ratios require nonzero offsets and targets")
    h_mean = Vw.mean(dim=1)
    D = Vw - h_mean.unsqueeze(1)
    result = {"meta": {"n": n, "langs": LANGUAGES}, "worst_lang": worst}
    result["ctilde"] = {
        "mean_w_per_lang": {lang: float(W[:, i].mean()) for i, lang in enumerate(LANGUAGES)},
        "std_w_per_lang": {lang: float(W[:, i].std()) for i, lang in enumerate(LANGUAGES)},
        "frac_facts_any_negative": float((W < 0).any(dim=1).float().mean()),
        "min_w": float(W.min()),
        "frac_argmax_w_is_worst11": float((W.argmax(dim=1) == torch.tensor(worst)).float().mean()),
        "mean_w_at_worst": float(W[torch.arange(n), torch.tensor(worst)].mean()),
        "mean_w_overall": float(W.mean()),
    }
    for scope in ("nllkl",):
        dq = d_qp[scope]
        E = {"cos_qp_mean": [], "norm_qp": [], "norm_ratio": [], "abs_cos_pull": [],
             "frac_lang": [], "cos_dev": {lang: [] for lang in LANGUAGES},
             "cos_delta_worst": [], "cos_delta_argmaxw": []}
        for i in range(n):
            E["cos_qp_mean"].append(weighted_cosine(dq[i], d_mean[i]))
            E["norm_qp"].append(float(dq[i].norm()))
            E["norm_ratio"].append(float(dq[i].norm() / d_mean[i].norm()))
            pull = svd_pc1(D[i])
            E["abs_cos_pull"].append(abs(weighted_cosine(dq[i], pull)))
            E["frac_lang"].append(frac_in_span(D[i], dq[i]))
            for li, lang in enumerate(LANGUAGES):
                E["cos_dev"][lang].append(weighted_cosine(dq[i], D[i, li]))
            E["cos_delta_worst"].append(weighted_cosine(dq[i], d_l[i, worst[i]]))
            E["cos_delta_argmaxw"].append(weighted_cosine(dq[i], d_l[i, int(W[i].argmax())]))
        dc = dq - dq.mean(0, keepdim=True)
        S = torch.linalg.svdvals(dc)
        vr = S ** 2 / (S ** 2).sum()
        E["svd_var"] = {"top1": float(vr[0]), "top5": float(vr[:5].sum()), "top20": float(vr[:20].sum())}
        result[f"exp1_{scope}"] = E
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    E2 = {"pair_cos": {f"{LANGUAGES[i]}-{LANGUAGES[j]}": [] for i, j in pairs},
          "common_over_l": [], "spec_over_l": [], "cos_common_mean": [],
          "cos_spec_dev": {lang: [] for lang in LANGUAGES}, "frac_lang_spec": {lang: [] for lang in LANGUAGES},
          "spec_svd_top1": [], "spec_svd_top2": []}
    d_common = d_l.mean(dim=1)
    d_spec = d_l - d_common.unsqueeze(1)
    for i in range(n):
        for a, b in pairs:
            E2["pair_cos"][f"{LANGUAGES[a]}-{LANGUAGES[b]}"].append(weighted_cosine(d_l[i, a], d_l[i, b]))
        for li, lang in enumerate(LANGUAGES):
            E2["common_over_l"].append(float(d_common[i].norm() / d_l[i, li].norm()))
            E2["spec_over_l"].append(float(d_spec[i, li].norm() / d_l[i, li].norm()))
            E2["cos_spec_dev"][lang].append(weighted_cosine(d_spec[i, li], D[i, li]))
            E2["frac_lang_spec"][lang].append(frac_in_span(D[i], d_spec[i, li]))
        E2["cos_common_mean"].append(weighted_cosine(d_common[i], d_mean[i]))
        S = torch.linalg.svdvals(d_spec[i])
        vr = S ** 2 / (S ** 2).sum().clamp_min(1e-30)
        E2["spec_svd_top1"].append(float(vr[0]))
        E2["spec_svd_top2"].append(float(vr[:2].sum()))
    result["exp2"] = E2
    result["exp2_norms"] = {"mean_norm_dl": float(d_l.norm(dim=2).mean()),
                           "mean_norm_common": float(d_common.norm(dim=1).mean()),
                           "mean_norm_spec": float(d_spec.norm(dim=2).mean()),
                           "mean_norm_dmean": float(d_mean.norm(dim=1).mean())}
    v_qp = {scope: Vw[:, 0] + d_qp[scope] for scope in ("nllkl",)}
    v_comb = Vw[:, 0] + (W.unsqueeze(2) * d_l).sum(1)
    E3 = {"cos_comb_mean": [], "cos_comb_qpnllkl": [], "cos_qpnllkl_mean": [],
          "rel_diff_comb_mean": [], "abs_cos_comb_pull": [], "frac_lang_comb": [],
          "cos_diff_pull": [], "frac_lang_diff": [], "cos_diff_worst": []}
    diffs = []
    for i in range(n):
        pull = svd_pc1(D[i])
        E3["cos_comb_mean"].append(weighted_cosine(v_comb[i], v_mean_star[i]))
        E3["cos_comb_qpnllkl"].append(weighted_cosine(v_comb[i], v_qp["nllkl"][i]))
        E3["cos_qpnllkl_mean"].append(weighted_cosine(v_qp["nllkl"][i], v_mean_star[i]))
        diff = v_comb[i] - v_mean_star[i]
        diffs.append(diff)
        E3["rel_diff_comb_mean"].append(float(diff.norm() / v_mean_star[i].norm()))
        E3["abs_cos_comb_pull"].append(abs(weighted_cosine(v_comb[i], pull)))
        E3["frac_lang_comb"].append(frac_in_span(D[i], v_comb[i]))
        E3["cos_diff_pull"].append(weighted_cosine(diff, pull))
        E3["frac_lang_diff"].append(frac_in_span(D[i], diff))
        E3["cos_diff_worst"].append(weighted_cosine(diff, d_l[i, worst[i]]))
    Dm = torch.stack(diffs)
    dc = Dm - Dm.mean(0, keepdim=True)
    S = torch.linalg.svdvals(dc)
    vr = S ** 2 / (S ** 2).sum()
    E3["diff_svd_var"] = {"top1": float(vr[0]), "top5": float(vr[:5].sum()), "top20": float(vr[:20].sum())}
    result["exp3"] = E3
    return result


def load_weighted_artifact(directory, name, manifest, entries, hash_cache):
    events = [event for event in manifest["cache_events"] if event["name"] == name]
    if len(events) != 1:
        raise ValueError(f"Expected exactly one recorded {name} artifact")
    record = events[0]
    if file_identity(record["path"], hash_cache) != record["sha256"]:
        raise ValueError("Weighted analysis artifact checksum changed")
    saved = torch.load(record["path"], map_location="cpu", weights_only=True, mmap=True)
    identity = saved["identity"]
    if (digest_json(identity) != record["artifact_identity_sha256"]
            or any(identity[field] != manifest[field] for field in ("config", "case_ids", "assets", "code_sha256"))
            or identity["entries_sha256"] != digest_json(entries)):
        raise ValueError("Weighted analysis artifact identity mismatch")
    return saved["value"], {**record, "producer_run": manifest["run_id"],
                            "producer_manifest_sha256": sha256_file(directory / "manifest.json")}


def analyze_weighted_runs(directories, facts, prepared, entries):
    weighted, events = {}, []
    keys = prepared.get("keys")
    worst = None
    for directory in directories:
        _, manifest = load_run(directory / "result.json")
        config = manifest["config"]
        check_config(config, prepared.config)
        if (config["mom2_update_weight"] != prepared.config["mom2_update_weight"]
                or manifest["assets"] != prepared.manifest["assets"] or manifest["case_ids"] != prepared.case_ids):
            raise ValueError("Weighted runs must share covariance weight, assets and ordered facts")
        mode = config.get("value_mode", "uniform")
        if mode not in ("qp_nllkl", "qpcomb") or mode in weighted:
            raise ValueError("Provide one run for each paper weighted-value objective")
        source = PreparedInputs(directory, config, entries, manifest["assets"], prepared.hash_cache)
        for kind in ("phase_a", "keys"):
            if source.records[kind]["sha256"] != prepared.records[kind]["sha256"]:
                raise ValueError("Weighted runs must reuse the same value and key artifacts")
        weighted[mode], event = load_weighted_artifact(directory, "weighted_value_" + mode, manifest, entries, prepared.hash_cache)
        events.append(event)
        if worst is None:
            matrices, event = load_weighted_artifact(directory, "inverse_metrics", manifest, entries, prepared.hash_cache)
            worst = mean_key_worst_languages(keys, matrices[11], 11)
            events.append(event)
            del matrices
    return analyze_weighted_values(facts, weighted, worst), events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weighted-runs", type=Path, nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    paths = load_paths(args.paths)
    output = guard_write_path(args.output).resolve()
    if not output.is_relative_to(paths["output_root"]):
        raise ValueError("Save value geometry inside the external output root")
    if output.exists():
        raise FileExistsError(output)
    manifest = successful_manifest(args.run)
    config = manifest["config"]
    if (config["model_id"] != "Qwen/Qwen3-8B-Base" or config["layers"] != [7, 8, 9, 10, 11]
            or config.get("dataset_format", "multi_counterfact") != "multi_counterfact"
            or config.get("languages", LANGUAGES) != LANGUAGES
            or config.get("value_languages", LANGUAGES) != LANGUAGES
            or config.get("value_mode", "uniform") != "uniform"):
        raise ValueError("This diagnostic requires the five-language uniform-value Qwen3-8B profile")
    entries = load_entries(paths["dataset"], config["n"], config["offset"])
    prepared = PreparedInputs(args.run, config, entries, identify_assets(paths, config),
                              paths["cache_root"] / "file_identities")
    facts = prepared.get("phase_a")
    if [fact["case_id"] for fact in facts] != manifest["case_ids"]:
        raise ValueError("Value artifact fact order differs from the run")
    measurements = analyze_values(facts)
    summary = {key: float(np.mean(measurements[key])) for key in
               ("rel_norm", "delta_norm", "h_en_norm", "cos_hv", "cos_delta_target", "frac_multi", "frac_lang")}
    rank = min(20, len(measurements["delta_svd"]["cumvar"]))
    summary["centered_svd_rank"] = rank
    summary["centered_svd_cumulative_variance"] = measurements["delta_svd"]["cumvar"][rank - 1]
    result = {"result_origin": "new_analysis_of_recorded_new_values", "n": len(facts),
              "case_ids": manifest["case_ids"], "languages": LANGUAGES, "summary": summary,
              "measurements": measurements, "producer_run_id": manifest["run_id"],
              "producer_manifest_sha256": sha256_file(args.run / "manifest.json"),
              "producer_code_sha256": manifest["code_sha256"], "analysis_code_sha256": code_identity(),
              "input_artifacts": prepared.events, "config": config,
              "environment": {"torch": str(torch.__version__), "numpy": np.__version__, "threads": 1},
              "protocol": {"dtype": "float32", "anchor": "en", "svd": "centered across facts",
                           "language_subspace": "top four right singular vectors of centered global language means",
                           "least_squares": "torch.linalg.lstsq defaults"},
              "not_included": ["key-geometry correlations", "QP-weighted and separately optimized value geometry",
                               "anchor-swap optimization", "SAE analysis"]}
    if args.weighted_runs:
        weighted, events = analyze_weighted_runs(args.weighted_runs, facts, prepared, entries)
        result["weighted_measurements"] = weighted
        result["weighted_input_artifacts"] = events
        result["weighted_summary"] = {
            "per_language_offset_norm": weighted["exp2_norms"]["mean_norm_dl"],
            "common_offset_norm": weighted["exp2_norms"]["mean_norm_common"],
            "uniform_offset_norm": weighted["exp2_norms"]["mean_norm_dmean"],
            "common_uniform_cosine": float(np.mean(weighted["exp2"]["cos_common_mean"])),
            **{key: float(np.mean(weighted["exp3"][key])) for key in
               ("cos_comb_mean", "cos_qpnllkl_mean", "rel_diff_comb_mean")}}
        result["protocol"]["weighted_geometry"] = {
            "language_subspace": "per-fact centered five hidden states; default lstsq and SVD",
            "worst_language": "argmin unit-M-norm mean-key inner products at layer 11, recomputed from new keys",
            "weighted_cosine_denominator": "product of norms clamped at 1e-30",
            "coefficient_scope": "mean across five layers, normalized to sum one",
            "dispersion": "sample standard deviation of coefficients; per-fact arrays retained"}
        result["not_included"].remove("QP-weighted and separately optimized value geometry")
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with output.open("x") as stream:
        stream.write(text)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
