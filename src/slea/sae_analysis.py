import argparse
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import spearmanr
import torch

from .artifacts import code_identity, guard_write_path, load_paths, sha256_file
from .prompts import LANGUAGES


MS = [50, 100, 200, 500]


def validate_profiles(a, b):
    d_sae = a["d_sae"]
    if not isinstance(d_sae, int) or d_sae < 1000:
        raise ValueError("SAE rank analyses require at least 1000 features")
    if a["layer"] != 11 or a["topk_sae"] != 100:
        raise ValueError("Expected layer-11 TopK-100 residual aggregates")
    for source, fields in ((a, ("mean_diff", "mean_absdiff")), (b, ("mean_act", "freq"))):
        for field in fields:
            values = source[field]
            if set(values) != set(LANGUAGES) or any(
                    value.shape != (d_sae,) or value.dtype != torch.float32 or value.device.type != "cpu"
                    or not torch.isfinite(value).all() for value in values.values()):
                raise ValueError("Expected finite CPU float32 aggregates for all five languages")
    for counts in (a["n_per_lang"], b["n"]):
        if set(counts) != set(LANGUAGES) or any(not isinstance(n, int) or n < 1 for n in counts.values()):
            raise ValueError("Aggregate sample counts must cover all five languages")
    md = torch.stack([a["mean_diff"][l] for l in LANGUAGES])
    mad = torch.stack([a["mean_absdiff"][l] for l in LANGUAGES])
    act = torch.stack([b["mean_act"][l] for l in LANGUAGES])
    frq = torch.stack([b["freq"][l] for l in LANGUAGES])
    if (mad < 0).any() or (act < 0).any() or (act.sum(1) <= 0).any() or (frq < 0).any() or (frq > 1).any():
        raise ValueError("Invalid activation magnitudes, profiles, or firing frequencies")
    return md, mad, act, frq


def analyze_profiles(a, b):
    md, mad, act, frq = validate_profiles(a, b)
    d_sae = a["d_sae"]
    act_n = act / act.sum(1, keepdim=True)
    spec = torch.zeros_like(act_n)
    spec_f = torch.zeros_like(frq)
    for i in range(5):
        oth = [j for j in range(5) if j != i]
        spec[i] = act_n[i] - act_n[oth].max(0).values
        spec_f[i] = frq[i] - frq[oth].max(0).values
    out = {"n_facts": a["n_per_lang"], "n_sent": b["n"], "d_sae": d_sae,
           "per_lang": {}, "random_baseline": {}}
    rng = np.random.RandomState(0)
    for M in MS:
        r1 = set(np.argsort(rng.randn(d_sae))[-M:])
        r2 = set(np.argsort(rng.randn(d_sae))[-M:])
        out["random_baseline"][M] = len(r1 & r2) / M
    for i, lang in enumerate(LANGUAGES):
        row = {"jaccard": {}, "dir_neg_frac": {}, "spearman": None, "top_features": {}}
        mad_i = mad[i]
        for M in MS:
            res_set = set(torch.topk(mad_i, M).indices.tolist())
            idn_set = set(torch.topk(spec[i], M).indices.tolist())
            idnf_set = set(torch.topk(spec_f[i], M).indices.tolist())
            inter = res_set & idn_set
            row["jaccard"][M] = {"act": len(inter) / len(res_set | idn_set),
                                 "freq": len(res_set & idnf_set) / len(res_set | idnf_set),
                                 "n_overlap_act": len(inter)}
            diffs = md[i][list(res_set)]
            row["dir_neg_frac"][M] = float((diffs < 0).float().mean())
            row["top_features"][M] = sorted(res_set)[:20]
        u = set(torch.topk(mad_i, 1000).indices.tolist()) | set(torch.topk(spec[i], 1000).indices.tolist())
        ui = torch.tensor(sorted(u))
        rho, p = spearmanr(mad_i[ui].numpy(), spec[i][ui].numpy())
        row["spearman"] = {"rho": float(rho), "p": float(p), "n": len(ui)}
        rho2, p2 = spearmanr(mad_i[ui].numpy(), spec_f[i][ui].numpy())
        row["spearman_freq"] = {"rho": float(rho2), "p": float(p2)}
        out["per_lang"][lang] = row
    top50 = [torch.topk(mad[i], 50).indices for i in range(5)]
    fire = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            fire[i, j] = act_n[j][top50[i]].mean().item()
    out["fire_matrix_top50"] = fire.tolist()
    firen = fire / fire.max(1, keepdims=True)
    out["fire_matrix_top50_rownorm"] = firen.tolist()
    xlang = {}
    for M in [100, 200]:
        tops = [set(torch.topk(mad[i], M).indices.tolist()) for i in range(5)]
        mat = np.zeros((5, 5))
        for i in range(5):
            for j in range(5):
                mat[i, j] = len(tops[i] & tops[j]) / len(tops[i] | tops[j])
        xlang[M] = mat.tolist()
    out["xlang_diff_jaccard"] = xlang
    dirtest = {}
    for i, lang in enumerate(LANGUAGES):
        row = {}
        for M in [50, 100, 200]:
            iset = torch.topk(spec[i], M).indices
            obs = md[i][iset].mean().item()
            rand_means = np.array([
                md[i][torch.tensor(rng.choice(d_sae, M, replace=False))].mean() for _ in range(1000)])
            z = (obs - rand_means.mean()) / (rand_means.std() + 1e-12)
            row[M] = {"mean_diff": obs, "z": float(z), "neg_frac": float((md[i][iset] < 0).float().mean())}
        dirtest[lang] = row
    out["identity_feature_direction"] = dirtest
    signed_ov = {}
    for i, lang in enumerate(LANGUAGES):
        smd = md[i].abs()
        row = {}
        for M in [50, 100, 200]:
            rset = set(torch.topk(smd, M).indices.tolist())
            iset = set(torch.topk(spec[i], M).indices.tolist())
            row[M] = {"overlap": len(rset & iset), "neg_frac": float((md[i][list(rset)] < 0).float().mean())}
        signed_ov[lang] = row
    out["signed_rank_overlap"] = signed_ov
    out["mean_top200_absdiff"] = {
        lang: float(mad[i][torch.topk(mad[i], 200).indices].mean()) for i, lang in enumerate(LANGUAGES)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--residuals", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = load_paths(args.paths)
    output = guard_write_path(args.output).resolve()
    if not output.is_relative_to(paths["output_root"]):
        raise ValueError("SAE analysis must be saved inside the external output root")
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    a = torch.load(args.residuals, map_location="cpu", weights_only=True)
    b = torch.load(args.profiles, map_location="cpu", weights_only=True)
    result = {"result_origin": "analysis_of_provided_aggregate_tensors", "measurements": analyze_profiles(a, b),
              "inputs": {"residuals": {"path": str(args.residuals.resolve()), "sha256": sha256_file(args.residuals)},
                         "profiles": {"path": str(args.profiles.resolve()), "sha256": sha256_file(args.profiles)}},
              "analysis_code_sha256": code_identity(),
              "environment": {"torch": str(torch.__version__), "numpy": np.__version__, "scipy": scipy.__version__, "threads": 1},
              "protocol": {"specificity": "row-normalized language activation minus maximum of other languages",
                           "spearman_scope": "union of top-1000 residual and specificity features",
                           "rng": "numpy.random.RandomState(0)", "random_direction_samples": 1000,
                           "random_draw_order": "all random baseline vectors, then language-major M=50/100/200 direction sets",
                           "random_baseline_statistic": "intersection divided by M, retained from legacy; not Jaccard",
                           "primary_difference": "SAE(shared-key counterfactual) minus SAE(cached-language-key counterfactual)"},
              "limitations": ["Aggregate hashes alone do not authenticate how the input tensors were generated.",
                              "This command does not run, edit, or restore a model; it does not establish new Part A/B execution.",
                              "Plotting and SAE activation capture are not included."]}
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with output.open("x") as stream:
        stream.write(text)
    print(json.dumps({lang: {"rho": result["measurements"]["per_lang"][lang]["spearman"]["rho"],
                            "identity_z_top100": result["measurements"]["identity_feature_direction"][lang][100]["z"]}
                      for lang in LANGUAGES}, allow_nan=False))


if __name__ == "__main__":
    main()
