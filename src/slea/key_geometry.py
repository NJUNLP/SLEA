import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .artifacts import code_identity, digest_json, file_identity, guard_write_path, identify_assets, load_paths, sha256_file
from .data import load_entries
from .neighborhoods import extract_span
from .prepared import check_config
from .prompts import LANGUAGES
from .qp import combined_A, maxmin_key, optimal_key_stats
from .report import load_run


PAIRS = [(i, j) for i in range(5) for j in range(i + 1, 5)]
PAIR_NAMES = [f"{LANGUAGES[i]}-{LANGUAGES[j]}" for i, j in PAIRS]


def load_analysis_inputs(directory, paths, names):
    _, manifest = load_run(directory / "result.json")
    config = manifest["config"]
    if (config.get("dataset_format", "multi_counterfact") != "multi_counterfact"
            or config.get("languages", LANGUAGES) != LANGUAGES
            or config["fact_token"] != "subject_last" or len(config["layers"]) != 5):
        raise ValueError("Key diagnostics require five-language Multi-CounterFact subject keys and five edit layers")
    entries = load_entries(paths["dataset"], config["n"], config["offset"])
    ids = [entry["case_id"] for entry in entries]
    assets = identify_assets(paths, config)
    if manifest["assets"] != assets or manifest["case_ids"] != ids:
        raise ValueError("Key analysis inputs differ from the recorded run")
    values, events = {}, []
    for name in names:
        records = [record for record in manifest["cache_events"] if record["name"] == name]
        if len(records) != 1:
            raise ValueError(f"Expected exactly one recorded {name} artifact")
        record = records[0]
        checksum = file_identity(record["path"], paths["cache_root"] / "file_identities")
        saved = torch.load(record["path"], map_location="cpu", weights_only=True, mmap=True)
        identity = saved["identity"]
        if "sha256" in record:
            if checksum != record["sha256"] or digest_json(identity) != record["artifact_identity_sha256"]:
                raise ValueError(f"Recorded artifact changed: {name}")
        elif any(identity[field] != manifest[field] for field in ("config", "case_ids", "assets", "code_sha256")):
            raise ValueError(f"Unsealed native artifact differs from its producer: {name}")
        if identity["assets"] != assets or identity["case_ids"] != ids or identity["entries_sha256"] != digest_json(entries):
            raise ValueError(f"Artifact inputs differ from the selected facts: {name}")
        check_config(identity["config"], config)
        if name == "inverse_metrics" and identity["config"]["mom2_update_weight"] != config["mom2_update_weight"]:
            raise ValueError("Inverse metric covariance weight mismatch")
        values[name] = saved["value"]
        events.append({**record, "sha256": checksum, "artifact_identity_sha256": digest_json(identity),
                       "artifact_code_sha256": identity["code_sha256"],
                       "digest_origin": record.get("digest_origin", "producer_event" if "sha256" in record else "post_run_analysis")})
    return manifest, entries, values, events


def layer_keys(keys, matrices, layer):
    K = torch.stack([fact[layer].double().cpu() for fact in keys])
    M = matrices[layer].double().cpu()
    if (K.ndim != 3 or K.shape[1] != 5 or M.shape != (K.shape[2], K.shape[2])
            or not torch.isfinite(K).all() or not torch.isfinite(M).all() or (K.norm(dim=2) == 0).any()):
        raise ValueError("Expected finite, nonzero five-language keys and a matching inverse metric")
    return K, M


def key_grams(K, M):
    metric_keys = (K.reshape(-1, K.shape[-1]) @ M).reshape(K.shape)
    return metric_keys @ K.transpose(1, 2)


def analyze_keys(keys, matrices, layers, tau_weak=0.62):
    n = len(keys)
    if n < 2 or len(layers) != 5:
        raise ValueError("Key geometry requires at least two facts and five ordered layers")
    cosine = np.zeros(n)
    pair_cosine = np.zeros((n, 10))
    S = np.zeros((n, 5, 5))
    for li, layer in enumerate(layers):
        K, M = layer_keys(keys, matrices, layer)
        normalized = K / K.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cosines = normalized @ normalized.transpose(1, 2)
        tri = np.array([[float(cosines[fi, i, j]) for i, j in PAIRS] for fi in range(n)])
        cosine += tri.mean(1)
        pair_cosine += tri
        grams = key_grams(K, M).numpy()
        for fi in range(n):
            S[fi, li], _, _ = optimal_key_stats(grams[fi])
        print(f"[key-geometry] layer={layer} facts={n}", flush=True)
    cosine /= len(layers)
    pair_cosine /= len(layers)
    A = np.array([combined_A(list(S[fi])) for fi in range(n)])
    amins = A.min(1)
    return {"layers": layers, "cosine": {"mean": float(cosine.mean()), "std": float(cosine.std())},
            "pair_cosine_mean": {name: float(pair_cosine[:, i].mean()) for i, name in enumerate(PAIR_NAMES)},
            "amin": {"mean": float(amins.mean()), "std": float(amins.std()),
                     "min": float(amins.min()), "max": float(amins.max())},
            "weak_fact_count": int((amins < tau_weak).sum()), "tau_weak": tau_weak,
            "amin_per_fact": amins.tolist(), "cosine_per_fact": cosine.tolist(),
            "pair_cosine_per_fact": pair_cosine.tolist(), "single_layer_firing": S.tolist(),
            "combined_firing": A.tolist()}


def qp_mean_cosine(a, b):
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-30))


def analyze_qp_mean(keys, matrices, layers):
    if len(keys) < 2 or layers != [7, 8, 9, 10, 11]:
        raise ValueError("QP-versus-mean geometry requires Qwen3-8B layers and at least two facts")
    output = {"primary_layer": 11, "ranks": [1, 4, 16, 64], "per_layer": {}, "summary": {}}
    for layer in layers:
        Kall, M = layer_keys(keys, matrices, layer)
        means = Kall.mean(0)
        global_mean = means.mean(0)
        deviations = means - global_mean
        metric_keys = (Kall.reshape(-1, Kall.shape[-1]) @ M.T).reshape(Kall.shape)
        row = {name: [] for name in ("cos_qp_mean", "rel_diff", "m_diff", "cos_d_worst", "worst_lang", "ratio_perp",
                                     "min_fire_qp", "min_fire_mean", "max_fire_qp", "fire_std_qp", "fire_std_mean", "s_qp", "s_mean")}
        row["cos_d_dev"] = {lang: [] for lang in LANGUAGES}
        row["svd_explained"] = {str(rank): [] for rank in output["ranks"]}
        if layer == 11:
            row["exp2"] = {name: {lang: [] for lang in LANGUAGES} for name in
                           ("cos_qp_l", "cos_mean_l", "qp_pull", "s_qp_l", "s_mean_l", "s_self_l", "ratio_qp", "ratio_mean")}
        differences, centered = [], []
        for fi, K in enumerate(Kall):
            Mk = metric_keys[fi].T
            G = K @ Mk
            _, coefficient, norm = optimal_key_stats(G.numpy())
            qp = torch.tensor(coefficient, dtype=torch.float64) @ K / np.sqrt(norm)
            raw_mean = K.mean(0)
            mean = raw_mean / torch.sqrt(raw_mean @ (M @ raw_mean))
            difference = qp - mean
            differences.append(difference)
            row["cos_qp_mean"].append(qp_mean_cosine(qp, mean))
            row["rel_diff"].append(float(difference.norm() / qp.norm()))
            row["m_diff"].append(float(torch.sqrt((difference @ (M @ difference)).clamp_min(1e-30))))
            sq, sm, ss = (qp @ Mk).tolist(), (mean @ Mk).tolist(), G.diag().tolist()
            row["s_qp"].append(sq)
            row["s_mean"].append(sm)
            row["min_fire_qp"].append(min(sq))
            row["min_fire_mean"].append(min(sm))
            row["max_fire_qp"].append(max(sq))
            row["fire_std_qp"].append(float(np.std(sq)))
            row["fire_std_mean"].append(float(np.std(sm)))
            worst = int(np.argmin(sm))
            row["worst_lang"].append(worst)
            row["cos_d_worst"].append(qp_mean_cosine(difference, K[worst] - mean))
            for li, lang in enumerate(LANGUAGES):
                row["cos_d_dev"][lang].append(qp_mean_cosine(difference, deviations[li]))
            parallel = (difference @ (M @ mean)) * mean
            row["ratio_perp"].append(float((difference - parallel).norm() / difference.norm().clamp_min(1e-30)))
            centered.extend(K[li] - raw_mean for li in range(5))
            if layer == 11:
                for li, lang in enumerate(LANGUAGES):
                    cq, cm = qp_mean_cosine(qp, K[li]), qp_mean_cosine(mean, K[li])
                    values = (cq, cm, cq - cm, sq[li], sm[li], ss[li], sq[li] / ss[li], sm[li] / ss[li])
                    for name, value in zip(row["exp2"], values):
                        row["exp2"][name][lang].append(value)
        _, singular, vh = torch.linalg.svd(torch.stack(centered), full_matrices=False)
        row["svd_var_ratio_top64"] = (singular.square() / singular.square().sum()).tolist()[:64]
        for difference in differences:
            coefficients = vh @ difference
            norm = float(difference @ difference)
            for rank in output["ranks"]:
                row["svd_explained"][str(rank)].append(float(coefficients[:rank] @ coefficients[:rank] / norm) if norm else None)
        row["dev_norm"] = {lang: float(deviations[li].norm()) for li, lang in enumerate(LANGUAGES)}
        row["mu_global_norm"] = float(global_mean.norm())
        output["per_layer"][str(layer)] = row
        output["summary"][str(layer)] = {name: {"mean": float(np.mean(row[name])), "std": float(np.std(row[name]))}
                                          for name in ("cos_qp_mean", "cos_d_worst", "rel_diff", "ratio_perp", "min_fire_qp", "min_fire_mean")}
        print(f"[qp-mean] layer={layer} facts={len(keys)}", flush=True)
    return output


def analyze_rank4(keys, matrices, layers):
    if len(keys) < 2 or layers != [7, 8, 9, 10, 11]:
        raise ValueError("Rank-four probe requires Qwen3-8B layers and at least two facts")
    per_layer, original, residual = {}, [], []
    for layer in layers:
        K, M = layer_keys(keys, matrices, layer)
        means = K.mean(0)
        centered = means - means.mean(0, keepdim=True)
        _, singular, Vh = torch.linalg.svd(centered, full_matrices=False)
        V = Vh[:4].T
        projected = (K @ V) @ V.T
        Kr = K - projected
        shares = projected.square().sum(2) / K.square().sum(2)
        Go, Gr = key_grams(K, M), key_grams(Kr, M)
        eo, er = Go.diagonal(dim1=1, dim2=2), Gr.diagonal(dim1=1, dim2=2)
        firing = []
        for natural, gram in ((K, Go), (Kr, Gr)):
            stars = []
            for fi in range(len(keys)):
                _, c, bM = optimal_key_stats(gram[fi].numpy())
                stars.append(torch.tensor(c, dtype=torch.float64) @ natural[fi] / np.sqrt(bM))
            stars = torch.stack(stars)
            metric_star = stars @ M.T
            denominator = 1.0 + (stars * metric_star).sum(1)
            firing.append((natural * metric_star.unsqueeze(1)).sum(2) / denominator.unsqueeze(1))
        so, sr = firing
        original.append(so.numpy())
        residual.append(sr.numpy())
        per_layer[str(layer)] = {
            "pca_variance": (singular.square() / singular.square().sum()).tolist(),
            "energy_share": shares.tolist(), "metric_energy_retained": (er / eo).tolist(),
            "self_firing_original": (eo / (1 + eo)).tolist(), "self_firing_residual": (er / (1 + er)).tolist(),
            "qp_firing_original": so.tolist(), "qp_firing_residual": sr.tolist(),
            "energy_share_mean": shares.mean(0).tolist(), "energy_share_std": shares.std(0, correction=0).tolist()}
        print(f"[rank4] layer={layer} facts={len(keys)}", flush=True)
    Ao = np.stack([combined_A([s[fi] for s in original]) for fi in range(len(keys))])
    Ar = np.stack([combined_A([s[fi] for s in residual]) for fi in range(len(keys))])
    return {"per_layer": per_layer, "combined_original": Ao.tolist(), "combined_residual": Ar.tolist(),
            "summary": {"original_language_mean": Ao.mean(0).tolist(), "residual_language_mean": Ar.mean(0).tolist(),
                        "original_mean": float(Ao.mean()), "residual_mean": float(Ar.mean()),
                        "original_mean_min": float(Ao.min(1).mean()), "residual_mean_min": float(Ar.min(1).mean())}}


def span_to_tokens(offsets, attn, span):
    s, e = span
    idxs = []
    for i, ((a, b), m) in enumerate(zip(offsets, attn)):
        if not m or (a == 0 and b == 0):
            continue
        if b > s and a < e:
            idxs.append(i)
    return idxs


def neighbor_token_metadata(entries, neighbors, tokenizer):
    metadata, matches = [], {lang: [0, 0] for lang in LANGUAGES}
    if tokenizer.padding_side != "right" or len(entries) != len(neighbors):
        raise ValueError("Neighbor cache requires right padding and matching fact count")
    for entry, neighbor in zip(entries, neighbors):
        prompts = [prompt for lang in LANGUAGES for prompt in entry["eval"][lang]["locality_prompts"]]
        if any(len(entry["eval"][lang]["locality_prompts"]) != 10 for lang in LANGUAGES):
            raise ValueError("Token probes require the original ten neighbors per language")
        encoded = tokenizer(prompts, padding=True, add_special_tokens=True, return_offsets_mapping=True, return_tensors="pt")
        lens = encoded["attention_mask"].sum(1)
        if not torch.equal(lens, neighbor["lens"]):
            raise ValueError("Retokenized prompt lengths differ from the cached representations")
        if any(value.shape[:2] != encoded["input_ids"].shape for value in neighbor["keys"].values()):
            raise ValueError("Neighbor position dimensions differ from the tokenizer")
        per_fact = {}
        for li, lang in enumerate(LANGUAGES):
            rows = []
            for slot in range(4):
                p = li * 10 + slot
                span = extract_span(prompts[p], lang)
                indices = span_to_tokens(encoded["offset_mapping"][p].tolist(), encoded["attention_mask"][p].tolist(), span) if span else []
                matches[lang][1] += 1
                matches[lang][0] += bool(indices)
                rows.append({"prompt": prompts[p], "span": None if span is None else list(span),
                             "subject": None if span is None else prompts[p][span[0]:span[1]],
                             "token_indices": indices or None, "cache_row": p, "last_position": int(lens[p]) - 1})
            per_fact[lang] = rows
        metadata.append(per_fact)
    return metadata, matches


def analyze_token_firing(entries, keys, neighbors, matrices, layers, tokenizer):
    if len(entries) < 2 or len(keys) != len(entries) or layers != [7, 8, 9, 10, 11]:
        raise ValueError("Token probes require matching Qwen3-8B facts and five edit layers")
    metadata, matches = neighbor_token_metadata(entries, neighbors, tokenizer)
    subject, summaries = {str(i): {} for i in range(len(entries))}, {}
    last = {mode: {kind: [] for kind in ("edit", "nb_own", "nb_cross")} for mode in ("en", "mean", "maxmin", "opt")}
    selected_rows = [li * 10 + slot for li in range(5) for slot in range(5)]
    for layer in layers:
        K, M = layer_keys(keys, matrices, layer)
        grams = key_grams(K, M)
        stars = []
        for fi in range(len(entries)):
            _, c, norm = optimal_key_stats(grams[fi].numpy())
            stars.append(torch.tensor(c, dtype=torch.float64) @ K[fi] / np.sqrt(norm))
        stars = torch.stack(stars)
        metric_stars = stars @ M.T
        denominators = 1.0 + (stars * metric_stars).sum(1)
        last_keys = []
        for neighbor in neighbors:
            tensor = neighbor["keys"][layer]
            last_keys.append(torch.stack([tensor[p, int(neighbor["lens"][p]) - 1].double() for p in selected_rows]))
        per_lang_subject, per_lang_last = {lang: [] for lang in LANGUAGES}, {lang: [] for lang in LANGUAGES}
        for fi, neighbor in enumerate(neighbors):
            for lang in LANGUAGES:
                records = []
                for item in metadata[fi][lang]:
                    p = item["cache_row"]
                    ti = item["token_indices"]
                    all_positions = (ti or []) + [item["last_position"]]
                    selected = neighbor["keys"][layer][p, all_positions].double()
                    values = (selected @ metric_stars[fi]).abs() / denominators[fi]
                    records.append({"subject_max": round(float(values[:-1].max()), 4) if ti else None,
                                    "subject_mean": round(float(values[:-1].mean()), 4) if ti else None,
                                    "last_abs": round(float(values[-1]), 4)})
                subject[str(fi)].setdefault(lang, {})[str(layer)] = records
                valid = [record for record in records if record["subject_max"] is not None]
                if valid:
                    per_lang_subject[lang].append(float(np.mean([record["subject_max"] for record in valid])))
                    per_lang_last[lang].append(float(np.mean([record["last_abs"] for record in valid])))
            natural = K[fi]
            mean = natural.mean(0)
            mean *= natural.norm(dim=-1).mean() / mean.norm()
            maxmin, _ = maxmin_key(natural.float(), M)
            controls = (natural[0], mean, maxmin.double(), stars[fi])
            stacked = torch.stack(controls)
            metric = stacked @ M.T
            denominator = 1.0 + (stacked * metric).sum(1)
            for ci, mode in enumerate(last):
                for kind, target in (("edit", natural), ("nb_own", last_keys[fi]), ("nb_cross", last_keys[(fi + 1) % len(entries)])):
                    last[mode][kind].append(float((target @ metric[ci] / denominator[ci]).mean()))
        pooled = [value for lang in LANGUAGES for value in per_lang_subject[lang]]
        matched = [value for lang in LANGUAGES for value in per_lang_last[lang]]
        summaries[str(layer)] = {
            "subject_mean": float(np.mean(pooled)) if pooled else None,
            "subject_std": float(np.std(pooled)) if pooled else None, "valid_fact_language_groups": len(pooled),
            "matched_last_abs_mean": float(np.mean(matched)) if matched else None,
            "subject_by_language": per_lang_subject, "matched_last_abs_by_language": per_lang_last}
        print(f"[token-firing] layer={layer} facts={len(entries)}", flush=True)
    last_summary = {mode: {kind: float(np.mean(value)) for kind, value in measures.items()} for mode, measures in last.items()}
    for record in last_summary.values():
        record["coupling_nb_edit"] = record["nb_own"] / max(record["edit"], 1e-9)
    return {"metadata": metadata, "span_matches": matches, "subject_per_fact": subject, "subject_summary": summaries,
            "last_token_signed_per_fact_layer": last, "last_token_signed_summary": last_summary,
            "last_token_array_order": "layer-major then fact-major",
            "protocol": {"subject": "first four prompts; absolute firing; four-decimal rounding before within-group mean",
                         "matched_last": "first four prompts with a matched subject span; absolute firing; not historical S12",
                         "historical_s12": "first five prompts per language; signed mean firing; next fact modulo n as cross-fact control",
                         "representations": "existing fp16 all-position cache from a batch of fifty prompts; no new model capture",
                         "annotations": "unchanged heuristic spans, not manual entity labels"}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank4", action="store_true")
    parser.add_argument("--token-firing", action="store_true")
    parser.add_argument("--qp-mean", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    paths = load_paths(args.paths)
    output = guard_write_path(args.output).resolve()
    if not output.is_relative_to(paths["output_root"]):
        raise ValueError("Save key analysis inside the external output root")
    if output.exists():
        raise FileExistsError(output)
    names = ("keys", "inverse_metrics", "neighbors") if args.token_firing else ("keys", "inverse_metrics")
    manifest, entries, values, events = load_analysis_inputs(args.run, paths, names)
    config = manifest["config"]
    if (args.rank4 or args.token_firing or args.qp_mean) and config["model_id"] != "Qwen/Qwen3-8B-Base":
        raise ValueError("The rank-four, token and QP-versus-mean probes are defined for Qwen3-8B")
    if len(values["keys"]) != len(entries):
        raise ValueError("Key cache cardinality differs from the run")
    measurements = analyze_keys(values["keys"], values["inverse_metrics"], config["layers"])
    result = {"result_origin": "new_analysis_of_recorded_new_keys", "n": len(entries),
              "model_id": config["model_id"], "case_ids": manifest["case_ids"], "languages": LANGUAGES,
              "measurements": measurements, "input_artifacts": events, "config": config,
              "producer_run_id": manifest["run_id"], "producer_manifest_sha256": sha256_file(args.run / "manifest.json"),
              "producer_code_sha256": manifest["code_sha256"], "analysis_code_sha256": code_identity(),
              "environment": {"torch": str(torch.__version__), "numpy": np.__version__, "threads": args.threads},
              "protocol": {"dtype": "float64", "pairs": PAIR_NAMES, "dispersion": "population standard deviation",
                           "aggregation": "ten pair cosines per fact, then mean over five layers, then facts",
                           "metric_origin": "new inverse of external precomputed second moments",
                           "no_model_execution": True}}
    if args.rank4:
        result["rank4"] = analyze_rank4(values["keys"], values["inverse_metrics"], config["layers"])
        result["protocol"]["rank4"] = "project raw keys off centered global language means; residual QP fires against residual keys"
    if args.qp_mean:
        result["qp_mean"] = analyze_qp_mean(values["keys"], values["inverse_metrics"], config["layers"])
        result["protocol"]["qp_mean"] = {"keys": "QP and arithmetic mean direction, both unit M-norm",
                                         "firing_fields": "historical metric numerators k.T M k_l, not divided by the single-pair denominator 2",
                                         "worst_language": "argmin mean-key numerator per fact and layer",
                                         "svd": "within-fact centered language keys, stacked across facts; zero-difference projection fraction is null"}
    if args.token_firing:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(paths["model"]), local_files_only=True, trust_remote_code=False, padding_side="right")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        result["token_firing"] = analyze_token_firing(entries, values["keys"], values["neighbors"],
                                                    values["inverse_metrics"], config["layers"], tokenizer)
    with output.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"cosine": measurements["cosine"], "amin": measurements["amin"],
                      "weak_fact_count": measurements["weak_fact_count"]}))


if __name__ == "__main__":
    main()
