import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats as sstats

from .artifacts import code_identity, guard_write_path, sha256_file
from .report import load_run

SEED = 20260720


def per_fact(d, metric):
    return {str(e['case_id']): float(np.mean([lr[metric] for lr in e['lang_results'].values()])) for e in d['per_entry']}


def wilcoxon_loc(A, B):
    common = sorted(set(A) & set(B))
    diff = np.array([A[c] - B[c] for c in common])
    n = len(diff)
    nz = diff[diff != 0]
    w = sstats.wilcoxon(diff, alternative='two-sided') if len(nz) > 0 else None
    rng = np.random.default_rng(SEED)
    boots = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(10000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {'n': n, 'mean_diff': float(diff.mean()), 'ci_lo': float(lo), 'ci_hi': float(hi), 'wilcoxon_p': float(w.pvalue) if w else None, 'wins': int((diff > 0).sum()), 'ties': int((diff == 0).sum()), 'losses': int((diff < 0).sum())}


def mcnemar_eff(d_a, d_b):
    map_a = {(str(e['case_id']), l): int(e['lang_results'][l]['efficacy']) for e in d_a['per_entry'] for l in e['lang_results']}
    map_b = {(str(e['case_id']), l): int(e['lang_results'][l]['efficacy']) for e in d_b['per_entry'] for l in e['lang_results']}
    common = sorted(set(map_a) & set(map_b))
    a = np.array([map_a[k] for k in common])
    b = np.array([map_b[k] for k in common])
    b01 = int(((a == 1) & (b == 0)).sum())
    c01 = int(((a == 0) & (b == 1)).sum())
    disc = b01 + c01
    p = float(sstats.binomtest(min(b01, c01), disc, 0.5, alternative='two-sided').pvalue) if disc > 0 else 1.0
    return {'n_pairs': len(common), 'eff_a': float(a.mean()), 'eff_b': float(b.mean()), 'eff_diff': float(a.mean() - b.mean()), 'b': b01, 'c': c01, 'discordant': disc, 'exact_p': p}


def paired_statistics(first_path, second_path):
    first, first_manifest = load_run(first_path)
    second, second_manifest = load_run(second_path)
    if first_manifest["case_ids"] != second_manifest["case_ids"]:
        raise ValueError("Paired comparisons require identical ordered edit sets, not an intersection")
    if first_manifest["assets"] != second_manifest["assets"]:
        raise ValueError("Paired comparisons require the same model, data, and covariance inputs")
    first_languages = list(first["per_entry"][0]["lang_results"])
    if first_languages != list(second["per_entry"][0]["lang_results"]):
        raise ValueError("Paired comparisons require identical language coverage")
    neighborhood = first.get("evaluation_neighborhood", "original")
    if neighborhood != second.get("evaluation_neighborhood", "original"):
        raise ValueError("Paired comparisons require the same evaluation-neighborhood protocol")
    if neighborhood == "fresh" and first["fresh_neighborhoods"]["selected_prompt_sha256"] != second["fresh_neighborhoods"]["selected_prompt_sha256"]:
        raise ValueError("Paired comparisons require identical fresh evaluation prompts")
    import scipy
    return {"schema_version": 1, "result_origin": "statistics_from_new_executions",
            "first_run": first_manifest["run_id"], "second_run": second_manifest["run_id"],
            "first_result_sha256": sha256_file(first_path), "second_result_sha256": sha256_file(second_path),
            "first_config": first_manifest["config"], "second_config": second_manifest["config"],
            "case_ids": first_manifest["case_ids"], "languages": first_languages,
            "locality": wilcoxon_loc(per_fact(first, "locality"), per_fact(second, "locality")),
            "efficacy": mcnemar_eff(first, second),
            "protocol": {"bootstrap_seed": SEED, "bootstrap_resamples": 10000,
                         "bootstrap_rng": "numpy.random.default_rng", "ci_percentiles": [2.5, 97.5],
                         "alignment": "lexicographically_sorted_string_case_ids",
                         "wilcoxon": "two-sided; scipy default zero_method and method",
                         "efficacy_unit": "case_id,language", "mcnemar": "exact_two_sided_binomial"},
            "environment": {"numpy": np.__version__, "scipy": scipy.__version__},
            "analysis_code_sha256": code_identity()}


def routing_groups(first, second, diagnostic, threshold):
    ids = [str(value) for value in diagnostic["case_ids"]]
    minima = np.asarray(diagnostic["a_min"], dtype=float)
    first_rows = {str(row["case_id"]): row for row in first["per_entry"]}
    second_rows = {str(row["case_id"]): row for row in second["per_entry"]}
    weak = [str(value) for value in diagnostic["weak_facts"]]
    if (len(ids) != len(set(ids)) or minima.shape != (len(ids),) or not np.isfinite(minima).all()
            or set(ids) != set(first_rows) or set(ids) != set(second_rows)
            or len(first_rows) != len(first["per_entry"]) or len(second_rows) != len(second["per_entry"])
            or len(weak) != len(set(weak)) or diagnostic["weak_threshold"] != threshold
            or set(weak) != {cid for cid, value in zip(ids, minima) if value < threshold}):
        raise ValueError("Routing identities or threshold membership differ from the paired results")
    languages = list(first["per_entry"][0]["lang_results"])
    if any(set(row["lang_results"]) != set(languages) for row in [*first_rows.values(), *second_rows.values()]):
        raise ValueError("Routing analysis requires identical language coverage")
    if diagnostic["edit_pairs"] != len(ids) + (len(languages) - 1) * len(weak):
        raise ValueError("Routing edit-pair count differs from the recorded weak facts")
    groups = {}
    for name, members in (("all", set(ids)), ("strong", set(ids) - set(weak)), ("weak", set(weak))):
        ordered = sorted(members)
        if not ordered:
            groups[name] = {"case_ids": [], "n": 0, "first": None, "second": None, "locality": None, "efficacy": None, "locality_pearson": None}
            continue
        a = {"per_entry": [first_rows[cid] for cid in ordered]}
        b = {"per_entry": [second_rows[cid] for cid in ordered]}
        loc_a, loc_b = per_fact(a, "locality"), per_fact(b, "locality")
        x, y = np.array(list(loc_a.values())), np.array(list(loc_b.values()))
        summaries = [{metric: float(np.mean(list(per_fact(result, metric).values()))) for metric in ("efficacy", "generality", "locality")}
                     for result in (a, b)]
        groups[name] = {"case_ids": ordered, "n": len(ordered), "first": summaries[0], "second": summaries[1],
                        "locality": wilcoxon_loc(loc_a, loc_b), "efficacy": mcnemar_eff(a, b),
                        "locality_pearson": float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 and x.std() > 0 and y.std() > 0 else None,
                        "first_locality_per_fact": x.tolist(), "second_locality_per_fact": y.tolist()}
    return {"threshold": threshold, "amin_by_case": dict(zip(ids, minima.tolist())), "groups": groups,
            "protocol": {"unit": "language-mean metric per fact", "correlation": "numpy.corrcoef Pearson; weak subset reproduces BMIKE diagnostic",
                         "alignment": "diagnostic case IDs, then lexicographically sorted string IDs; no positional cross-run mask",
                         "empty_or_constant_correlation": "null", "difference": "first minus second"}}


def routed_statistics(first_path, second_path, routing_run):
    result = paired_statistics(first_path, second_path)
    first, first_manifest = load_run(first_path)
    second, second_manifest = load_run(second_path)
    if routing_run.resolve() not in {first_path.resolve().parent, second_path.resolve().parent}:
        raise ValueError("Routing run must be one of the compared executions")
    routing_manifest = first_manifest if routing_run.resolve() == first_path.resolve().parent else second_manifest
    if routing_manifest["arm"] != "fallback":
        raise ValueError("Expected the actual fallback execution's routing diagnostic")
    path = routing_run / "diagnostics.json"
    result["routing"] = routing_groups(first, second, json.loads(path.read_text()), routing_manifest["config"]["tau_weak"])
    result["routing"].update(run_id=routing_manifest["run_id"], diagnostic_sha256=sha256_file(path),
                             manifest_sha256=sha256_file(routing_run / "manifest.json"),
                             protection_split=routing_manifest["config"].get("protection_split", "all"))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--routing-run", type=Path)
    args = parser.parse_args()
    result = routed_statistics(args.first, args.second, args.routing_run) if args.routing_run else paired_statistics(args.first, args.second)
    if args.output:
        output = guard_write_path(args.output).resolve()
        roots = {path.resolve().parent.parent for path in (args.first, args.second)}
        if output.is_relative_to(Path(__file__).resolve().parents[2]) or not any(output.is_relative_to(root) for root in roots):
            raise ValueError("Statistics must be saved under an input run's external output root")
        with output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
