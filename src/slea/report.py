import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import io
import json
from pathlib import Path

import numpy as np

from .artifacts import guard_write_path, sha256_file
from .benchmarks import BMIKE_LANGUAGES
from .pipeline import aggregate, heldout_locality
from .prompts import LANGUAGES


def verify_result(result):
    entries = result["per_entry"]
    expected_languages = BMIKE_LANGUAGES if result.get("benchmark") == "bmike15" else LANGUAGES
    languages = result.get("languages", expected_languages)
    if languages != expected_languages:
        raise ValueError("Result language order does not match the benchmark protocol")
    if result["n_edit"] != result["n_eval"] or result["n_eval"] != len(entries):
        raise ValueError("Edit count, evaluation count, and result length must match")
    neighborhood = result.get("evaluation_neighborhood", "original")
    if neighborhood not in {"original", "fresh"}:
        raise ValueError("Unknown evaluation-neighborhood protocol")
    if neighborhood == "fresh":
        if result.get("benchmark", "multi_counterfact") != "multi_counterfact" or "heldout_locality" in result:
            raise ValueError("Fresh-neighborhood evaluation cannot be combined with this benchmark or positional halves")
        from .neighborhoods import verify_fresh_neighborhoods
        verify_fresh_neighborhoods(result)
    elif "fresh_neighborhoods" in result:
        raise ValueError("Fresh-neighborhood evidence requires an explicit protocol label")
    ids = [row["case_id"] for row in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs in result")
    for row in entries:
        if set(row["lang_results"]) != set(languages) or set(row["prompt_details"]) != set(languages):
            raise ValueError("Per-entry language coverage does not match the benchmark")
        for lang in languages:
            details = row["prompt_details"][lang]
            if not details["neighbors"] and neighborhood != "fresh":
                raise ValueError("Empty locality groups require the explicit fresh-neighborhood protocol")
            expected = {
                "efficacy": float(details["edit"]["ll_new"] > details["edit"]["ll_true"]),
                "generality": None if result.get("benchmark") == "mlake" else
                    sum(p["margin"] > 0 for p in details["paraphrases"]) / len(details["paraphrases"]),
                "locality": sum(p["pre_prediction"].strip() == p["post_prediction"].strip()
                                for p in details["neighbors"]) / len(details["neighbors"]) if details["neighbors"] else 1.0,
            }
            for key, value in expected.items():
                recorded = row["lang_results"][lang][key]
                if value is None:
                    matches = recorded is None and not details["paraphrases"]
                else:
                    matches = recorded is not None and np.isclose(value, recorded, atol=1e-12, rtol=0)
                if not matches:
                    raise ValueError(f"Per-prompt aggregation mismatch: {row['case_id']} {lang} {key}")
    actual = aggregate(entries)
    for lang in [*languages, "mean"]:
        for metric, value in actual[lang].items():
            recorded = result["aggregate"][lang][metric]
            matches = recorded is None if value is None else recorded is not None and np.isclose(value, recorded, atol=1e-12, rtol=0)
            if not matches:
                raise ValueError(f"Aggregate mismatch: {lang} {metric}")
    if "heldout_locality" in result:
        for lang, value in heldout_locality(entries).items():
            if not np.isclose(value, result["heldout_locality"][lang], atol=1e-12, rtol=0):
                raise ValueError(f"Held-out aggregate mismatch: {lang}")
    if result.get("benchmark") == "mlake":
        from .qa import verify_qa
        verify_qa(result["qa"], ids)
    return actual


def display_score(value):
    return "N/A" if value is None else str(Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def load_run(path):
    path = Path(path)
    result = json.loads(path.read_text())
    manifest = json.loads((path.parent / "manifest.json").read_text())
    if manifest["status"] != "completed" or not manifest.get("weights_restored"):
        raise ValueError(f"Run did not finish and restore its weights: {path}")
    if result["run_id"] != manifest["run_id"] or [row["case_id"] for row in result["per_entry"]] != manifest["case_ids"]:
        raise ValueError("Result and manifest identities differ")
    for field in ("languages", "value_languages"):
        if field in result and result[field] != manifest["config"].get(field, LANGUAGES):
            raise ValueError("Result and manifest language coverage differ")
    if result.get("evaluation_neighborhood", "original") != manifest["config"].get("evaluation_neighborhood", "original"):
        raise ValueError("Result and manifest evaluation-neighborhood protocols differ")
    if result.get("evaluation_neighborhood") == "fresh" and (
            result["fresh_neighborhoods"]["seed"] != manifest["config"]["neighbor_seed"]
            or result["fresh_neighborhoods"]["selected_prompt_sha256"] != manifest["evaluation_prompt_sha256"]):
        raise ValueError("Result and manifest fresh-neighborhood identities differ")
    verify_result(result)
    if result.get("evaluation_neighborhood") == "fresh":
        record = result["fresh_neighborhoods"]
        identity = record["generator_identity"]
        events = [event for event in manifest["cache_events"] if event["name"] == "fresh_neighbors"]
        from .artifacts import digest_json
        if (len(events) != 1 or events[0]["artifact_identity_sha256"] != digest_json(identity)
                or identity["code_sha256"] != manifest["code_sha256"]
                or identity["dataset_assets"] != {key: value for key, value in manifest["assets"].items() if key.startswith("dataset/")}
                or record["selection_offset"] != manifest["config"]["offset"]):
            raise ValueError("Fresh-neighborhood source differs from the recorded generator artifact")
    return result, manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--full-precision", action="store_true")
    args = parser.parse_args()
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    columns = ["run_id", "arm", "n_edit", "n_eval", "origin", "efficacy", "generality", "locality", "qa_e", "qa_o"]
    if args.full_precision:
        columns += ["model_id", "benchmark", "languages", "value_languages", "value_mode", "evaluation_neighborhood",
                    "protection_split", "heldout_raw_locality", "alpha", "mom2_update_weight", "tau", "cap", "pins",
                    "selector", "context_seed", "seconds", "result_sha256", "manifest_sha256", "run_code_sha256"]
    writer.writerow(columns)
    for path in args.results:
        result, manifest = load_run(path)
        scores = result["aggregate"]["mean"]
        qa_scores = result.get("qa", {}).get("aggregate", {}).get("mean", {})
        format_score = (lambda value: "N/A" if value is None else value) if args.full_precision else display_score
        row = [result["run_id"], result["condition"], result["n_edit"], result["n_eval"], result["result_origin"],
               *[format_score(scores[m]) for m in ("efficacy", "generality", "locality")],
               *[format_score(qa_scores[m]) if m in qa_scores else "" for m in ("qa_e", "qa_o")]]
        if args.full_precision:
            config = manifest["config"]
            languages = config.get("languages", LANGUAGES)
            row += [config["model_id"], config.get("dataset_format", "multi_counterfact"), ";".join(languages),
                    ";".join(config.get("value_languages", languages)), config.get("value_mode", "uniform"),
                    config.get("evaluation_neighborhood", "original"), config.get("protection_split", "all"),
                    float(np.mean(list(result["heldout_locality"].values()))) if "heldout_locality" in result else "",
                    *[config.get(field, "") for field in ("alpha", "mom2_update_weight", "tau", "cap", "pins", "selector", "context_seed")],
                    manifest["seconds"], sha256_file(path), sha256_file(path.parent / "manifest.json"), manifest["code_sha256"]]
        writer.writerow(row)
    if args.output:
        destination = guard_write_path(args.output).resolve()
        roots = {path.resolve().parent.parent for path in args.results}
        if destination.is_relative_to(Path(__file__).resolve().parents[2]):
            raise ValueError("Generated results must be written outside the repository")
        if not any(destination.is_relative_to(root) for root in roots):
            raise ValueError("Save the summary inside an input run's external output root")
        with destination.open("x") as stream:
            stream.write(buffer.getvalue())
    else:
        print(buffer.getvalue(), end="")


if __name__ == "__main__":
    main()
