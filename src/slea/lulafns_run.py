"""Run the paper-faithful LU-LAFNs adaptation against SLEA's common protocol."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

import torch
import yaml

from .artifacts import code_identity, digest_json, file_identity, guard_write_path, load_paths, write_json
from .data import load_entries
from .lulafns import CachedDelta, SubjectDeltaCache, collect_lafn_masks, evaluate_lulafns_cache, optimize_lafn_delta
from .pipeline import load_model, pre_predictions
from .prompts import LANGUAGES


def subject_complete(entry) -> bool:
    """LU-LAFNs needs an exact subject span for both injection and retrieval."""
    for data in entry["eval"].values():
        subject = data["subject"]
        if subject not in data["prompt"] or any(subject not in prompt for prompt in data["rephrase_prompts"]):
            return False
    return True


def load_subject_complete_entries(dataset: Path, n: int, offset: int):
    """Freeze an eligible subset before generation/editing; never drop cases post hoc."""
    all_entries = load_entries(dataset, None)
    eligible = [entry for entry in all_entries if subject_complete(entry)]
    selected = eligible[offset:offset + n]
    if len(selected) != n:
        raise ValueError("The requested number of strict subject-complete facts is unavailable")
    return selected, {"policy": "strict_subject_complete", "population": len(all_entries), "eligible": len(eligible),
                      "offset_within_eligible": offset, "selected_case_ids": [entry["case_id"] for entry in selected]}


def load_and_validate_paraphrases(path: Path, entries, expected_count: int, *, require_approval: bool = True):
    """Load the frozen, generated localization corpus and reject protocol leaks."""
    document = json.loads(path.read_text())
    if document.get("schema") != "lulafns-paraphrases-v1":
        raise ValueError("Expected a lulafns-paraphrases-v1 artifact")
    if require_approval and document.get("review_status") != "approved":
        raise ValueError("LU-LAFNs localization paraphrases require recorded semantic review before editing")
    if not isinstance(document.get("generator"), dict) or not document["generator"].get("model"):
        raise ValueError("The paraphrase artifact must identify its generator model")
    cases = document.get("cases")
    if not isinstance(cases, dict):
        raise ValueError("The paraphrase artifact needs a cases mapping")
    selected = {}
    audit = {"path": str(path.resolve()), "sha256": digest_json(document), "cases": {}}
    for entry in entries:
        key = str(entry["case_id"])
        value = cases.get(key)
        if not isinstance(value, dict):
            raise ValueError(f"No localization paraphrases for case {key}")
        selected[key] = {}
        audit["cases"][key] = {}
        for language in LANGUAGES:
            rows = value.get(language)
            if not isinstance(rows, list) or len(rows) != expected_count:
                raise ValueError(f"Case {key} language {language} must contain exactly {expected_count} paraphrases")
            if any(not isinstance(text, str) or not text.strip() for text in rows):
                raise ValueError(f"Case {key} language {language} contains an empty paraphrase")
            if len(set(rows)) != len(rows):
                raise ValueError(f"Case {key} language {language} contains duplicate paraphrases")
            evaluation_text = {entry["eval"][language]["prompt"], *entry["eval"][language]["rephrase_prompts"]}
            overlap = sorted(set(rows) & evaluation_text)
            if overlap:
                raise ValueError(f"Localization corpus leaks E/G paraphrases for case {key}/{language}: {overlap[:1]}")
            selected[key][language] = rows
            audit["cases"][key][language] = {"count": len(rows), "unique": len(set(rows)),
                                              "sha256": digest_json(rows)}
    return selected, audit


def input_hashes(paths):
    """Hash the input assets this cache editor actually reads (no covariance)."""
    identity_cache = paths["cache_root"] / "file_identities"
    result = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"):
        result[f"model/{name}"] = file_identity(paths["model"] / name, identity_cache)
    split = paths["dataset"] / "test"
    state = json.loads((split / "state.json").read_text())
    for name in ("state.json", "dataset_info.json", *[row["filename"] for row in state["_data_files"]]):
        result[f"dataset/test/{name}"] = file_identity(split / name, identity_cache)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--paraphrases", type=Path, required=True)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run-id")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    required = {"method", "model_id", "model_revision", "dataset_id", "dataset_revision", "languages", "layers",
                "fact_token", "beta", "paraphrases_per_language", "selection", "v_num_grad_steps", "v_lr", "v_weight_decay",
                "clamp_norm_factor", "kl_factor", "context_templates", "kl_templates"}
    if set(config) != required or config["method"] != "lulafns_paper_faithful_adaptation":
        parser.error("Invalid LU-LAFNs adaptation configuration")
    if (config["languages"] != LANGUAGES or config["fact_token"] != "subject_last" or config["beta"] != 0.0
            or config["selection"] != "strict_subject_complete"):
        parser.error("This runner only implements the registered five-language beta=0 paper adaptation")
    if any(len(config["context_templates"].get(lang, ())) != 5 for lang in LANGUAGES):
        parser.error("Expected bare plus four frozen rewrite templates in every language")
    if any("{}" not in config["kl_templates"].get(lang, "") for lang in LANGUAGES):
        parser.error("Every KL anchor needs a subject placeholder")
    if args.n < 1 or args.offset < 0:
        parser.error("n must be positive and offset nonnegative")

    paths = load_paths(args.paths)
    entries, selection_audit = load_subject_complete_entries(paths["dataset"], args.n, args.offset)
    pgs, pgs_audit = load_and_validate_paraphrases(args.paraphrases, entries, config["paraphrases_per_language"])
    run_id = args.run_id or f"lulafns-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    if "/" in run_id or run_id in {"", ".", ".."}:
        parser.error("run-id must be a simple directory name")
    output = guard_write_path(paths["output_root"] / run_id)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    started = time.monotonic()
    manifest = {
        "run_id": run_id, "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "result_origin": "new_execution", "method": config["method"], "config": config,
        "n": args.n, "offset": args.offset, "case_ids": [entry["case_id"] for entry in entries], "selection_audit": selection_audit,
        "paraphrase_audit": pgs_audit, "code_sha256": code_identity(), "asset_hashes": input_hashes(paths),
    }
    write_json(output / "manifest.json", manifest)
    try:
        model, tokenizer = load_model(paths["model"], args.device)
        pre = pre_predictions(model, tokenizer, entries, args.device)
        cache = SubjectDeltaCache()
        edit_audit = {}
        for index, entry in enumerate(entries):
            case_id = entry["case_id"]
            masks, locator = collect_lafn_masks(model, tokenizer, pgs[str(case_id)], config["layers"], config["beta"], device=args.device)
            requests = {language: {name: entry["eval"][language][name] for name in ("prompt", "subject", "target_new")}
                        for language in LANGUAGES}
            deltas, optimizer = optimize_lafn_delta(
                model, tokenizer, requests, masks, config["context_templates"], config["kl_templates"],
                v_lr=config["v_lr"], v_num_grad_steps=config["v_num_grad_steps"], kl_factor=config["kl_factor"],
                v_weight_decay=config["v_weight_decay"], clamp_norm_factor=config["clamp_norm_factor"], device=args.device,
            )
            aliases = tuple(dict.fromkeys(entry["eval"][language]["subject"] for language in LANGUAGES))
            cache.add(CachedDelta(case_id, aliases, deltas))
            edit_audit[str(case_id)] = {"locator": locator, "optimizer": optimizer, "aliases": list(aliases)}
            torch.save({"case_id": case_id, "aliases": aliases, "masks": masks, "deltas": deltas}, output / f"case_{case_id}_delta.pt")
            print(f"[lulafns] optimized {index + 1}/{len(entries)} case={case_id}", flush=True)
        result = evaluate_lulafns_cache(model, tokenizer, entries, cache, pre, args.device)
        result["edit_audit"] = edit_audit
        result["elapsed_seconds"] = time.monotonic() - started
        write_json(output / "result.json", result)
        manifest.update({"status": "completed", "completed_utc": datetime.now(timezone.utc).isoformat(),
                         "elapsed_seconds": result["elapsed_seconds"]})
        write_json(output / "manifest.json", manifest)
        print(json.dumps(result["aggregate"]["mean"], ensure_ascii=False), flush=True)
    except Exception as exc:
        manifest.update({"status": "failed", "failed_utc": datetime.now(timezone.utc).isoformat(),
                         "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.monotonic() - started})
        write_json(output / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    main()
