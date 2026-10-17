import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace
import uuid

import numpy as np
import torch
import yaml

from .artifacts import Cache, code_identity, digest_json, file_identity, guard_write_path, identify_assets, load_paths, write_json
from .data import load_entries, neighborhood_audit
from .benchmarks import BMIKE_LANGUAGES, load_bmike_entries
from .bmike import ARMS as BMIKE_ARMS, apply_bmike
from .firing import select_fire_positions
from . import memit_write
from .prepared import PreparedInputs
from .prompts import LANGUAGES
from .qp import opt_key_of
from .requests import make_easyedit_req
from .variants import ARMS, apply_variant
from .vendor import contexts


def resolve_config(config, args):
    config = dict(config)
    defaults = {"pins": 0 if args.arm == "fused" else 32, "selector": "greedy", "tau_weak": 0.62,
                "protection_split": "all", "projection_mode": "nullspace", "source_language": "en", "value_mode": "uniform",
                "evaluation_neighborhood": "original", "neighbor_seed": 20260721, "context_seed": None}
    for name, value in defaults.items():
        config.setdefault(name, value)
    for name in ("n", "offset", "alpha", "mom2_update_weight", "tau", "cap", *defaults):
        if getattr(args, name, None) is not None:
            config[name] = getattr(args, name)
    return config


def sample_contexts(model, tok, languages, seed, device):
    if seed is None:
        return {lang: contexts.get_context_templates(model, tok, lang) for lang in languages}
    device = torch.device(device)
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        return {lang: contexts.get_context_templates(model, tok, lang) for lang in languages}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--arm", choices=["slea", "en_key", "pl_key", *ARMS, "bmike_qp", "mean_protected"], default="slea")
    parser.add_argument("--n", type=int)
    parser.add_argument("--offset", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepared-run", type=Path)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--mom2-update-weight", type=float)
    parser.add_argument("--tau", type=float)
    parser.add_argument("--cap", type=int)
    parser.add_argument("--pins", type=int)
    parser.add_argument("--selector", choices=["s", "sdedup", "greedy"])
    parser.add_argument("--tau-weak", type=float)
    parser.add_argument("--protection-split", choices=["all", "half"])
    parser.add_argument("--source-language", choices=["en", "zh", "fr", "ja", "de"])
    parser.add_argument("--value-mode", choices=["uniform", "qp_nllkl", "qpcomb"])
    parser.add_argument("--evaluation-neighborhood", choices=["original", "fresh"])
    parser.add_argument("--neighbor-seed", type=int)
    parser.add_argument("--context-seed", type=int)
    parser.add_argument("--sae-residual-checkpoint", type=Path)
    args = parser.parse_args()
    config = resolve_config(yaml.safe_load(args.config.read_text()), args)
    if args.sae_residual_checkpoint:
        from .sae_capture import validate_residual_profile
        validate_residual_profile(config, args.arm)
        if args.prepare_only:
            parser.error("SAE residual capture requires an edited model, not prepare-only mode")
    dataset_format = config.get("dataset_format", "multi_counterfact")
    if dataset_format not in {"multi_counterfact", "mlake", "bmike15"}:
        parser.error("Unsupported dataset format")
    if config["value_mode"] not in {"uniform", "qp_nllkl", "qpcomb"}:
        parser.error("Unknown value objective")
    if config["evaluation_neighborhood"] not in {"original", "fresh"} or not isinstance(config["neighbor_seed"], int) or config["neighbor_seed"] < 0:
        parser.error("Invalid evaluation-neighborhood protocol or seed")
    if config["evaluation_neighborhood"] == "fresh" and (
            dataset_format != "multi_counterfact" or config["model_id"] != "Qwen/Qwen3-8B-Base"
            or args.arm not in {"slea", "en_key", "pl_key", "en_protected", "pl_protected"}
            or config["protection_split"] != "all" or config["value_mode"] != "uniform"):
        parser.error("Fresh-neighborhood evaluation requires a full-protection, uniform-value Qwen3-8B paper arm")
    if config["value_mode"] != "uniform" and (args.arm != "slea" or dataset_format != "multi_counterfact"
            or config["model_id"] != "Qwen/Qwen3-8B-Base" or config.get("delta_init_std", 0) != 0):
        parser.error("Weighted-value controls require five-language Qwen3-8B SLEA and zero initialization")
    if config["context_seed"] is not None and (
            not isinstance(config["context_seed"], int) or config["context_seed"] < 0 or not args.prepared_run
            or args.arm != "slea" or dataset_format != "multi_counterfact" or config["model_id"] != "Qwen/Qwen3-8B-Base"
            or config["value_mode"] != "uniform" or config["evaluation_neighborhood"] != "original"
            or config["protection_split"] != "all" or config.get("delta_init_std", 0) != 0 or args.sae_residual_checkpoint):
        parser.error("Context resampling requires a nonnegative seed, compatible prepared inputs and ordinary uniform-value Qwen3-8B SLEA")
    languages = BMIKE_LANGUAGES if dataset_format == "bmike15" else LANGUAGES
    config.setdefault("languages", list(languages))
    config.setdefault("value_languages", list(languages))
    if config["languages"] != languages or config["value_languages"] not in (languages, LANGUAGES):
        parser.error("Language order must match the selected benchmark protocol")
    if dataset_format == "bmike15":
        if args.arm not in BMIKE_ARMS:
            parser.error("This arm is not part of the implemented BMIKE protocol")
        if config["value_languages"] != languages and args.arm not in {"bmike_qp", "mean_protected"}:
            parser.error("Five-language BMIKE values are restricted to the labeled historical QP/mean control")
        if args.arm == "fused" and config["pins"] < 1:
            parser.error("BMIKE fused protection requires a positive explicit --pins budget per slot")
    elif args.arm in {"bmike_qp", "mean_protected"}:
        parser.error("BMIKE QP/mean comparison arms require the bmike15 dataset profile")
    if dataset_format != "multi_counterfact" and config["protection_split"] != "all":
        parser.error("Positional first/last-five protection applies only to Multi-CounterFact")
    if args.arm in {"cluster2", "mean_raw", "maxmin_natural_norm"} and (
            dataset_format != "multi_counterfact" or config["model_id"] != "Qwen/Qwen3-8B-Base"):
        parser.error("These supplementary key controls require the five-language Qwen3-8B paper profile")
    if config["source_language"] not in {"en", "zh", "fr", "ja", "de"}:
        parser.error("Unknown single-source key language")
    if config["selector"] not in {"s", "sdedup", "greedy"}:
        parser.error("Unknown preservation selector")
    if config["protection_split"] not in {"all", "half"} or config["projection_mode"] != "nullspace":
        parser.error("Unknown protection split or projection mode")
    if (not all(np.isfinite(config[name]) for name in ("alpha", "mom2_update_weight", "tau", "tau_weak"))
            or config["alpha"] < 0 or config["mom2_update_weight"] <= 0 or config["cap"] < 1
            or config["pins"] < 0 or (args.arm == "slim" and config["pins"] == 0)):
        parser.error("Invalid protection budget, strength, or covariance weight")
    if config["protection_split"] == "half" and args.arm not in {"slea", "en_protected", "pl_protected", "fallback"}:
        parser.error("Positional half protection is supported only by the firing-based protection arms")
    profiles = {
        "Qwen/Qwen3-8B-Base": ([7, 8, 9, 10, 11], 35),
        "Qwen/Qwen2.5-7B": ([4, 5, 6, 7, 8], 27),
        "mistralai/Mistral-7B-v0.3": ([4, 5, 6, 7, 8], 31),
        "Qwen/Qwen3-14B-Base": ([9, 10, 11, 12, 13], 39),
    }
    if config["model_id"] not in profiles or config["fact_token"] != "subject_last":
        raise ValueError("Unsupported model or fact-token profile")
    expected_layers, expected_loss_layer = profiles[config["model_id"]]
    if config["layers"] != expected_layers or config["v_loss_layer"] != expected_loss_layer:
        raise ValueError("Edit layers and loss layer must match the selected paper model profile")
    paths = load_paths(args.paths)
    for key in ("cache_root", "output_root"):
        guard_write_path(paths[key]).mkdir(parents=True, exist_ok=True)
    for variable, child in {"HF_HOME": "huggingface", "TORCH_HOME": "torch", "TRITON_CACHE_DIR": "triton",
                            "XDG_CACHE_HOME": "xdg", "CUDA_CACHE_PATH": "cuda"}.items():
        os.environ[variable] = str(guard_write_path(paths["cache_root"] / child))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from . import pipeline

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    if Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run-id must be one directory name")
    output = guard_write_path(paths["output_root"] / run_id)
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    manifest = {"schema_version": 1, "run_id": run_id, "status": "running", "result_origin": "new_execution",
                "mode": "prepare" if args.prepare_only else "edit_and_evaluate", "arm": args.arm,
                "config": config, "device": args.device, "started_utc": datetime.now(timezone.utc).isoformat(),
                "code_sha256": code_identity(), "covariance_origin": "external_precomputed_second_moments",
                "environment": {name: importlib.metadata.version(name) for name in
                                ("torch", "transformers", "numpy", "pyarrow", "accelerate", "safetensors", "PyYAML",
                                 "sentencepiece", "protobuf")},
                "torch_cuda": torch.version.cuda}
    write_json(output / "manifest.json", manifest)
    clean = model = cache = prepared = eval_cache = None
    try:
        if dataset_format == "mlake":
            from .benchmarks import load_mlake_entries
            entries, adaptation = load_mlake_entries(paths["dataset"], config["n"], config["offset"])
            write_json(output / "data_adaptation.json", adaptation)
            manifest["neighborhood_protocol"] = "same_relation_non_edit_set_shared_protection_and_evaluation"
        elif dataset_format == "bmike15":
            entries = load_bmike_entries(paths["dataset"] / "CounterFact_test_parallel.jsonl", config["n"], config["offset"], languages)
            manifest["neighborhood_protocol"] = "one_neighbor_per_language_shared_protection_and_evaluation"
        else:
            entries = load_entries(paths["dataset"], config["n"], config["offset"])
            manifest["neighborhood_audit"] = neighborhood_audit(entries)
        manifest["case_ids"] = [e["case_id"] for e in entries]
        print("[identity] hashing model, dataset, and covariance inputs", flush=True)
        asset_hashes = identify_assets(paths, config)
        manifest["assets"] = asset_hashes
        if args.sae_residual_checkpoint:
            manifest["sae_checkpoint"] = {
                "path": str(args.sae_residual_checkpoint.resolve()),
                "sha256": file_identity(args.sae_residual_checkpoint, paths["cache_root"] / "file_identities")}
        identity = {"schema_version": 1, "config": config, "assets": asset_hashes,
                    "case_ids": manifest["case_ids"], "entries_sha256": digest_json(entries),
                    "code_sha256": manifest["code_sha256"], "environment": manifest["environment"]}
        cache = Cache(paths["cache_root"] / "artifacts", identity)
        if args.prepared_run:
            prepared = PreparedInputs(args.prepared_run, config, entries, asset_hashes,
                                      paths["cache_root"] / "file_identities", resample_contexts=config["context_seed"] is not None)
            manifest["prepared_input_run"] = prepared.manifest["run_id"]
            manifest["prepared_input_code_sha256"] = prepared.manifest["code_sha256"]

        def load_input(kind, builder):
            if prepared is not None and not (prepared.resample_contexts and kind in {"contexts", "keys"}):
                return prepared.get(kind)
            return cache.get(kind, builder)

        eval_entries, fresh_record = entries, None
        if config["evaluation_neighborhood"] == "fresh":
            from .neighborhoods import build_n_eval, evaluation_entries
            all_entries = load_entries(paths["dataset"], None)
            if all_entries[config["offset"]:config["offset"] + config["n"]] != entries:
                raise ValueError("Fresh-neighborhood source ordering differs from the edited facts")
            neighbor_identity = {"schema_version": 1, "source_entries_sha256": digest_json(all_entries),
                                 "source_fact_count": len(all_entries),
                                 "dataset_assets": {key: value for key, value in asset_hashes.items() if key.startswith("dataset/")},
                                 "code_sha256": manifest["code_sha256"], "seed": config["neighbor_seed"], "n_per_lang": 10}
            eval_cache = Cache(paths["cache_root"] / "evaluation_neighbors", neighbor_identity)
            n_eval, generator_stats = eval_cache.get("fresh_neighbors", lambda: build_n_eval(all_entries, seed=config["neighbor_seed"]))
            eval_entries, fresh_record = evaluation_entries(all_entries, n_eval, config["n"], config["offset"])
            fresh_record.update({"protocol": "local_string_disjoint_original_protection", "seed": config["neighbor_seed"],
                                 "requested_per_language": 10, "empty_locality": 1.0,
                                 "source_full_entries_sha256": neighbor_identity["source_entries_sha256"],
                                 "source_fact_count": len(all_entries), "selection_offset": config["offset"],
                                 "generator_identity": neighbor_identity, "generator_stats": generator_stats})
            manifest["neighborhood_protocol"] = fresh_record["protocol"]
            manifest["evaluation_prompt_sha256"] = fresh_record["selected_prompt_sha256"]
            write_json(output / "evaluation_neighbors.json", fresh_record)
            del all_entries, n_eval

        write_json(output / "manifest.json", manifest)
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        model, tok = pipeline.load_model(paths["model"], args.device)
        manifest["gpu"] = torch.cuda.get_device_name(torch.device(args.device))
        manifest["attention_implementation"] = model.config._attn_implementation
        hparams = SimpleNamespace(**config, device=args.device)
        hparams.covariances = pipeline.load_covariances(paths["covariance_dir"], hparams)
        contexts.CONTEXT_TEMPLATES_CACHE.clear()
        templates = load_input("contexts", lambda: sample_contexts(model, tok, languages, config["context_seed"], args.device))
        if config["context_seed"] is not None:
            manifest["context_resampling"] = {"seed": config["context_seed"], "rebuilt": ["contexts", "keys"],
                                              "reused": ["phase_a", "neighbors", "pre_predictions"]}
        contexts.CONTEXT_TEMPLATES_CACHE.update(templates)
        write_json(output / "contexts.json", templates)
        facts = load_input("phase_a", lambda: pipeline.fit_values(model, tok, entries, hparams, templates, args.device))
        if [f["case_id"] for f in facts] != manifest["case_ids"]:
            raise ValueError("Phase-A identity/order mismatch")
        if any(fact["Vw"].shape[0] != len(config["value_languages"]) for fact in facts):
            raise ValueError("Phase-A language coverage does not match the configured value objective")
        keys = load_input("keys", lambda: pipeline.capture_keys(model, tok, entries, hparams, templates))
        neighbors = load_input("neighbors", lambda: pipeline.capture_neighbors(model, tok, entries, hparams, args.device))
        pre = load_input("pre_predictions", lambda: pipeline.pre_predictions(model, tok, entries, args.device))
        if len(keys) != len(entries) or len(neighbors) != len(entries) or set(pre) != {str(e["case_id"]) for e in entries}:
            raise ValueError("Key/neighbor/prediction cache cardinality mismatch")
        if args.prepare_only:
            manifest["status"] = "prepared"
            return
        if fresh_record is not None:
            pre = cache.get("fresh_pre_predictions", lambda: pipeline.pre_predictions(model, tok, eval_entries, args.device))
            if set(pre) != {str(entry["case_id"]) for entry in eval_entries} or any(
                    set(pre[str(entry["case_id"])]) != set(languages) or any(
                        len(pre[str(entry["case_id"])][lang]) != len(entry["eval"][lang]["locality_prompts"])
                        for lang in languages) for entry in eval_entries):
                raise ValueError("Fresh pre-edit predictions do not cover the evaluation prompts")
        clean = memit_write.snapshot_weights(model, hparams)
        if args.arm in {"en_key", "pl_key"}:
            requests, targets, request_templates = pipeline.baseline_targets(entries, facts, templates, args.arm, args.device)
            memit_write.apply_zs_write(model, tok, requests, targets, request_templates, hparams)
        else:
            def build_metrics():
                return {layer: torch.linalg.inv(config["mom2_update_weight"] * hparams.covariances[
                    config["rewrite_module_tmp"].format(layer)].to(args.device).double()).cpu()
                        for layer in config["layers"]}
            matrices = {layer: matrix.to(args.device) for layer, matrix in cache.get("inverse_metrics", build_metrics).items()}
            if dataset_format == "bmike15":
                diagnostic = apply_bmike(model, tok, entries, facts, keys, neighbors, matrices, hparams, args.arm, args.device)
                write_json(output / "diagnostics.json", {"case_ids": manifest["case_ids"], **diagnostic})
                manifest["pins_per_fact"] = diagnostic["pins_per_fact"]
            elif args.arm == "slea":
                stars = [{layer: opt_key_of(fact[layer].to(args.device).double(), matrices[layer]).cpu()
                          for layer in config["layers"]} for fact in keys]
                positions = [select_fire_positions(nb, star, matrices, config["layers"], args.device,
                                                   tau=config["tau"], cap=config["cap"])
                             for nb, star in zip(neighbors, stars)]
                if config["protection_split"] == "half":
                    positions = [[(p, t) for p, t in pos if p % 10 < 5] for pos in positions]
                write_json(output / "protection.json", {"case_ids": manifest["case_ids"], "positions": positions})
                manifest["pins_per_fact"] = [len(p) for p in positions]
                edit_keys = {layer: torch.stack([star[layer] for star in stars], dim=1).float()
                             for layer in config["layers"]}
                protection = {}
                for layer in config["layers"]:
                    columns = []
                    for nb, pos in zip(neighbors, positions):
                        layer_keys = nb["keys"][layer].float()
                        columns.append(torch.stack([layer_keys[p, t] for p, t in pos]))
                    protection[layer] = torch.cat(columns).T * config["alpha"]
                if config["value_mode"] == "uniform":
                    targets = torch.stack([f["target_align"].to(args.device).float() for f in facts], dim=1)
                else:
                    from .weighted_value import fit_weighted_values, weighted_targets
                    value_data = cache.get("weighted_value_" + config["value_mode"], lambda: fit_weighted_values(
                        model, tok, entries, facts, keys, matrices, hparams, config["value_mode"]))
                    targets = weighted_targets(value_data, facts, args.device)
                requests = [make_easyedit_req("en", e["edit"]) for e in entries]
                current = memit_write.make_cur_zs_fn(model, tok, requests, hparams, config["layers"], args.device)
                deltas = memit_write.execute_pairs_solve(model, tok, hparams, edit_keys, targets,
                    {layer: matrix.to(args.device) for layer, matrix in protection.items()}, config["layers"], current)
                pipeline.apply_deltas(model, deltas, args.device)
                del deltas, protection
            else:
                diagnostic = apply_variant(model, tok, entries, facts, keys, neighbors, matrices,
                                           hparams, templates, cache, args.arm, args.device)
                write_json(output / "diagnostics.json", {"case_ids": manifest["case_ids"], **diagnostic})
                manifest["pins_per_fact"] = diagnostic["pins_per_fact"]
            del matrices
        result = pipeline.evaluate(model, tok, eval_entries, pre, args.device)
        condition = args.arm
        if fresh_record is not None:
            condition += "_fresh_neighbors"
            result["fresh_neighborhoods"] = fresh_record
            result["evaluation_neighborhood"] = "fresh"
        if config["value_mode"] != "uniform":
            condition += "_" + config["value_mode"]
        if dataset_format == "bmike15" and config["value_languages"] != languages:
            condition += "_value5"
        result.update({"schema_version": 1, "condition": condition, "n": len(entries), "n_edit": len(entries),
                       "n_eval": len(entries), "run_id": run_id, "result_origin": "new_execution", "benchmark": dataset_format,
                       "languages": list(languages), "value_languages": config["value_languages"]})
        if dataset_format == "mlake":
            from .qa import evaluate_qa
            result["qa"] = evaluate_qa(model, tok, entries, args.device)
        if config["protection_split"] == "half":
            result["heldout_locality"] = pipeline.heldout_locality(result["per_entry"])
            result["heldout_protocol"] = "positional_last_five_per_language_without_text_deduplication"
        if args.sae_residual_checkpoint:
            from .sae_capture import capture_residual_analysis
            manifest["sae_residuals"] = capture_residual_analysis(
                model, tok, entries, keys, stars, args.sae_residual_checkpoint, output, args.device)
        write_json(output / "result.json", result)
        print(json.dumps(result["aggregate"]["mean"], sort_keys=True), flush=True)
        manifest["status"] = "completed"
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        restore_error = None
        if clean is not None and model is not None:
            try:
                pipeline.restore_and_verify(model, clean)
                manifest["weights_restored"] = True
            except Exception as error:
                restore_error = error
                manifest["weights_restored"] = False
                manifest["status"] = "failed"
                manifest["restore_error"] = str(error)
        manifest["seconds"] = time.monotonic() - started
        manifest["cache_events"] = (([] if cache is None else cache.events) + ([] if prepared is None else prepared.events)
                                    + ([] if eval_cache is None else eval_cache.events))
        write_json(output / "manifest.json", manifest)
        print(f"[run] {manifest['status']} {output} seconds={manifest['seconds']:.1f}", flush=True)
        if restore_error is not None:
            raise RuntimeError("Weight restoration verification failed") from restore_error


if __name__ == "__main__":
    main()
