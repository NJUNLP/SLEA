import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
import yaml

from .artifacts import code_identity, digest_json, file_identity, guard_write_path, identify_assets, load_paths, sha256_file, write_json
from .prompts import LANGUAGES
from .requests import make_easyedit_req
from .vendor import nethook, repr_tools


LAYER = 11
TOPK_STORE = 300


class TopKSAE:
    def __init__(self, ckpt_path, device, dtype=torch.float32, top_k=100):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        self.W_enc = ckpt["W_enc"].to(dtype)
        self.W_dec = ckpt["W_dec"].to(dtype)
        self.b_enc = ckpt["b_enc"].to(dtype)
        self.b_dec = ckpt["b_dec"].to(dtype)
        self.top_k = top_k
        self.d_sae = self.W_enc.shape[0]

    def codes(self, x):
        z = F.relu(x @ self.W_enc.T + self.b_enc)
        if self.top_k is None or self.top_k >= self.d_sae:
            return z, z.clone()
        vals, idx = torch.topk(z, self.top_k, dim=-1)
        mask = torch.zeros_like(z).scatter_(-1, idx, 1.0)
        return z, z * mask


def load_sae(checkpoint, device):
    sae = TopKSAE(checkpoint, device)
    shapes = {"W_enc": (65536, 4096), "W_dec": (4096, 65536),
              "b_enc": (65536,), "b_dec": (4096,)}
    for name, shape in shapes.items():
        tensor = getattr(sae, name)
        if tensor.shape != shape or not torch.isfinite(tensor).all():
            raise ValueError("Expected the finite layer-11, 65536-feature Qwen3-8B SAE checkpoint")
    return sae


def validate_residual_profile(config, arm):
    expected = {"model_id": "Qwen/Qwen3-8B-Base", "layers": [7, 8, 9, 10, 11],
                "v_loss_layer": 35, "fact_token": "subject_last", "alpha": 1,
                "mom2_update_weight": 15000, "tau": 0.05, "cap": 8}
    defaults = {"dataset_format": "multi_counterfact", "value_mode": "uniform",
                "evaluation_neighborhood": "original", "protection_split": "all",
                "languages": LANGUAGES, "value_languages": LANGUAGES, "delta_init_std": 0}
    if arm != "slea" or any(config.get(k) != v for k, v in expected.items()) or any(
            config.get(k, v) != v for k, v in defaults.items()):
        raise ValueError("SAE residual capture requires the uniform, full-protection main-model SLEA protocol")


@torch.no_grad()
def capture_resid_and_key(model, tok, texts, idxs, device, batch_size=25):
    resids, kbares = [], []
    for b0 in range(0, len(texts), batch_size):
        bt = texts[b0:b0 + batch_size]
        bi = idxs[b0:b0 + batch_size]
        enc = tok(bt, padding=True, return_tensors="pt").to(device)
        with nethook.TraceDict(
                module=model,
                layers=[f"model.layers.{LAYER}", f"model.layers.{LAYER}.mlp.down_proj"],
                retain_input=True, retain_output=True) as tr:
            model(**enc)
            out = nethook.get_hidden_state(tr[f"model.layers.{LAYER}"].output)
            inp = tr[f"model.layers.{LAYER}.mlp.down_proj"].input
        ar = torch.arange(len(bt), device=device)
        ii = torch.tensor(bi, device=device)
        resids.append(out[ar, ii].float().cpu())
        kbares.append(inp[ar, ii].float().cpu())
    return torch.cat(resids), torch.cat(kbares)


@torch.no_grad()
def residual_differences(resids, kbares, ks_cache, k_stars, meta, W11, sae, device):
    d_sae = sae.d_sae
    per_fact, diag_rows = [], []
    sum_diff = {l: torch.zeros(d_sae) for l in LANGUAGES}
    sum_absdiff = {l: torch.zeros(d_sae) for l in LANGUAGES}
    topfreq = {l: torch.zeros(d_sae) for l in LANGUAGES}
    B = 512
    for b0 in range(0, len(meta), B):
        rl = resids[b0:b0 + B].to(device)
        bs = rl.shape[0]
        base = torch.empty_like(rl)
        r_cached = torch.empty_like(rl)
        r_star = torch.empty_like(rl)
        dv_norms, eps_norms, cos_bc = [], [], []
        for j in range(bs):
            fi, li, lang = meta[b0 + j]
            k_star = k_stars[fi].to(device)
            k_cached = ks_cache[fi][LAYER][li].to(device)
            k_bare = kbares[b0 + j].to(device)
            v_bare = W11 @ k_bare
            base[j] = rl[j] - v_bare
            r_cached[j] = base[j] + W11 @ k_cached
            r_star[j] = base[j] + W11 @ k_star
            dv_norms.append(float((W11 @ k_star - W11 @ k_cached).norm().item()))
            eps_norms.append(float((k_cached - k_star).norm().item()))
            cos_bc.append(float(torch.nn.functional.cosine_similarity(
                k_bare.unsqueeze(0), k_cached.unsqueeze(0)).item()))
        z_cached = sae.codes(r_cached)[1].cpu()
        z_star = sae.codes(r_star)[1].cpu()
        z_l = sae.codes(rl)[1].cpu()
        for j in range(bs):
            fi, li, lang = meta[b0 + j]
            diff = z_star[j] - z_cached[j]
            diff_r = z_star[j] - z_l[j]
            top = torch.topk(diff.abs(), TOPK_STORE)
            per_fact.append({
                "fi": fi, "lang": lang,
                "top_idx": top.indices.tolist(), "top_diff": top.values.mul(
                    torch.sign(diff[top.indices])).tolist(),
                "z_cached_idx": z_cached[j].nonzero().squeeze(-1).tolist(),
                "z_star_idx": z_star[j].nonzero().squeeze(-1).tolist(),
            })
            sum_diff[lang] += diff
            sum_absdiff[lang] += diff.abs()
            topfreq[lang] += (diff.abs() >= torch.topk(diff.abs(), 100).values[-1]).float()
            if li == 0 or (fi % 50 == 0):
                diag_rows.append({
                    "fi": fi, "lang": lang,
                    "cos_bare_cached": cos_bc[j],
                    "eps_norm": eps_norms[j],
                    "dv_norm": dv_norms[j],
                    "resid_norm": float(rl[j].norm().item()),
                    "nz_cached": int((z_cached[j] != 0).sum()),
                    "nz_diff": int((diff != 0).sum()),
                    "nz_diff_r": int((diff_r != 0).sum()),
                })
        print(f"[sae-diff] {b0 + bs}/{len(meta)}", flush=True)
    counts = {l: sum(1 for m in meta if m[2] == l) for l in LANGUAGES}
    agg = {
        "mean_diff": {l: (sum_diff[l] / counts[l]) for l in LANGUAGES},
        "mean_absdiff": {l: (sum_absdiff[l] / counts[l]) for l in LANGUAGES},
        "top100_freq": {l: (topfreq[l] / counts[l]) for l in LANGUAGES},
        "n_per_lang": counts, "d_sae": d_sae, "layer": LAYER, "topk_sae": sae.top_k,
    }
    if any(not torch.isfinite(v).all() for field in ("mean_diff", "mean_absdiff", "top100_freq")
           for v in agg[field].values()):
        raise ValueError("Non-finite SAE residual aggregates")
    return agg, per_fact, diag_rows


def save_aggregate(path, value):
    path = guard_write_path(path)
    if path.exists():
        raise FileExistsError(path)
    temporary = guard_write_path(path.with_name(path.name + ".tmp"))
    torch.save(value, temporary)
    temporary.replace(path)
    return {"path": path.name, "sha256": sha256_file(path)}


@torch.no_grad()
def capture_residual_analysis(model, tok, entries, keys, stars, checkpoint, output, device):
    if tok.padding_side != "right":
        raise ValueError("SAE subject-token capture requires right padding")
    sae = load_sae(checkpoint, device)
    W11 = model.model.layers[LAYER].mlp.down_proj.weight.detach().float()
    k_stars = [star[LAYER].float().cpu() for star in stars]
    texts, idxs, meta, prompts = [], [], [], []
    for fi, entry in enumerate(entries):
        for li, lang in enumerate(LANGUAGES):
            req = make_easyedit_req(lang, entry["eval"][lang])
            text = req["prompt"].format(req["subject"])
            idx = repr_tools.get_words_idxs_in_templates(
                tok, [req["prompt"]], [req["subject"]], "last")[0][0]
            if not 0 <= idx < len(tok.encode(text)):
                raise ValueError("SAE subject position is outside the tokenized prompt")
            texts.append(text)
            idxs.append(idx)
            meta.append((fi, li, lang))
            prompts.append({"case_id": entry["case_id"], "fi": fi, "lang": lang,
                            "text": text, "subject_token_index": idx})
    resids, kbares = capture_resid_and_key(model, tok, texts, idxs, device)
    agg, per_fact, diagnostics = residual_differences(resids, kbares, keys, k_stars, meta, W11, sae, device)
    for row in [*per_fact, *diagnostics]:
        row["case_id"] = entries[row["fi"]]["case_id"]
    artifacts = {"aggregate": save_aggregate(output / "sae_residuals.pt", agg)}
    for name, value in {"sae_per_fact.json": per_fact, "sae_diagnostics.json": diagnostics,
                        "sae_prompts.json": prompts}.items():
        write_json(output / name, value)
        artifacts[name] = {"path": name, "sha256": sha256_file(output / name)}
    return {"result_origin": "new_execution", "artifacts": artifacts,
            "n_facts": len(entries), "n_prompts": len(texts), "layer": LAYER, "topk_sae": 100,
            "d_sae": sae.d_sae, "padding_side": tok.padding_side,
            "capture_batch_size": 25, "encoding_batch_size": 512,
            "primary_difference": "SAE(base + edited_W @ shared_key) - SAE(base + edited_W @ cached_language_key)",
            "base": "edited actual residual - float32(edited_W) @ edited bare key",
            "top100_frequency": "absolute difference >= 100th-largest value, including ties",
            "prompt_sha256": digest_json(prompts)}


def load_sentences(directory, n):
    if n < 1:
        raise ValueError("Sentence count must be positive")
    sentences, inputs = {}, {}
    for lang in LANGUAGES:
        path = directory / f"mono_{lang}.jsonl"
        with path.open() as stream:
            rows = [json.loads(line)["text"] for line in stream]
        if len(rows) < n or any(not isinstance(row, str) or not row for row in rows[:n]):
            raise ValueError(f"Insufficient or invalid local sentence cache for {lang}; no network fallback")
        sentences[lang] = rows[:n]
        inputs[lang] = {"path": str(path.resolve()), "sha256": sha256_file(path),
                        "selected_sha256": digest_json(rows[:n]), "selected_count": n,
                        "available_count": len(rows)}
    return sentences, inputs


@torch.no_grad()
def capture_monolingual_profiles(model, tok, sae, sentences, device, batch_size=64):
    if tok.padding_side != "right":
        raise ValueError("SAE last-token capture requires right padding")
    sum_act, freq, ns = {}, {}, {}
    for lang in LANGUAGES:
        sents = sentences[lang]
        sa = torch.zeros(sae.d_sae)
        fr = torch.zeros(sae.d_sae)
        for b0 in range(0, len(sents), batch_size):
            bt = sents[b0:b0 + batch_size]
            enc = tok(bt, padding=True, return_tensors="pt").to(device)
            last = enc["attention_mask"].sum(1) - 1
            with nethook.TraceDict(module=model, layers=[f"model.layers.{LAYER}"],
                                   retain_input=False, retain_output=True) as tr:
                model(**enc)
                out = nethook.get_hidden_state(tr[f"model.layers.{LAYER}"].output)
            rows = out[torch.arange(len(bt), device=device), last].float()
            z = sae.codes(rows)[1].cpu()
            sa += z.sum(0)
            fr += (z != 0).float().sum(0)
        sum_act[lang] = sa / len(sents)
        freq[lang] = fr / len(sents)
        ns[lang] = len(sents)
        print(f"[sae-monolingual] {lang} {len(sents)}", flush=True)
    if any(not torch.isfinite(value).all() for field in (sum_act, freq) for value in field.values()):
        raise ValueError("Non-finite SAE monolingual profiles")
    return {"mean_act": sum_act, "freq": freq, "n": ns}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--sae-checkpoint", type=Path, required=True)
    parser.add_argument("--sentences", type=Path, required=True)
    parser.add_argument("--n-sentences", type=int, default=3000)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if config["model_id"] != "Qwen/Qwen3-8B-Base" or config["layers"] != [7, 8, 9, 10, 11]:
        parser.error("SAE profiles require the Qwen3-8B layer-11 checkpoint")
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("run-id must be one directory name")
    paths = load_paths(args.paths)
    for variable, child in {"HF_HOME": "huggingface", "TORCH_HOME": "torch", "TRITON_CACHE_DIR": "triton",
                            "XDG_CACHE_HOME": "xdg", "CUDA_CACHE_PATH": "cuda"}.items():
        os.environ[variable] = str(guard_write_path(paths["cache_root"] / child))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from .pipeline import load_model

    output = guard_write_path(paths["output_root"] / args.run_id)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    manifest = {"schema_version": 1, "run_id": args.run_id, "status": "running", "result_origin": "new_execution",
                "mode": "unedited_monolingual_sae_profiles", "model_id": config["model_id"],
                "started_utc": datetime.now(timezone.utc).isoformat(), "code_sha256": code_identity(),
                "device": args.device, "layer": LAYER, "topk_sae": 100, "batch_size": 64,
                "n_sentences_per_language": args.n_sentences, "weights_modified": False,
                "sentence_selection": "first requested lines from existing local caches, without refiltering",
                "aggregation": "sentence-weighted CPU-float32 mean and nonzero-code frequency"}
    write_json(output / "manifest.json", manifest)
    try:
        sentences, manifest["sentence_inputs"] = load_sentences(args.sentences, args.n_sentences)
        manifest["assets"] = {key: value for key, value in identify_assets(paths, config).items() if key.startswith("model/")}
        manifest["sae_checkpoint"] = {"path": str(args.sae_checkpoint.resolve()),
                                      "sha256": file_identity(args.sae_checkpoint, paths["cache_root"] / "file_identities")}
        model, tok = load_model(paths["model"], args.device)
        sae = load_sae(args.sae_checkpoint, args.device)
        manifest["padding_side"] = tok.padding_side
        manifest["attention_implementation"] = model.config._attn_implementation
        import importlib.metadata
        manifest["environment"] = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "safetensors")}
        manifest["torch_cuda"] = torch.version.cuda
        manifest["gpu"] = torch.cuda.get_device_name(torch.device(args.device))
        write_json(output / "manifest.json", manifest)
        profiles = capture_monolingual_profiles(model, tok, sae, sentences, args.device)
        manifest["aggregate"] = save_aggregate(output / "sae_profiles.pt", profiles)
        manifest["status"] = "completed"
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        manifest["seconds"] = time.monotonic() - started
        write_json(output / "manifest.json", manifest)
        print(f"[sae-profiles] {manifest['status']} {output}", flush=True)


if __name__ == "__main__":
    main()
