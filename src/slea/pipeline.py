import contextlib
import io
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import memit_write
from .metrics import capture_greedy_predictions, compute_efficacy, compute_generality, compute_locality
from .prompts import LANGUAGES
from .requests import build_align_rows, make_easyedit_req, probe_hidden
from .value_opt import compute_z_multilingual
from .vendor import nethook
from .vendor.compute_ks import compute_ks


def load_model(path, device):
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False,
                                             padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.padding_side != "right":
        raise ValueError("The historical editing protocol requires right padding")
    model = AutoModelForCausalLM.from_pretrained(
        str(path), torch_dtype=torch.bfloat16, device_map=device,
        local_files_only=True, trust_remote_code=False,
    )
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer


def load_covariances(directory, config):
    result = {}
    for layer in config.layers:
        module = config.rewrite_module_tmp.format(layer)
        path = directory / f"{module}_float32_mom2_{config.mom2_n_samples}.npz"
        with np.load(path, allow_pickle=False) as data:
            if int(data["sample_size"]) != config.mom2_n_samples:
                raise ValueError("Covariance sample count does not match the configuration")
            result[module] = (torch.from_numpy(data["mom2.mom2"]) / int(data["mom2.count"])).float()
    return result


def fit_values(model, tok, entries, hparams, templates, device):
    facts = []
    start = time.monotonic()
    languages = getattr(hparams, "value_languages", list(entries[0]["eval"]))
    for fi, entry in enumerate(entries):
        requests = {lang: {key: entry["eval"][lang][key] for key in ("prompt", "subject", "target_new")}
                    for lang in languages}
        suppress = contextlib.nullcontext() if fi == 0 else contextlib.redirect_stdout(io.StringIO())
        with suppress:
            target = compute_z_multilingual(model, tok, requests, hparams, hparams.layers[-1], templates["en"]).detach()
        rows = build_align_rows(tok, requests, hparams)
        hidden = probe_hidden(model, tok, rows, hparams.layer_module_tmp.format(hparams.layers[-1]), device)
        facts.append({"case_id": entry["case_id"], "target_align": target.cpu(),
                      "delta": (target.float() - hidden[0]).detach().cpu(), "Vw": hidden.cpu()})
        print(f"[values] {fi + 1}/{len(entries)} elapsed={time.monotonic() - start:.1f}s", flush=True)
    return facts


@torch.no_grad()
def capture_keys(model, tok, entries, hparams, templates):
    result = []
    languages = list(entries[0]["eval"])
    contexts = [templates[lang] for lang in languages]
    for fi, entry in enumerate(entries):
        requests = [make_easyedit_req(lang, entry["eval"][lang]) for lang in languages]
        result.append({layer: compute_ks(model, tok, requests, hparams, layer, contexts).float().cpu()
                       for layer in hparams.layers})
        print(f"[keys] {fi + 1}/{len(entries)}", flush=True)
    return result


@torch.no_grad()
def capture_neighbors(model, tok, entries, hparams, device):
    result = []
    for fi, entry in enumerate(entries):
        prompts = [prompt for lang in entry["eval"] for prompt in entry["eval"][lang]["locality_prompts"]]
        encoded = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=True).to(device)
        lens = encoded["attention_mask"].sum(1).cpu()
        with nethook.TraceDict(model, layers=[hparams.rewrite_module_tmp.format(layer) for layer in hparams.layers],
                               retain_input=True, retain_output=False) as trace:
            model(**encoded)
            keys = {layer: trace[hparams.rewrite_module_tmp.format(layer)].input.detach().half().cpu()
                    for layer in hparams.layers}
        result.append({"keys": keys, "lens": lens})
        print(f"[neighbors] {fi + 1}/{len(entries)}", flush=True)
    return result


@torch.no_grad()
def pre_predictions(model, tok, entries, device):
    return {str(entry["case_id"]): {
        lang: capture_greedy_predictions(model, tok, entry["eval"][lang]["locality_prompts"], device, lang=lang)
        for lang in entry["eval"]} for entry in entries}


def baseline_targets(entries, facts, templates, arm, device):
    requests, columns = [], []
    for entry, fact in zip(entries, facts):
        if entry["case_id"] != fact["case_id"]:
            raise ValueError("Phase-A case IDs do not match the selected entries")
        if arm == "en_key":
            requests.append(make_easyedit_req("en", entry["edit"]))
            columns.append(fact["target_align"].to(device).float())
        else:
            delta = fact["delta"].to(device)
            hidden = fact["Vw"].to(device)
            for index, lang in enumerate(entry["eval"]):
                requests.append(make_easyedit_req(lang, entry["eval"][lang]))
                columns.append((hidden[index] + delta).float())
    return requests, torch.stack(columns, dim=1), [templates[r["lang"]] for r in requests]


def aggregate(per_entry):
    languages = list(per_entry[0]["lang_results"])
    result = {lang: {} for lang in languages}
    for lang in languages:
        for metric in ("efficacy", "generality", "locality"):
            values = [entry["lang_results"][lang][metric] for entry in per_entry]
            result[lang][metric] = None if all(value is None for value in values) else float(np.mean(values))
    result["mean"] = {}
    for metric in ("efficacy", "generality", "locality"):
        values = [result[lang][metric] for lang in languages]
        result["mean"][metric] = None if all(value is None for value in values) else float(np.mean(values))
    return result


@torch.no_grad()
def evaluate(model, tok, entries, pre, device):
    per_entry = []
    for index, entry in enumerate(entries):
        row = {"case_id": entry["case_id"], "lang_results": {}, "prompt_details": {}}
        for lang in entry["eval"]:
            data = entry["eval"][lang]
            efficacy = compute_efficacy(model, tok, data["prompt"], data["target_new"], data["target_true"], device, lang=lang)
            generality = compute_generality(model, tok, data["rephrase_prompts"], data["target_new"], data["target_true"], device, lang=lang)
            if "mlake" in entry:
                generality["generality"] = None
            locality = compute_locality(model, tok, data["locality_prompts"], pre[str(entry["case_id"])][lang], device, lang=lang)
            row["lang_results"][lang] = {"efficacy": efficacy["efficacy"], "generality": generality["generality"], "locality": locality["locality"]}
            row["prompt_details"][lang] = {"edit": efficacy, "paraphrases": generality["per_prompt"], "neighbors": locality["per_prompt"]}
        per_entry.append(row)
        print(f"[evaluate] {index + 1}/{len(entries)}", flush=True)
    return {"aggregate": aggregate(per_entry), "per_entry": per_entry}


def apply_deltas(model, deltas, device):
    with torch.no_grad():
        for name, (keys, residuals) in deltas.items():
            update = keys.to(device) @ residuals.to(device).T
            weight = nethook.get_parameter(model, name)
            update = memit_write.upd_matrix_match_shape(update, weight.shape)
            weight[...] += update.to(device=weight.device, dtype=weight.dtype)


def restore_and_verify(model, original):
    memit_write.restore_weights(model, original)
    if not all(torch.equal(nethook.get_parameter(model, name), value) for name, value in original.items()):
        raise RuntimeError("Original in-memory weights were not restored exactly")


def heldout_locality(per_entry):
    return {lang: float(np.mean([int(prompt["pre_prediction"] == prompt["post_prediction"])
                                for row in per_entry for prompt in row["prompt_details"][lang]["neighbors"][5:]]))
            for lang in LANGUAGES}
