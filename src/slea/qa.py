import numpy as np
import torch

from .metrics import wrap_qa_prompt
from .prompts import LANGUAGES


def normalize_answer(text):
    return "".join(text.lower().split())


def alias_scores(continuation, target_new, target_true, new_aliases, old_aliases):
    continuation = normalize_answer(continuation)
    new = [normalize_answer(target_new)] + [normalize_answer(alias) for alias in new_aliases if alias.strip()]
    old = [normalize_answer(target_true)] + [normalize_answer(alias) for alias in old_aliases if alias.strip()]
    return {"qa_e": float(any(candidate and candidate in continuation for candidate in new)),
            "qa_o": float(any(candidate and candidate in continuation for candidate in old))}


def aggregate_qa(rows):
    result = {lang: {metric: float(np.mean([row["lang_results"][lang][metric] for row in rows]))
                     for metric in ("qa_e", "qa_o")} for lang in LANGUAGES}
    result["mean"] = {metric: float(np.mean([result[lang][metric] for lang in LANGUAGES])) for metric in ("qa_e", "qa_o")}
    return result


@torch.no_grad()
def evaluate_qa(model, tok, entries, device):
    rows = []
    for index, entry in enumerate(entries):
        row = {"case_id": entry["case_id"], "lang_results": {}, "prompt_details": {}}
        for lang in LANGUAGES:
            data, aliases = entry["eval"][lang], entry["mlake"][lang]
            wrapped = wrap_qa_prompt(data["prompt"], lang=lang)
            encoded = tok([wrapped], return_tensors="pt", add_special_tokens=False).to(device)
            generated = model.generate(**encoded, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)
            continuation = tok.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
            detail = {"continuation": continuation, "target_new": data["target_new"], "target_true": data["target_true"],
                      "new_aliases": aliases["e_aliases"], "old_aliases": aliases["o_aliases"]}
            row["lang_results"][lang] = alias_scores(**detail)
            row["prompt_details"][lang] = detail
        rows.append(row)
        print(f"[qa] {index + 1}/{len(entries)}", flush=True)
    return {"aggregate": aggregate_qa(rows), "per_entry": rows,
            "definition": "greedy_20_token_continuation_lowercase_whitespace_removed_alias_contains"}


def verify_qa(result, case_ids):
    rows = result["per_entry"]
    if [row["case_id"] for row in rows] != case_ids:
        raise ValueError("QA case IDs do not match editing/evaluation IDs")
    for row in rows:
        for lang in LANGUAGES:
            if alias_scores(**row["prompt_details"][lang]) != row["lang_results"][lang]:
                raise ValueError("QA scores do not match recorded continuations and answers")
    aggregate = aggregate_qa(rows)
    for lang in [*LANGUAGES, "mean"]:
        for metric, value in aggregate[lang].items():
            if not np.isclose(value, result["aggregate"][lang][metric], atol=1e-12, rtol=0):
                raise ValueError("QA aggregate does not match per-entry scores")
    return aggregate
