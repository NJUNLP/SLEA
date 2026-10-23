"""Generate a frozen LU-LAFNs localization corpus; it is deliberately review-gated.

The original authors used Qwen2-72B-Instruct through an API.  This utility is
only a declared generator substitution and never reuses benchmark E/G prompts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from slea.lulafns_run import load_and_validate_paraphrases, load_subject_complete_entries
from slea.prompts import LANGUAGES


LANGUAGE_NAMES = {"en": "English", "zh": "Chinese", "fr": "French", "ja": "Japanese", "de": "German"}
SYSTEM_MESSAGE = (
    "You create multilingual linguistic evaluation data. Preserve the requested fact exactly, "
    "do not answer the question, and return only the requested question."
)


def instruction(language: str, question: str, subject: str, variation: int) -> str:
    return (
        f"Paraphrase this question in natural {LANGUAGE_NAMES[language]}. Preserve the exact subject string "
        f"`{subject}` and ask for exactly the same fact. Do not answer it. Output only one short question. "
        f"Use distinct wording and sentence structure; deterministic variation cue {variation}.\n"
        f"Question: {question}\nParaphrase:"
    )


def parse_one(text: str, subject: str) -> str | None:
    """Conservatively extract a single question from a base-model completion."""
    text = text.strip()
    if not text:
        return None
    for stop in ("?", "？"):
        if stop in text:
            text = text[:text.index(stop) + 1]
            break
    text = re.sub(r"^(?:[-*]|\d+[.)]|[\"'`\[\]{}])+\s*", "", text).strip().strip('"\'`')
    if subject not in text or len(text) < max(8, len(subject) + 4):
        return None
    return text


def use_chat_template(tokenizer, mode: str) -> bool:
    """Record whether generation was formatted as a chat rather than a base-LM prompt."""
    available = bool(getattr(tokenizer, "chat_template", None))
    if mode == "always" and not available:
        raise ValueError("--chat-template=always was requested but the tokenizer has no chat template")
    return mode == "always" or (mode == "auto" and available)


def format_generator_prompt(tokenizer, prompt: str, use_template: bool) -> str:
    if not use_template:
        return prompt
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--generator-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--candidates-per-attempt", type=int, default=48)
    parser.add_argument("--chat-template", choices=("auto", "always", "never"), default="auto")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.n < 1 or args.attempts < 1:
        parser.error("n and attempts must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    entries, selection_audit = load_subject_complete_entries(args.dataset, args.n, args.offset)
    tokenizer = AutoTokenizer.from_pretrained(args.generator_model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Batched generation for decoder-only models must left-pad.  This is local
    # to the generator; the editing runner deliberately retains right padding.
    tokenizer.padding_side = "left"
    template_enabled = use_chat_template(tokenizer, args.chat_template)
    model = AutoModelForCausalLM.from_pretrained(args.generator_model, torch_dtype=torch.bfloat16,
                                                 local_files_only=True, device_map=args.device)
    model.eval()
    cases = {}
    raw = {}
    for entry in entries:
        key = str(entry["case_id"])
        cases[key], raw[key] = {}, {}
        for language in LANGUAGES:
            data = entry["eval"][language]
            held_out = {data["prompt"], *data["rephrase_prompts"]}
            parsed = []
            samples = []
            for attempt in range(args.attempts):
                prompts = [format_generator_prompt(
                    tokenizer,
                    instruction(language, data["prompt"], data["subject"],
                                attempt * args.candidates_per_attempt + candidate),
                    template_enabled,
                ) for candidate in range(args.candidates_per_attempt)]
                encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(args.device)
                with torch.no_grad():
                    generated = model.generate(**encoded, do_sample=True, temperature=args.temperature,
                                               top_p=args.top_p, max_new_tokens=args.max_new_tokens,
                                               pad_token_id=tokenizer.pad_token_id)
                texts = [tokenizer.decode(row[encoded.input_ids.shape[1]:], skip_special_tokens=True) for row in generated]
                samples.extend(texts)
                for text in texts:
                    candidate = parse_one(text, data["subject"])
                    if candidate is not None and candidate not in held_out and candidate not in parsed:
                        parsed.append(candidate)
                if len(parsed) >= 30:
                    parsed = parsed[:30]
                    break
            if len(parsed) != 30:
                raise RuntimeError(f"Generator produced only {len(parsed)}/30 unique subject-preserving candidates for case={key} lang={language}")
            cases[key][language] = parsed
            raw[key][language] = samples
            print(f"[pgs] case={key} lang={language} accepted from {len(samples)} candidates", flush=True)
    document = {
        "schema": "lulafns-paraphrases-v1",
        "generator": {"model": str(args.generator_model), "seed": args.seed, "temperature": args.temperature,
                      "top_p": args.top_p, "max_new_tokens": args.max_new_tokens, "attempts": args.attempts,
                      "chat_template": "enabled" if template_enabled else "disabled",
                      "substitution_for": "authors' Qwen2-72B-Instruct API"},
        "review_status": "needs_manual_semantic_review",
        "selection_audit": selection_audit,
        "cases": cases,
        "raw_generations": raw,
    }
    # This invokes the same structural/no-EG-overlap validation as the runner.
    temporary = args.output.with_name(args.output.name + ".validation.tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False))
    try:
        load_and_validate_paraphrases(temporary, entries, 30, require_approval=False)
    finally:
        temporary.unlink(missing_ok=True)
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    print(f"[pgs] wrote review-gated artifact: {args.output}", flush=True)


if __name__ == "__main__":
    main()
