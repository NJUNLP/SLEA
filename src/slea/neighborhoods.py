from collections import defaultdict
import re

import numpy as np

from .artifacts import digest_json
from .prompts import LANGUAGES


CAP_RE = re.compile(r"[A-ZÀ-ÖØ-Þ][\w'’.\-]*(?:\s+[A-ZÀ-ÖØ-Þ][\w'’.\-]*)*")
ZH_PARTICLES = "的是在使说讲用哪谁什有官各众人"
JA_PARTICLES = ["の", "は", "が", "に", "で", "を", "って"]
DE_STOPWORDS = {"Sprache", "Amtssprache", "Gesetz", "Leute", "Menschen", "Einwohner",
                "Hauptstadt", "Land", "Stadt", "Religion", "Was", "Welche", "Welcher",
                "Wie", "Wo", "Wer", "Man", "Die", "Der", "Das", "Den"}


def extract_span(prompt: str, lang: str):
    if lang in ("en", "fr", "de"):
        cands = [m for m in CAP_RE.finditer(prompt)
                 if m.start() > 0 and len(m.group()) > 1]
        if lang == "de":
            cands = [m for m in cands if m.group() not in DE_STOPWORDS]
        if not cands:
            return None
        m = cands[-1]
        return (m.start(), m.end())
    if lang == "zh":
        idx = min([prompt.find(c) for c in ZH_PARTICLES if prompt.find(c) > 0] or [-1])
        return (0, idx) if idx >= 1 else None
    if lang == "ja":
        idx = min([prompt.find(p) for p in JA_PARTICLES if prompt.find(p) > 0] or [-1])
        return (0, idx) if idx >= 1 else None
    return None


def rel_signature(prompt: str, subject: str) -> str:
    sig = prompt.lower().replace(subject.lower(), "{}")
    return re.sub(r"\s+", " ", sig).strip()


def build_n_eval(all_entries, n_per_lang=10, seed=20260721):
    rng = np.random.default_rng(seed)
    clusters = defaultdict(list)
    for fi, e in enumerate(all_entries):
        clusters[rel_signature(e["edit"]["prompt"], e["edit"]["subject"])].append(fi)
    tmpl = defaultdict(lambda: defaultdict(set))
    prot_str = {}
    prot_ent = defaultdict(lambda: defaultdict(set))
    for ci, fis in clusters.items():
        for fi in fis:
            e = all_entries[fi]
            prot_str.setdefault(fi, {})
            for lang in LANGUAGES:
                prompts = e["eval"][lang]["locality_prompts"]
                prot_str[fi][lang] = set(prompts)
                for p in prompts:
                    sp = extract_span(p, lang)
                    if sp is None:
                        continue
                    ent = p[sp[0]:sp[1]]
                    tmpl[ci][lang].add(p[:sp[0]] + "{}" + p[sp[1]:])
                    prot_ent[fi][lang].add(ent)
    ent_pool = defaultdict(lambda: defaultdict(list))
    for ci, fis in clusters.items():
        for lang in LANGUAGES:
            subs = []
            for fi in fis:
                s = all_entries[fi]["eval"][lang]["subject"]
                if s not in subs:
                    subs.append(s)
            ent_pool[ci][lang] = subs
    n_eval, stats = {}, {"overlap": 0, "total": 0, "topped_up": 0, "short": 0}
    for fi, e in enumerate(all_entries):
        ci = rel_signature(e["edit"]["prompt"], e["edit"]["subject"])
        n_eval[fi] = {}
        for lang in LANGUAGES:
            own_subj = e["eval"][lang]["subject"]
            templates = sorted(tmpl[ci][lang])
            new_ents = [s for s in ent_pool[ci][lang]
                        if s != own_subj and s not in prot_ent[fi][lang]]
            cands = []
            for t in templates:
                for ent in new_ents:
                    cands.append(t.format(ent))
            if len(set(cands)) < n_per_lang:
                for t in templates:
                    for ent in sorted(prot_ent[fi][lang]):
                        cands.append(t.format(ent))
                stats["topped_up"] += 1
            seen, picked = set(), []
            order = rng.permutation(len(cands))
            for idx in order:
                s = cands[idx]
                if s in seen or s in prot_str[fi][lang]:
                    continue
                seen.add(s)
                picked.append(s)
                if len(picked) >= n_per_lang:
                    break
            stats["total"] += len(picked)
            stats["overlap"] += len(set(picked) & prot_str[fi][lang])
            if len(picked) < n_per_lang:
                stats["short"] += 1
            n_eval[fi][lang] = picked
    stats["n_clusters"] = len(clusters)
    stats["cluster_sizes"] = sorted([len(v) for v in clusters.values()], reverse=True)[:10]
    return n_eval, stats


def evaluation_entries(all_entries, n_eval, n, offset=0):
    if n < 1 or offset < 0 or offset + n > len(all_entries):
        raise ValueError("Fresh-neighborhood selection is outside the aligned fact set")
    entries, groups = [], []
    summary = {"total": 0, "empty": 0, "short": 0, "overlap": 0}
    for index in range(offset, offset + n):
        source = all_entries[index]
        entry = {**source, "eval": {lang: dict(data) for lang, data in source["eval"].items()}}
        group = {"case_id": source["case_id"], "languages": {}}
        if set(n_eval[index]) != set(LANGUAGES):
            raise ValueError("Fresh-neighborhood language coverage differs")
        for lang in LANGUAGES:
            original = list(source["eval"][lang]["locality_prompts"])
            fresh = list(n_eval[index][lang])
            if len(original) != 10 or len(fresh) > 10 or len(set(fresh)) != len(fresh) or set(fresh) & set(original):
                raise ValueError("Fresh prompts must be locally deduplicated and disjoint from original neighbors")
            entry["eval"][lang]["locality_prompts"] = fresh
            group["languages"][lang] = {"protection_prompts": original, "evaluation_prompts": fresh}
            summary["total"] += len(fresh)
            summary["empty"] += not fresh
            summary["short"] += len(fresh) < 10
        entries.append(entry)
        groups.append(group)
    return entries, {"groups": groups, "summary": summary, "selected_prompt_sha256": digest_json(groups)}


def verify_fresh_neighborhoods(result):
    record = result["fresh_neighborhoods"]
    rows = result["per_entry"]
    required = {"source_full_entries_sha256", "source_fact_count", "selection_offset", "generator_identity", "seed"}
    if not required <= record.keys():
        raise ValueError("Fresh-neighborhood full-source provenance is missing")
    identity = record["generator_identity"]
    if not {"source_entries_sha256", "source_fact_count", "seed", "n_per_lang", "code_sha256", "dataset_assets"} <= identity.keys():
        raise ValueError("Fresh-neighborhood generator identity is incomplete")
    if (record["source_full_entries_sha256"] != identity.get("source_entries_sha256")
            or record["source_fact_count"] != identity.get("source_fact_count")
            or record["seed"] != identity.get("seed") or identity.get("n_per_lang") != 10):
        raise ValueError("Fresh-neighborhood full-source identity differs")
    count, offset = record["source_fact_count"], record["selection_offset"]
    if not isinstance(count, int) or not isinstance(offset, int) or offset < 0 or offset + len(rows) > count:
        raise ValueError("Fresh-neighborhood selection exceeds its full-source bounds")
    if (record["protocol"] != "local_string_disjoint_original_protection"
            or record["empty_locality"] != 1.0 or record["requested_per_language"] != 10):
        raise ValueError("Unknown fresh-neighborhood protocol")
    groups = record["groups"]
    if [group["case_id"] for group in groups] != [row["case_id"] for row in rows]:
        raise ValueError("Fresh-neighborhood fact IDs differ from evaluation")
    if digest_json(groups) != record["selected_prompt_sha256"]:
        raise ValueError("Fresh-neighborhood prompt identity differs")
    summary = {"total": 0, "empty": 0, "short": 0, "overlap": 0}
    for group, row in zip(groups, rows):
        if set(group["languages"]) != set(LANGUAGES):
            raise ValueError("Fresh-neighborhood language coverage differs")
        for lang in LANGUAGES:
            data = group["languages"][lang]
            original, fresh = data["protection_prompts"], data["evaluation_prompts"]
            if len(original) != 10 or len(fresh) > 10 or len(set(fresh)) != len(fresh) or set(fresh) & set(original):
                raise ValueError("Fresh-neighborhood local disjointness or cardinality differs")
            if [p["prompt"] for p in row["prompt_details"][lang]["neighbors"]] != fresh:
                raise ValueError("Evaluated neighbor prompts differ from the recorded fresh set")
            summary["total"] += len(fresh)
            summary["empty"] += not fresh
            summary["short"] += len(fresh) < 10
    if summary != record["summary"]:
        raise ValueError("Fresh-neighborhood counts differ from their evidence")
