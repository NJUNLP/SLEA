import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .prompts import LANGUAGES

BMIKE_LANGUAGES = ["en", "zh", "fr", "ja", "de", "es", "pt", "ru", "ar", "he", "fa", "hi", "tr", "vi", "id"]

STOP_REL_ZH = '的是在有曾由向信奉来自担任成为出生工作于了和与或及其为他她它这那'
JA_PARTICLES = 'はがのをにでもへとや'


def answer_span(prompt, answer):
    i = prompt.find(answer)
    return (i, i + len(answer)) if i >= 0 else None


def cap_spans(text):
    words = [(m.group(), m.start(), m.end()) for m in re.finditer('\\S+', text)]
    spans, cur = ([], [])
    LINK = {'of', 'the', 'de', 'van', 'von', 'der', 'des', 'la', 'le', 'du', 'and', 'und', 'et', 'di', 'da', 'del', 'el', 'al', 'zu', 'im', 'am'}
    for w, s, e in words:
        core = w.strip('.,?;:()"\'')
        if not core:
            continue
        if core[0].isupper() or core[0].isdigit():
            if cur:
                cur.append((w, s, e))
            else:
                cur = [(w, s, e)]
        elif core.lower() in LINK and cur:
            cur.append((w, s, e))
        else:
            if cur:
                spans.append(cur)
            cur = []
    if cur:
        spans.append(cur)
    return [(text[c[0][1]:c[-1][2]], len(c)) for c in spans]


def subject_latin(template, question):
    q_low = question.lower()
    best, bestn = (None, 0)
    for span, nw in cap_spans(template):
        core = span.strip('.,?;:()"\'')
        if len(core) < 2:
            continue
        if core.lower() in q_low and nw >= bestn:
            if nw > bestn or len(core) > len(best or ''):
                best, bestn = (core, nw)
    return best


def subject_ja(template, question):
    m = re.match('^[^' + JA_PARTICLES + '、。？！\\s]+', question)
    if not m:
        return None
    cand = m.group().strip()
    if len(cand) < 2:
        return None
    return cand if cand in template else None


def subject_zh(template, question):
    m = re.match('^《[^》]+》', question)
    if m and m.group() in template:
        return m.group()
    m = re.match('^[一-鿿A-Za-z0-9]+(?:·[一-鿿A-Za-z0-9]+)+', question)
    if m and m.group() in template:
        return m.group()
    best = ''
    for L in range(len(question), 1, -1):
        found = False
        for s in range(0, len(question) - L + 1):
            seg = question[s:s + L]
            if seg in template:
                best = seg
                found = True
                break
        if found:
            break
    best = best.strip('，。？！、：； \t')
    while best and best[-1] in STOP_REL_ZH:
        best = best[:-1]
    while best and best[0] in STOP_REL_ZH:
        best = best[1:]
    return best if len(best) >= 2 else None


def extract_subject(lang, template, question):
    if lang in ('en', 'fr', 'de'):
        return subject_latin(template, question)
    if lang == 'ja':
        return subject_ja(template, question)
    return subject_zh(template, question)


def relation_key_en(e_prompt, e_answer, subject):
    span = answer_span(e_prompt, e_answer)
    if span is None or subject is None:
        return None
    t = e_prompt[:span[0]] + ' ' + e_prompt[span[1]:]
    t = t.replace(subject, ' ')
    t = re.sub('[^a-z0-9 ]', ' ', t.lower())
    t = re.sub('\\s+', ' ', t).strip()
    return t if len(t) >= 3 else None


def load_bmike_entries(path, n, offset=0, languages=None):
    if n < 1 or offset < 0:
        raise ValueError("n must be positive and offset must be nonnegative")
    languages = BMIKE_LANGUAGES if languages is None else languages
    entries = []
    with Path(path).open() as stream:
        for line in stream:
            record = json.loads(line)
            blocks = record["languages"]
            if any(lang not in blocks for lang in languages):
                continue
            english = blocks["en"]
            entry = {"case_id": record["case_id"],
                     "edit": {"prompt": english["src"], "subject": english["subject"],
                              "target_new": english["alt"], "target_true": english["old"]}, "eval": {}}
            for lang in languages:
                block = blocks[lang]
                entry["eval"][lang] = {
                    "prompt": block["src"], "subject": block["subject"],
                    "target_new": block["alt"], "target_true": block["old"],
                    "rephrase_prompts": [block["rephrase"]] if block.get("rephrase") else [],
                    "locality_prompts": [block["loc"]] if block.get("loc") else [],
                }
            entries.append(entry)
            if len(entries) >= offset + n:
                break
    selected = entries[offset:offset + n]
    if len(selected) != n:
        raise ValueError("The requested number of complete BMIKE facts is unavailable")
    if len({entry["case_id"] for entry in selected}) != n:
        raise ValueError("Duplicate BMIKE case IDs")
    return selected


def adapt_mlake(raw_directory):
    raw = {lang: json.loads((Path(raw_directory) / f"{lang}_qa.json").read_text()) for lang in LANGUAGES}
    total = len(raw["en"])
    if not all(len(raw[lang]) == total for lang in LANGUAGES):
        raise ValueError("MLaKE language files must be index-aligned")
    stats = {lang: Counter() for lang in LANGUAGES}
    facts = []
    for index in range(total):
        row = {"idx": index, "langs": {}, "usable": True}
        for lang in LANGUAGES:
            item = raw[lang][index]
            span = answer_span(item["e_prompt"], item["e_answer"])
            if span is None:
                stats[lang]["answer_not_in_eprompt"] += 1
                row["langs"][lang] = None
                row["usable"] = False
                continue
            template = (item["e_prompt"][:span[0]] + " " + item["e_prompt"][span[1]:]).strip()
            subject = extract_subject(lang, template, item["question"])
            if subject is None or subject not in item["question"]:
                stats[lang]["subject_fail"] += 1
                row["langs"][lang] = None
                row["usable"] = False
                continue
            stats[lang]["ok"] += 1
            row["langs"][lang] = {
                "question": item["question"], "subject": subject,
                "e_answer": item["e_answer"], "e_aliases": item.get("e_answer_aliases", []),
                "o_answer": item["o_answer"], "o_aliases": item.get("o_answer_aliases", []),
                "e_prompt": item["e_prompt"], "o_prompt": item["o_prompt"],
            }
        row["relation_en"] = relation_key_en(
            raw["en"][index]["e_prompt"], raw["en"][index]["e_answer"],
            row["langs"]["en"]["subject"] if row["langs"]["en"] else None)
        facts.append(row)
    usable = [fact for fact in facts if fact["usable"] and fact["relation_en"]]
    clusters = defaultdict(list)
    for fact in usable:
        clusters[fact["relation_en"]].append(fact["idx"])
    sizes = Counter(len(members) for members in clusters.values())
    by_id = {fact["idx"]: fact for fact in usable}
    ordered_clusters = sorted(clusters.items(), key=lambda item: -len(item[1]))
    edit_ids, edit_order = set(), []
    for relation, members in ordered_clusters:
        cap = max(len(members) - 5, 0)
        for index in members[:cap]:
            if len(edit_order) >= 200:
                break
            edit_ids.add(index)
            edit_order.append(index)
        if len(edit_order) >= 200:
            break
    counts = Counter()
    for index in edit_order:
        held_out = [j for j in clusters[by_id[index]["relation_en"]] if j not in edit_ids]
        neighbors = held_out[:10]
        by_id[index]["neighbors"] = neighbors
        counts[len(neighbors)] += 1
    pool = [fact["idx"] for fact in usable if fact["idx"] not in edit_ids]
    usable = [by_id[index] for index in edit_order] + [by_id[index] for index in pool]
    entries = []
    for fact in usable:
        english = fact["langs"]["en"]
        entry = {"case_id": fact["idx"], "relation_en": fact["relation_en"],
                 "edit": {"prompt": english["question"], "subject": english["subject"],
                          "target_new": english["e_answer"], "target_true": english["o_answer"]},
                 "eval": {}, "mlake": {}}
        for lang in LANGUAGES:
            data = fact["langs"][lang]
            nb_prompts = [by_id[j]["langs"][lang]["question"] for j in fact.get("neighbors", [])]
            nb_targets = [by_id[j]["langs"][lang]["o_answer"] for j in fact.get("neighbors", [])]
            entry["eval"][lang] = {
                "prompt": data["question"], "subject": data["subject"],
                "target_new": data["e_answer"], "target_true": data["o_answer"],
                "rephrase_prompts": [], "locality_prompts": nb_prompts, "locality_targets": nb_targets,
            }
            entry["mlake"][lang] = {"e_aliases": data["e_aliases"], "o_aliases": data["o_aliases"],
                                     "e_prompt": data["e_prompt"], "o_prompt": data["o_prompt"]}
        entries.append(entry)
    return entries, {"total": total, "usable": len(usable), "edit_count": len(edit_order),
                     "per_lang": {lang: dict(stats[lang]) for lang in LANGUAGES},
                     "n_clusters": len(clusters), "cluster_sizes": sizes.most_common(20),
                     "neighbor_counts": dict(counts), "edit_ids": edit_order, "pool_ids": pool}


def load_mlake_entries(raw_directory, n=200, offset=0):
    if n < 1 or offset < 0 or n + offset > 200:
        raise ValueError("MLaKE selection must stay within the fixed first-200 edit partition")
    entries, report = adapt_mlake(raw_directory)
    if offset + n > report["edit_count"]:
        raise ValueError("The requested number of MLaKE edit facts is unavailable")
    return entries[offset:offset + n], report
