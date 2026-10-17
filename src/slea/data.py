import json
from pathlib import Path

import pyarrow as pa

from .prompts import LANGUAGES


BLOCK_ORDER = ["de", "en", "fr", "ja", "zh"]


def load_entries(dataset_dir, n, offset=0):
    if (n is not None and n < 1) or offset < 0:
        raise ValueError("n must be positive or None and offset must be nonnegative")
    split = Path(dataset_dir) / "test"
    state = json.loads((split / "state.json").read_text())
    tables = []
    for item in state["_data_files"]:
        path = (split / item["filename"]).resolve()
        if not path.is_relative_to(split.resolve()):
            raise ValueError("Dataset shard must remain inside the test directory")
        with pa.memory_map(str(path), "r") as stream:
            tables.append(pa.ipc.open_stream(stream).read_all())
    return align_rows(pa.concat_tables(tables).to_pylist(), n, offset)


def align_rows(rows, n, offset=0):
    if (n is not None and n < 1) or offset < 0 or len(rows) % len(BLOCK_ORDER):
        raise ValueError("Invalid sample selection or language-block layout")
    block_size = len(rows) // len(BLOCK_ORDER)
    blocks = {lang: rows[i * block_size:(i + 1) * block_size]
              for i, lang in enumerate(BLOCK_ORDER)}
    indices = {lang: {row["case_id"]: row for row in block}
               for lang, block in blocks.items()}
    if any(len(indices[lang]) != block_size for lang in BLOCK_ORDER):
        raise ValueError("Duplicate case IDs within a language block")
    aligned = [row for row in blocks["en"]
               if all(row["case_id"] in indices[lang] for lang in LANGUAGES)]
    selected = aligned[offset:] if n is None else aligned[offset:offset + n]
    if not selected or (n is not None and len(selected) != n):
        raise ValueError("The requested number of aligned facts is unavailable")
    entries = []
    for row in selected:
        cid = row["case_id"]
        evaluation = {}
        for lang in LANGUAGES:
            parallel = indices[lang][cid]
            rewrite = parallel["requested_rewrite"]
            subject = rewrite["subject"]
            evaluation[lang] = {
                "prompt": rewrite["prompt"].replace("{}", subject),
                "subject": subject,
                "target_new": rewrite["target_new"]["str"],
                "target_true": rewrite["target_true"]["str"],
                "rephrase_prompts": [p.replace("{}", subject) for p in parallel["paraphrase_prompts"]],
                "locality_prompts": [p.replace("{}", subject) for p in parallel["neighborhood_prompts"]],
            }
            if len(evaluation[lang]["locality_prompts"]) != 10:
                raise ValueError("The main Multi-CounterFact protocol requires ten neighbors per language")
        edit = {key: evaluation["en"][key] for key in ("prompt", "subject", "target_new", "target_true")}
        entries.append({"case_id": cid, "edit": edit, "eval": evaluation})
    return entries


def neighborhood_audit(entries):
    overlaps = 0
    for entry in entries:
        for data in entry["eval"].values():
            neighbors = data["locality_prompts"]
            overlaps += bool(set(neighbors[:5]) & set(neighbors[5:]))
    return {"fact_language_groups": len(entries) * len(LANGUAGES),
            "positional_half_groups_with_text_overlap": overlaps}
