import json

import pytest

from slea.benchmarks import BMIKE_LANGUAGES, adapt_mlake, load_bmike_entries, load_mlake_entries
from slea.prompts import LANGUAGES


def test_bmike_complete_language_filter_and_single_offset(tmp_path):
    rows = []
    for cid in [34, 40, 52, 70]:
        blocks = {lang: {"src": "entity is", "subject": "entity", "alt": "new", "old": "old",
                         "rephrase": "entity was", "loc": "neighbor is"} for lang in BMIKE_LANGUAGES}
        if cid == 40:
            del blocks["he"]
        rows.append({"case_id": cid, "languages": blocks})
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    selected = load_bmike_entries(path, 2, 1)
    assert [entry["case_id"] for entry in selected] == [52, 70]
    assert list(selected[0]["eval"]) == BMIKE_LANGUAGES
    assert len(selected[0]["eval"]["en"]["locality_prompts"]) == 1
    with pytest.raises(ValueError, match="unavailable"):
        load_bmike_entries(path, 4)


def raw_mlake(tmp_path):
    for lang in LANGUAGES:
        rows = []
        for i in range(8):
            subject = f"Entity{i}"
            question, prompt = f"What language does {subject} speak?", f"{subject} speaks New"
            if lang == "zh":
                question, prompt = f"《书{i}》的语言？", f"《书{i}》使用New"
            elif lang == "ja":
                question, prompt = f"東京{i}は何ですか？", f"東京{i}はNewです"
            rows.append({"question": question, "e_prompt": prompt, "o_prompt": prompt.replace("New", "Old"),
                         "e_answer": "New", "o_answer": "Old", "e_answer_aliases": ["Alias"]})
        (tmp_path / f"{lang}_qa.json").write_text(json.dumps(rows))
    return tmp_path


def test_mlake_relation_partition_and_shared_protection_evaluation_neighbors(tmp_path):
    directory = raw_mlake(tmp_path)
    entries, report = adapt_mlake(directory)
    assert report["total"] == report["usable"] == 8
    assert report["edit_ids"] == [0, 1, 2]
    assert report["pool_ids"] == [3, 4, 5, 6, 7]
    for entry in entries[:3]:
        for lang in LANGUAGES:
            data = entry["eval"][lang]
            assert data["subject"] in data["prompt"]
            assert data["rephrase_prompts"] == []
            assert data["locality_prompts"] == [pool["eval"][lang]["prompt"] for pool in entries[3:]]
            assert entry["mlake"][lang]["e_aliases"] == ["Alias"]
    assert load_mlake_entries(directory, 2, 1)[0] == entries[1:3]
    with pytest.raises(ValueError, match="unavailable"):
        load_mlake_entries(directory, 4)
    with pytest.raises(ValueError, match="first-200"):
        load_mlake_entries(directory, 201)


def test_mlake_rejects_unaligned_raw_language_files(tmp_path):
    directory = raw_mlake(tmp_path)
    (directory / "ja_qa.json").write_text("[]")
    with pytest.raises(ValueError, match="index-aligned"):
        adapt_mlake(directory)
