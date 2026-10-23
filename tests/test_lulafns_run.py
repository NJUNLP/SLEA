import json

import pytest

from slea.lulafns_run import load_and_validate_paraphrases, subject_complete
from slea.prompts import LANGUAGES


def _entry(case_id=7):
    return {
        "case_id": case_id,
        "eval": {
            language: {
                "subject": f"subject-{language}",
                "prompt": f"What is subject-{language}?",
                "rephrase_prompts": [f"Tell me about subject-{language}?"],
            }
            for language in LANGUAGES
        },
    }


def _artifact(entry, review_status="approved"):
    case = {}
    for language in LANGUAGES:
        subject = entry["eval"][language]["subject"]
        case[language] = [f"How would you describe {subject} variant {index}?" for index in range(30)]
    return {
        "schema": "lulafns-paraphrases-v1",
        "generator": {"model": "approved-instruct-generator"},
        "review_status": review_status,
        "cases": {str(entry["case_id"]): case},
    }


def test_subject_complete_requires_every_edit_and_evaluation_prompt():
    entry = _entry()
    assert subject_complete(entry)
    entry["eval"]["de"]["rephrase_prompts"] = ["The subject was omitted."]
    assert not subject_complete(entry)


def test_localization_artifact_requires_approval_and_rejects_eg_overlap(tmp_path):
    entry = _entry()
    path = tmp_path / "pgs.json"
    path.write_text(json.dumps(_artifact(entry, review_status="needs_manual_semantic_review")))
    with pytest.raises(ValueError, match="semantic review"):
        load_and_validate_paraphrases(path, [entry], 30)

    document = _artifact(entry)
    document["cases"]["7"]["en"][0] = entry["eval"]["en"]["prompt"]
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="leaks E/G"):
        load_and_validate_paraphrases(path, [entry], 30)


def test_approved_localization_artifact_is_accepted_and_hashed(tmp_path):
    entry = _entry()
    path = tmp_path / "pgs.json"
    path.write_text(json.dumps(_artifact(entry)))
    selected, audit = load_and_validate_paraphrases(path, [entry], 30)
    assert len(selected["7"]["ja"]) == 30
    assert audit["cases"]["7"]["fr"]["unique"] == 30
