import json

import pytest
import torch

from slea.artifacts import Cache, digest_json, write_json
from slea.prepared import INPUT_DEFAULTS, INPUT_FIELDS, KINDS, PreparedInputs, seal_run


def producer(tmp_path):
    config = {key: 1 for key in INPUT_FIELDS if key not in INPUT_DEFAULTS}
    config.update(mom2_update_weight=15000, alpha=1)
    entries = [{"case_id": 17}, {"case_id": 5}]
    assets = {"model": "hash"}
    identity = {"config": config, "assets": assets, "case_ids": [17, 5],
                "entries_sha256": digest_json(entries), "code_sha256": "producer-code"}
    cache = Cache(tmp_path / "cache", identity)
    for kind in KINDS:
        cache.get(kind, lambda: torch.tensor([1, 2]))
    directory = tmp_path / "run"
    directory.mkdir()
    write_json(directory / "manifest.json", {**identity, "status": "prepared", "run_id": "run",
                                             "cache_events": cache.events})
    return directory, config, entries, assets


def test_prepared_allows_solve_changes_and_records_provenance(tmp_path):
    directory, config, entries, assets = producer(tmp_path)
    inputs = PreparedInputs(directory, {**config, "mom2_update_weight": 1000, "alpha": 0.3},
                            entries, assets, tmp_path / "hashes")
    assert torch.equal(inputs.get("keys"), torch.tensor([1, 2]))
    assert inputs.events[0]["producer_code_sha256"] == "producer-code"
    assert len(inputs.events[0]["sha256"]) == 64


@pytest.mark.parametrize("change", ["value", "order", "slice", "assets", "unfinished"])
def test_prepared_rejects_incompatible_inputs(tmp_path, change):
    directory, config, entries, assets = producer(tmp_path)
    if change == "value":
        config = {**config, "v_lr": 0.1}
    elif change == "order":
        entries = entries[::-1]
    elif change == "slice":
        entries = entries[:1]
    elif change == "assets":
        assets = {"model": "other"}
    else:
        path = directory / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["status"] = "running"
        write_json(path, manifest)
    with pytest.raises(ValueError):
        PreparedInputs(directory, config, entries, assets, tmp_path / "hashes")


def test_prepared_rejects_substituted_artifact(tmp_path):
    directory, config, entries, assets = producer(tmp_path)
    inputs = PreparedInputs(directory, config, entries, assets, tmp_path / "hashes")
    path = inputs.paths["keys"]
    saved = torch.load(path, weights_only=True)
    saved["identity"]["code_sha256"] = "other-code"
    torch.save(saved, path)
    with pytest.raises(ValueError, match="checksum changed"):
        inputs.get("keys")


def test_prepared_rejects_tensor_change_with_unchanged_identity(tmp_path):
    directory, config, entries, assets = producer(tmp_path)
    inputs = PreparedInputs(directory, config, entries, assets, tmp_path / "hashes")
    saved = torch.load(inputs.paths["keys"], weights_only=True)
    saved["value"].add_(10)
    torch.save(saved, inputs.paths["keys"])
    with pytest.raises(ValueError, match="checksum changed"):
        inputs.get("keys")


def test_prepared_tracks_artifact_identity_through_consumers(tmp_path):
    directory, config, entries, assets = producer(tmp_path)
    changed = {**config, "alpha": .3}
    first = PreparedInputs(directory, changed, entries, assets, tmp_path / "hashes")
    for kind in KINDS:
        first.get(kind)
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    manifest = {**first.manifest, "run_id": "consumer", "config": changed,
                "code_sha256": "consumer-code", "cache_events": first.events}
    write_json(consumer / "manifest.json", manifest)
    chained = PreparedInputs(consumer, changed, entries, assets, tmp_path / "hashes")
    assert torch.equal(chained.get("keys"), torch.tensor([1, 2]))
    assert chained.events[0]["producer_code_sha256"] == "consumer-code"
    assert chained.events[0]["artifact_code_sha256"] == "producer-code"


@pytest.mark.parametrize("field,value", [("delta_init_std", .1), ("delta_init_seed", 99)])
def test_prepared_checks_value_initialization_defaults(tmp_path, field, value):
    directory, config, entries, assets = producer(tmp_path)
    PreparedInputs(directory, {**config, **INPUT_DEFAULTS}, entries, assets, tmp_path / "hashes")
    with pytest.raises(ValueError, match=field):
        PreparedInputs(directory, {**config, field: value}, entries, assets, tmp_path / "hashes")


def test_old_producer_requires_explicit_post_run_seal(tmp_path):
    directory, config, entries, assets = producer(tmp_path)
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    for event in manifest["cache_events"]:
        del event["sha256"], event["artifact_identity_sha256"]
    write_json(path, manifest)
    with pytest.raises(ValueError, match="explicit checksum seal"):
        PreparedInputs(directory, config, entries, assets, tmp_path / "hashes")
    seal_run(directory)
    inputs = PreparedInputs(directory, config, entries, assets, tmp_path / "hashes")
    assert torch.equal(inputs.get("keys"), torch.tensor([1, 2]))
    assert inputs.events[0]["digest_origin"] == "post_run_seal"
    assert json.loads(path.read_text()) == manifest
    with pytest.raises(FileExistsError):
        seal_run(directory)


def test_context_resampling_reuses_only_context_independent_inputs(tmp_path):
    directory, config, entries, assets = producer(tmp_path)
    changed = {**config, 'context_seed': 123}
    with pytest.raises(ValueError, match='context_seed'):
        PreparedInputs(directory, changed, entries, assets, tmp_path / 'hashes')
    prepared = PreparedInputs(directory, changed, entries, assets, tmp_path / 'hashes', resample_contexts=True)
    for kind in ('phase_a', 'neighbors', 'pre_predictions'):
        assert torch.equal(prepared.get(kind), torch.tensor([1, 2]))
    for kind in ('contexts', 'keys'):
        with pytest.raises(ValueError, match='rebuild'):
            prepared.get(kind)
    for field in ('seed', 'v_lr', 'n'):
        with pytest.raises(ValueError, match=field):
            PreparedInputs(directory, {**changed, field: 999}, entries, assets, tmp_path / 'hashes', resample_contexts=True)
    with pytest.raises(ValueError, match='explicit context seed'):
        PreparedInputs(directory, config, entries, assets, tmp_path / 'hashes', resample_contexts=True)


def test_context_seed_is_part_of_new_context_and_key_identity():
    from slea.prepared import check_config
    for kind in (None, 'contexts', 'keys'):
        with pytest.raises(ValueError, match='context_seed'):
            check_config({'context_seed': 1}, {'context_seed': 2}, kind)
    for kind in ('phase_a', 'neighbors', 'pre_predictions'):
        check_config({'context_seed': 1}, {'context_seed': 2}, kind)


def test_context_sampling_seed_is_repeatable_and_restores_rng(monkeypatch):
    from slea.run import sample_contexts
    monkeypatch.setattr('slea.run.contexts.get_context_templates', lambda model, tok, lang: torch.rand(5))
    torch.manual_seed(31)
    before = torch.get_rng_state().clone()
    first = sample_contexts(None, None, ['en', 'zh'], 99, 'cpu')
    assert torch.equal(before, torch.get_rng_state())
    second = sample_contexts(None, None, ['en', 'zh'], 99, 'cpu')
    third = sample_contexts(None, None, ['en', 'zh'], 100, 'cpu')
    assert all(torch.equal(first[lang], second[lang]) for lang in first)
    assert not torch.equal(first['en'], first['zh'])
    assert not torch.equal(first['en'], third['en'])
