from types import SimpleNamespace

import pytest
import torch

from slea import alphaedit, memit_write, variants
from slea.artifacts import Cache
from slea.firing import select_fire_positions, select_fire_positions_multi
from slea.preserve_select import select_greedy, select_sdedup, select_topk_s
from slea.prompts import LANGUAGES


def inputs():
    generator = torch.Generator().manual_seed(11)
    layers = list(range(5))
    keys = [{layer: torch.randn(5, 6, generator=generator) for layer in layers} for _ in range(2)]
    matrices = {layer: torch.eye(6, dtype=torch.float64) for layer in layers}
    neighbors = [{"lens": torch.full((50,), 3), "keys": {
        layer: torch.randn(50, 3, 6, generator=generator).half() for layer in layers}} for _ in range(2)]
    entries = []
    for fi in range(2):
        data = {lang: {"subject": f"entity-{fi}-{lang}", "prompt": "{} is", "target_new": "new"}
                for lang in LANGUAGES}
        entries.append({"case_id": fi, "edit": data["en"], "eval": data})
    facts = [{"target_align": torch.tensor([1., 2.], dtype=torch.bfloat16),
              "Vw": torch.arange(10).reshape(5, 2).float(), "delta": torch.tensor([.25, .5])} for _ in entries]
    hp = SimpleNamespace(layers=layers, device="cpu", mom2_update_weight=2, rewrite_module_tmp="proj",
                         tau=.05, cap=8, alpha=1, pins=4, selector="greedy", tau_weak=.62,
                         protection_split="all", projection_mode="nullspace")
    return entries, facts, keys, neighbors, matrices, hp, {lang: [["{}"]] for lang in LANGUAGES}


def test_unprotected_key_uses_original_shared_solver(monkeypatch):
    arm = "no_protection"
    entries, facts, keys, nb, matrices, hp, templates = inputs()
    captured = {}

    def solve(model, tok, requests, hparams, shared, targets, contexts):
        captured.update(shared=shared, targets=targets, requests=requests)
        return {}

    monkeypatch.setattr(memit_write, "execute_memit_shared_key", solve)
    diagnostic = variants.apply_variant(None, None, entries, facts, keys, nb, matrices, hp, templates, None, arm, "cpu")
    assert diagnostic["pins_per_fact"] == [0, 0]
    assert captured["targets"].dtype == torch.float32
    assert [r["lang"] for r in captured["requests"]] == ["en", "en"]
    for shared in captured["shared"]:
        for key in shared.values():
            torch.testing.assert_close(key.norm(), torch.tensor(1.), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("arm,threshold,count", [("en_protected", .62, 2), ("fallback", -1, 2),
                                                  ("fallback", 2, 10), ("pl_protected", .62, 10),
                                                  ("slim", .62, 2), ("fused", .62, 2)])
def test_variant_pair_targets_and_protection(monkeypatch, arm, threshold, count):
    entries, facts, keys, nb, matrices, hp, templates = inputs()
    hp.tau_weak = threshold
    captured = {}

    def current(model, tok, requests, hparams, layers, device):
        captured["requests"] = requests
        return lambda layer: None

    def solve(model, tok, hparams, edit, targets, protection, layers, current):
        captured.update(edit=edit, targets=targets, protection=protection)
        return {}

    monkeypatch.setattr(memit_write, "make_cur_zs_fn", current)
    monkeypatch.setattr(memit_write, "execute_pairs_solve", solve)
    diagnostic = variants.apply_variant(None, None, entries, facts, keys, nb, matrices, hp, templates, None, arm, "cpu")
    assert diagnostic["edit_pairs"] == count
    assert captured["targets"].shape == (2, count)
    if count == 10:
        assert [r["lang"] for r in captured["requests"]] == LANGUAGES * 2
        expected = torch.stack([f["Vw"][li] + f["delta"] for f in facts for li in range(5)], dim=1)
        torch.testing.assert_close(captured["targets"], expected)
    else:
        expected = torch.stack([f["target_align"] for f in facts], dim=1).to(captured["targets"].dtype)
        torch.testing.assert_close(captured["targets"], expected)
    if arm == "en_protected":
        for layer in hp.layers:
            torch.testing.assert_close(captured["edit"][layer], torch.stack([k[layer][0] for k in keys], dim=1))
        assert captured["targets"].dtype == torch.bfloat16
    assert sum(diagnostic["pins_per_fact"]) == captured["protection"][0].shape[1]


@pytest.mark.parametrize('arm', ['mean_raw', 'maxmin_natural_norm'])
def test_realized_calibration_keys_are_not_unit_metric_controls(tmp_path, monkeypatch, arm):
    from slea.qp import maxmin_key
    entries, facts, keys, nb, matrices, hp, templates = inputs()
    cache = Cache(tmp_path / 'cache', {'case_ids': [entry['case_id'] for entry in entries]})
    captured = {}

    def solve(model, tok, requests, hparams, shared, targets, contexts):
        captured.update(shared=shared, targets=targets)
        return {}

    monkeypatch.setattr(memit_write, 'execute_memit_shared_key', solve)
    diagnostic = variants.apply_variant(None, None, entries, facts, keys, nb, matrices, hp, templates, cache, arm, 'cpu')
    assert diagnostic['pins_per_fact'] == [0, 0] and diagnostic['edit_pairs'] == 2
    saved = torch.load(diagnostic['key_artifact']['path'], weights_only=True)['value']
    assert saved['key_policy'] == arm
    for fi, fact in enumerate(keys):
        for layer in hp.layers:
            expected = fact[layer].mean(0) if arm == 'mean_raw' else maxmin_key(fact[layer], matrices[layer])[0]
            torch.testing.assert_close(captured['shared'][fi][layer], expected, atol=0, rtol=0)
            torch.testing.assert_close(saved['keys'][fi][layer], expected, atol=0, rtol=0)
    torch.testing.assert_close(captured['targets'], torch.stack([f['target_align'].float() for f in facts], dim=1))


def test_cluster2_enumerates_balanced_split_and_preserves_cluster_mean_diagnostic():
    import numpy as np
    from slea.qp import build_cluster2_keys_all
    layers = [7, 8, 9, 10, 11]
    keys = [{layer: torch.eye(5) for layer in layers}]
    matrices = {layer: torch.eye(5, dtype=torch.float64) for layer in layers}
    splits, clustered, diagnostic = build_cluster2_keys_all(keys, matrices, layers, 1, 'cpu')
    assert splits == [((0, 1), (2, 3, 4))]
    for layer in layers:
        for ci, members in enumerate(splits[0]):
            expected = torch.zeros(5)
            expected[list(members)] = 1 / len(members) ** .5
            torch.testing.assert_close(clustered[0][layer][ci], expected)
        expected_mean = np.mean([1 / (2 * np.sqrt(2)), 1 / (2 * np.sqrt(3))])
        assert diagnostic['fire_min_2cluster_per_layer'][str(layer)] == pytest.approx(expected_mean)


def test_cluster2_duplicates_shared_targets_and_unions_two_key_protection(monkeypatch):
    entries, facts, keys, nb, matrices, hp, templates = inputs()
    clustered = [{layer: (fact[layer][0].clone(), fact[layer][1].clone()) for layer in hp.layers} for fact in keys]
    splits = [((0, 1), (2, 3, 4))] * 2
    monkeypatch.setattr(variants, 'build_cluster2_keys_all', lambda *args: (splits, clustered, {'split_counts': {'test': 2}}))
    captured = {}

    def current(model, tok, requests, *args):
        captured['requests'] = requests
        return None

    def solve(model, tok, hp, edit, targets, protection, *args):
        captured.update(edit=edit, targets=targets, protection=protection)
        return {}

    monkeypatch.setattr(memit_write, 'make_cur_zs_fn', current)
    monkeypatch.setattr(memit_write, 'execute_pairs_solve', solve)
    diagnostic = variants.apply_variant(None, None, entries, facts, keys, nb, matrices, hp, templates, None, 'cluster2', 'cpu')
    assert diagnostic['edit_pairs'] == 4 and diagnostic['splits'] == splits
    assert [r['lang'] for r in captured['requests']] == ['en'] * 4
    expected_targets = torch.stack([f['target_align'].float() for f in facts for _ in (0, 1)], dim=1)
    torch.testing.assert_close(captured['targets'], expected_targets)
    for fi in range(2):
        key_list = [{layer: clustered[fi][layer][ci] for layer in hp.layers} for ci in (0, 1)]
        expected = select_fire_positions_multi(nb[fi], key_list, matrices, hp.layers, 'cpu', hp.tau, hp.cap)
        assert diagnostic['positions'][fi] == expected
    for layer in hp.layers:
        expected_keys = torch.stack([clustered[fi][layer][ci] for fi in range(2) for ci in (0, 1)], dim=1)
        torch.testing.assert_close(captured['edit'][layer], expected_keys)


def test_fresh_pl_protection_is_unconditional_and_promotes_before_addition(monkeypatch):
    entries, facts, keys, nb, matrices, hp, templates = inputs()
    hp.evaluation_neighborhood = "fresh"
    for fact in facts:
        fact["Vw"] = torch.full((5, 2), 256., dtype=torch.bfloat16)
        fact["delta"] = torch.full((2,), .5, dtype=torch.bfloat16)
    captured = {}
    monkeypatch.setattr(variants, "opt_key_of", lambda *args: pytest.fail("Unconditional per-language control must not route via QP"))
    monkeypatch.setattr(memit_write, "make_cur_zs_fn", lambda *args: None)
    def solve(model, tok, hparams, edit, targets, protection, layers, current):
        captured.update(edit=edit, targets=targets)
        return {}
    monkeypatch.setattr(memit_write, "execute_pairs_solve", solve)
    diagnostic = variants.apply_variant(None, None, entries, facts, keys, nb, matrices, hp, templates, None, "pl_protected", "cpu")
    assert diagnostic["edit_pairs"] == 10 and diagnostic["routing"] == "unconditional_per_language"
    assert "weak_threshold" not in diagnostic
    assert captured["targets"].dtype == torch.float32
    assert torch.equal(captured["targets"], torch.full((2, 10), 256.5))
    for layer in hp.layers:
        assert torch.equal(captured["edit"][layer], torch.stack([fact[layer][li] for fact in keys for li in range(5)], dim=1))
    for index in range(2):
        expected = select_fire_positions_multi(nb[index], [
            {layer: keys[index][layer][li] for layer in hp.layers} for li in range(5)], matrices, hp.layers, "cpu", hp.tau, hp.cap)
        assert diagnostic["positions"][index] == expected


def test_half_protection_keeps_positions_not_deduplicated_text(monkeypatch):
    entries, facts, keys, nb, matrices, hp, templates = inputs()
    hp.protection_split = "half"
    monkeypatch.setattr(memit_write, "make_cur_zs_fn", lambda *args: None)
    monkeypatch.setattr(memit_write, "execute_pairs_solve", lambda *args: {})
    diagnostic = variants.apply_variant(None, None, entries, facts, keys, nb, matrices, hp, templates, None, "en_protected", "cpu")
    assert all(p % 10 < 5 for pos in diagnostic["positions"] for p, _ in pos)
    assert all(len({p for p, _ in pos}) == 25 for pos in diagnostic["positions"])


def test_merging_uses_same_align_target_and_independent_clean_edits(monkeypatch):
    entries, facts, keys, nb, matrices, hp, templates = inputs()
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(6, 2, bias=False, dtype=torch.float64)
    original = model.proj.weight.detach().clone()
    languages, updates = [], []

    def current(model, tok, requests, *args):
        languages.append([r["lang"] for r in requests])
        return None

    def solve(model, tok, hparams, edit, targets, protection, layers, current):
        torch.testing.assert_close(model.proj.weight, original, atol=0, rtol=0)
        torch.testing.assert_close(targets, torch.stack([f["target_align"].float() for f in facts], dim=1))
        assert all(value.shape[1] == 0 for value in protection.values())
        adj = edit[0].double()
        updates.append(targets.double() @ adj.T)
        return {"proj.weight": (adj, targets.double())}

    monkeypatch.setattr(memit_write, "make_cur_zs_fn", current)
    monkeypatch.setattr(memit_write, "execute_pairs_solve", solve)
    variants.apply_variant(model, None, entries, facts, keys, nb, matrices, hp, templates, None, "merge_avg", "cpu")
    assert languages == [[lang] * 2 for lang in LANGUAGES]
    torch.testing.assert_close(model.proj.weight, original + sum(updates) / 5, atol=1e-12, rtol=1e-12)


def test_native_merging_uses_per_language_targets_and_independent_clean_edits(monkeypatch):
    entries, facts, keys, nb, matrices, hp, templates = inputs()
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(6, 2, bias=False, dtype=torch.float64)
    original = model.proj.weight.detach().clone()
    languages, updates = [], []

    def current(model, tok, requests, *args):
        languages.append([r["lang"] for r in requests])
        return None

    def solve(model, tok, hparams, edit, targets, protection, layers, current):
        torch.testing.assert_close(model.proj.weight, original, atol=0, rtol=0)
        li = len(updates)
        expected = torch.stack([f["Vw"][li] + f["delta"] for f in facts], dim=1)
        torch.testing.assert_close(targets, expected)
        assert all(value.shape[1] == 0 for value in protection.values())
        adj = edit[0].double()
        updates.append(targets.double() @ adj.T)
        return {"proj.weight": (adj, targets.double())}

    monkeypatch.setattr(memit_write, "make_cur_zs_fn", current)
    monkeypatch.setattr(memit_write, "execute_pairs_solve", solve)
    diagnostic = variants.apply_variant(model, None, entries, facts, keys, nb, matrices, hp, templates, None,
                                        "merge_mean_native", "cpu")
    assert languages == [[lang] * 2 for lang in LANGUAGES]
    assert diagnostic["merge_target_policy"] == "per_language_native"
    torch.testing.assert_close(model.proj.weight, original + sum(updates) / 5, atol=1e-12, rtol=1e-12)


def test_alphaedit_equation_orientation_and_restoration():
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(3, 2, bias=False, dtype=torch.float64)
    original = model.proj.weight.detach().clone()
    hp = SimpleNamespace(rewrite_module_tmp="proj")
    edit = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)
    targets = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64)
    P = torch.diag(torch.tensor([1., 0., 1.], dtype=torch.float64))
    deltas = alphaedit.execute_alphaedit_solve(model, None, hp, {7: edit}, targets, [7],
                                              lambda layer: torch.zeros_like(targets), {7: P})
    torch.testing.assert_close(model.proj.weight, original, atol=0, rtol=0)
    expected = torch.linalg.solve(P @ (edit @ edit.T) + torch.eye(3), P @ edit @ targets.T)
    torch.testing.assert_close(deltas["proj.weight"], expected, atol=1e-12, rtol=1e-12)
    alphaedit.apply_upds(model, deltas)
    torch.testing.assert_close(model.proj.weight, original + expected.T, atol=1e-12, rtol=1e-12)


def test_alphaedit_projection_uses_raw_covariance_strict_threshold(tmp_path):
    hp = SimpleNamespace(rewrite_module_tmp="proj", device="cpu", mom2_update_weight=15000,
                         covariances={"proj": torch.diag(torch.tensor([.01, .02, .03]))})
    identity = {"assets": {"covariance/proj": "input-hash"}, "code_sha256": "code"}
    cache = Cache(tmp_path, identity)
    ps, dimensions = variants.alpha_projections(hp, [7], "cpu", cache)
    assert dimensions == {7: 1}
    torch.testing.assert_close(ps[7], torch.diag(torch.tensor([1., 0., 0.])), atol=0, rtol=0)


def test_multi_firing_single_key_matches_original():
    _, _, keys, neighbors, matrices, hp, _ = inputs()
    star = {layer: keys[0][layer][0] for layer in hp.layers}
    one = select_fire_positions(neighbors[0], star, matrices, hp.layers, "cpu")
    multi = select_fire_positions_multi(neighbors[0], [star], matrices, hp.layers, "cpu")
    assert one == multi


def test_slim_uses_valid_pool_without_fire_threshold():
    scores = torch.tensor([[.04, .03, -1.], [-.2, -.3, -1.]])
    assert set(select_topk_s(scores, 10)) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    nb = {"keys": {0: torch.tensor([[[1., 0.], [1., 0.], [0., 0.]],
                                    [[0., 1.], [0., -1.], [0., 0.]]])}}
    metric = {0: torch.eye(2, dtype=torch.float64)}
    selected = select_sdedup(scores, nb, 4, metric, [0], "cpu")
    assert (0, 0) in selected and (0, 1) not in selected
    assert (1, 0) in selected and (1, 1) in selected
    assert len(select_greedy(scores, nb, 3, metric, [0], "cpu")) == 3


def test_fused_records_actual_rounded_budget_and_metric_norm():
    _, _, keys, nb, matrices, hp, _ = inputs()
    stars = [{layer: key[layer][0].double() for layer in hp.layers} for key in keys]
    protection, diagnostic = variants.fused_protection(nb, stars, matrices, hp.layers, "cpu", 11)
    assert diagnostic["pins_per_fact"] == [20, 20]
    for layer, columns in protection.items():
        norms = (columns.double() * (matrices[layer] @ columns.double())).sum(0)
        torch.testing.assert_close(norms, torch.ones(40, dtype=torch.float64), atol=1e-6, rtol=1e-6)
    assert all(len(group) == 5 for fact in diagnostic["fused_source_positions"] for group in fact)


def test_english_protection_does_not_require_multilingual_qp(monkeypatch):
    entries, facts, keys, nb, matrices, hp, templates = inputs()
    for fact in keys:
        for layer in hp.layers:
            fact[layer][:] = fact[layer][0].clone()
    monkeypatch.setattr(variants, "opt_key_of", lambda *args: pytest.fail("English-only arm must not solve multilingual QP"))
    monkeypatch.setattr(memit_write, "make_cur_zs_fn", lambda *args: None)
    monkeypatch.setattr(memit_write, "execute_pairs_solve", lambda *args: {})
    variants.apply_variant(None, None, entries, facts, keys, nb, matrices, hp, templates, None, "en_protected", "cpu")


def test_cli_overrides_yaml_only_when_explicit():
    from slea.run import resolve_config
    config = {"pins": 11, "selector": "s", "tau_weak": .8, "protection_split": "half", "projection_mode": "nullspace", "source_language": "en", "value_mode": "uniform", "evaluation_neighborhood": "original", "neighbor_seed": 20260721, "context_seed": None}
    resolved = resolve_config(config, SimpleNamespace(arm="fused"))
    assert resolved == config
    resolved = resolve_config(config, SimpleNamespace(arm="fused", pins=20, protection_split="all"))
    assert resolved["pins"] == 20 and resolved["protection_split"] == "all"
    assert resolved["selector"] == "s"
    assert resolve_config({}, SimpleNamespace(arm="fused"))["pins"] == 0
    assert resolve_config({}, SimpleNamespace(arm="slim"))["pins"] == 32


def test_single_source_key_uses_frozen_keys_and_aligned_target(monkeypatch):
    entries, facts, keys, nb, matrices, hp, templates = inputs()
    hp.source_language = "zh"
    captured = {}

    def current(model, tok, requests, *args):
        captured["requests"] = requests
        return None

    def solve(model, tok, hparams, edit, targets, protection, *args):
        captured.update(edit=edit, targets=targets, protection=protection)
        return {}

    monkeypatch.setattr(memit_write, "make_cur_zs_fn", current)
    monkeypatch.setattr(memit_write, "execute_pairs_solve", solve)
    diagnostic = variants.apply_variant(None, None, entries, facts, keys, nb, matrices, hp, templates, None, "source_key", "cpu")
    assert diagnostic["source_language"] == "zh" and diagnostic["pins_per_fact"] == [0, 0]
    assert [request["lang"] for request in captured["requests"]] == ["zh", "zh"]
    for layer in hp.layers:
        torch.testing.assert_close(captured["edit"][layer], torch.stack([fact[layer][1] for fact in keys], dim=1))
        assert captured["protection"][layer].shape == (6, 0)
    torch.testing.assert_close(captured["targets"], torch.stack([fact["target_align"].float() for fact in facts], dim=1))
