from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slea.artifacts import Cache, load_paths
from slea.data import align_rows, neighborhood_audit, BLOCK_ORDER
from slea.firing import select_fire_positions
from slea.memit_write import execute_pairs_solve
from slea.pipeline import aggregate
from slea.qp import optimal_key_stats, opt_key_of, qp_min_bQb
from slea.vendor import nethook


def test_qp_kkt_and_unit_metric_norm():
    rng = np.random.default_rng(31)
    for _ in range(20):
        raw = rng.normal(size=(5, 5))
        gram = raw @ raw.T + np.eye(5)
        inverse = np.linalg.inv(gram)
        q, b = qp_min_bQb(inverse)
        assert np.isfinite(q)
        assert np.min(b) >= 1 - 1e-9
        gradient = inverse @ b
        assert np.min(gradient) >= -1e-7
        np.testing.assert_allclose((b - 1) * gradient, 0, atol=1e-8, rtol=0)
        _, c, norm = optimal_key_stats(gram)
        np.testing.assert_allclose(norm, 1, atol=1e-10, rtol=0)
        np.testing.assert_allclose(c @ gram @ c, 1, atol=1e-10, rtol=0)
    keys = torch.tensor(rng.normal(size=(5, 12)), dtype=torch.float64)
    metric = torch.eye(12, dtype=torch.float64)
    shared = opt_key_of(keys, metric)
    torch.testing.assert_close(shared @ metric @ shared, torch.tensor(1., dtype=torch.float64), atol=1e-10, rtol=0)


def test_firing_union_cap_and_fallback():
    keys = torch.tensor([[[.01], [.9], [.6], [100.]], [[.01], [.02], [.03], [.04]]])
    nb = {"keys": {7: keys, 8: keys.flip(0)}, "lens": torch.tensor([3, 4])}
    chosen = select_fire_positions(nb, {7: torch.ones(1), 8: torch.ones(1)},
                                  {7: torch.eye(1, dtype=torch.float64), 8: torch.eye(1, dtype=torch.float64)}, [7, 8], "cpu", tau=.05, cap=2)
    assert all(t < nb["lens"][p] for p, t in chosen)
    assert all(sum(p == i for p, _ in chosen) == 2 for i in range(2))
    chosen = select_fire_positions(nb, {7: torch.ones(1)}, {7: torch.eye(1, dtype=torch.float64)}, [7], "cpu", tau=200, cap=8)
    assert chosen == [(0, 1), (1, 3)]


def test_joint_solve_zero_residual_and_weight_restore():
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(3, 2, bias=False, dtype=torch.float64)
    original = model.proj.weight.detach().clone()
    config = SimpleNamespace(rewrite_module_tmp="proj", device="cpu", mom2_update_weight=2.,
                             covariances={"proj": torch.eye(3, dtype=torch.float64)})
    edit = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)
    protected = torch.tensor([[0.], [0.], [1.]], dtype=torch.float64)
    target = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64)
    deltas = execute_pairs_solve(model, None, config, {7: edit}, target, {7: protected}, [7],
                                lambda layer: torch.zeros_like(target))
    torch.testing.assert_close(model.proj.weight, original, atol=0, rtol=0)
    adj, residual = deltas["proj.weight"]
    torch.testing.assert_close(residual[:, -1], torch.zeros(2, dtype=torch.float64), atol=0, rtol=0)
    combined = torch.cat([edit, protected], dim=1)
    expected = torch.cat([target, torch.zeros(2, 1)], dim=1) @ torch.linalg.solve(
        2 * torch.eye(3, dtype=torch.float64) + combined @ combined.T, combined).T
    torch.testing.assert_close(residual @ adj.T, expected, atol=1e-12, rtol=1e-12)


def test_hooks_capture_kwargs_and_preserve_gradient():
    class Block(torch.nn.Module):
        def forward(self, *, hidden_states):
            return hidden_states * 2
    block = Block()
    value = torch.tensor([1., 2.], requires_grad=True)
    with nethook.Trace(block, retain_input=True, edit_output=lambda output: output + 1) as trace:
        result = block(hidden_states=value)
    assert trace.input is value
    result.sum().backward()
    torch.testing.assert_close(value.grad, torch.tensor([2., 2.]))
    assert not block._forward_hooks
    for original in (value, (value, "cache"), [value, "cache"]):
        replaced = nethook.replace_hidden_state(original, value + 1)
        torch.testing.assert_close(nethook.get_hidden_state(replaced), value + 1)


def test_cache_identity_and_safe_load(tmp_path):
    identity = {"case_ids": [4, 9], "lambda": 15000}
    cache = Cache(tmp_path, identity)
    original = cache.get("phase_a", lambda: torch.tensor([1., 2.]))
    loaded = cache.get("phase_a", lambda: pytest.fail("builder must not run"))
    torch.testing.assert_close(original, loaded)
    changed = Cache(tmp_path, {**identity, "lambda": 30000})
    assert changed.directory != cache.directory
    torch.save({"identity": {"case_ids": [9, 4]}, "value": original}, cache.directory / "phase_a.pt")
    with pytest.raises(ValueError, match="identity"):
        cache.get("phase_a", lambda: None)


def test_alignment_applies_offset_once():
    rows = []
    for lang in BLOCK_ORDER:
        for cid in [19, 3, 11]:
            rows.append({"case_id": cid, "requested_rewrite": {
                "prompt": "{} asks", "subject": f"subject-{lang}-{cid}",
                "target_new": {"str": "new"}, "target_true": {"str": "old"}},
                "paraphrase_prompts": ["{} rephrase", "{} again"],
                "neighborhood_prompts": [f"neighbor-{i % 5}" for i in range(10)]})
    chosen = align_rows(rows, 2, 1)
    assert [e["case_id"] for e in chosen] == [3, 11]
    assert [e["case_id"] for e in align_rows(rows, None)] == [19, 3, 11]
    assert align_rows(rows, None, 1) == chosen
    assert chosen[0]["eval"]["ja"]["subject"] == "subject-ja-3"
    assert neighborhood_audit(chosen)["positional_half_groups_with_text_overlap"] == 10
    with pytest.raises(ValueError):
        align_rows(rows, 5, 1)


def test_aggregate_uses_equal_facts_and_languages():
    entries = [{"lang_results": {lang: {"efficacy": float(i), "generality": .5, "locality": .3}
                                  for lang in BLOCK_ORDER}} for i in [0, 1]]
    assert aggregate(entries)["mean"]["efficacy"] == .5


def test_external_outputs_reject_source_overlap(tmp_path):
    import yaml
    for name in ["model", "dataset", "covariance_dir"]:
        (tmp_path / name).mkdir()
    config = {key: str(tmp_path / key) for key in ["model", "dataset", "covariance_dir", "cache_root", "output_root"]}
    config["read_only_roots"] = [str(tmp_path / "model")]
    path = tmp_path / "paths.yaml"
    path.write_text(yaml.safe_dump(config))
    assert load_paths(path)["model"] == tmp_path / "model"
    config["cache_root"] = str(tmp_path / "model" / "cache")
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="overlaps"):
        load_paths(path)
