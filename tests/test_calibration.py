import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from slea.calibration import CONSTRUCTIONS, calibrate, joint_firing, prediction_keys, single_firing
from slea.qp import maxmin_weights, optimal_key_stats


def test_joint_woodbury_matches_full_dense_solve():
    generator = torch.Generator().manual_seed(711)
    natural = torch.randn(6, 5, 20, generator=generator, dtype=torch.float64)
    shared = torch.randn(6, 20, generator=generator, dtype=torch.float64)
    factor = torch.randn(20, 20, generator=generator, dtype=torch.float64)
    matrix = factor @ factor.T + torch.eye(20)
    full = shared @ torch.linalg.solve(torch.linalg.inv(matrix) + shared.T @ shared, natural.reshape(30, 20).T)
    expected = np.stack([[float(full[i, i * 5 + li]) for li in range(5)] for i in range(6)])
    np.testing.assert_allclose(joint_firing(natural, shared, matrix), expected, atol=1e-11, rtol=1e-11)


def test_predictor_definitions_preserve_norm_matched_mean_and_200_iterations():
    generator = torch.Generator().manual_seed(238)
    natural = torch.randn(4, 5, 16, generator=generator, dtype=torch.float64)
    factor = torch.randn(16, 16, generator=generator, dtype=torch.float64)
    matrix = factor @ factor.T + torch.eye(16)
    keys, opt_fire, ratios, coefs = prediction_keys(natural, matrix)
    for fi, K in enumerate(natural):
        gram = (K @ matrix @ K.T).numpy()
        mean = K.mean(0)
        mean = mean * K.norm(dim=-1).mean() / mean.norm()
        torch.testing.assert_close(keys['mean'][fi], mean, atol=1e-12, rtol=1e-12)
        w = maxmin_weights(gram)
        maximum = torch.tensor(w) @ (K @ matrix)
        maximum = maximum * K.norm(dim=-1).mean() / maximum.norm()
        torch.testing.assert_close(keys['maxmin'][fi], maximum, atol=1e-12, rtol=1e-12)
        expected_s, c, norm = optimal_key_stats(gram)
        np.testing.assert_allclose(opt_fire[fi], expected_s, atol=1e-12, rtol=1e-12)
        star = torch.tensor(c) @ K / np.sqrt(norm)
        assert ratios[fi] == pytest.approx(float(star.norm() / K.norm(dim=-1).mean()))
        np.testing.assert_allclose(coefs[fi], c / np.abs(c).sum(), atol=1e-12, rtol=1e-12)
    actual = single_firing(natural, keys['en'], matrix)
    for fi in range(4):
        star = natural[fi, 0]
        expected = (star @ matrix @ natural[fi].T) / (1 + star @ matrix @ star)
        np.testing.assert_allclose(actual[fi], expected, atol=1e-12, rtol=1e-12)


def test_logistic_and_loco_use_only_three_realized_constructions():
    rng = np.random.default_rng(438)
    constructions = {}
    for name in CONSTRUCTIONS:
        A = rng.uniform(.1, .95, (15, 5))
        y = (rng.uniform(size=A.shape) < 1 / (1 + np.exp(-(3 * A - 1)))).astype(float)
        constructions[name] = (A, y)
    result = calibrate(constructions)
    assert result['n_pairs'] == 225
    assert set(result['pairs']) == set(CONSTRUCTIONS)
    for held in CONSTRUCTIONS:
        train = [name for name in CONSTRUCTIONS if name != held]
        X = np.concatenate([constructions[name][0].reshape(-1) for name in train])
        y = np.concatenate([constructions[name][1].reshape(-1) for name in train])
        def nll(th):
            z = np.clip(th[0] * X + th[1], -30, 30)
            p = 1 / (1 + np.exp(-z))
            return -(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)).sum()
        fitted = minimize(nll, x0=np.array([8., -4.]), method='Nelder-Mead')
        recorded = result['leave_one_construction_out'][held]
        assert [recorded['fit']['a'], recorded['fit']['b']] == fitted.x.tolist()
        predicted = float((1 / (1 + np.exp(-(fitted.x[0] * constructions[held][0] + fitted.x[1])))).mean())
        assert recorded['predicted_mean'] == predicted
        assert recorded['realized_mean'] == float(constructions[held][1].mean())
        assert recorded['absolute_error'] == abs(recorded['predicted_mean'] - recorded['realized_mean'])
