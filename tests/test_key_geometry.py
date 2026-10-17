import copy

import numpy as np
import pytest
import torch

from slea.key_geometry import PAIRS, analyze_keys, analyze_rank4
from slea.qp import combined_A, opt_key_of, optimal_key_stats


def inputs(n=8, width=32):
    generator = torch.Generator().manual_seed(492)
    layers = [7, 8, 9, 10, 11]
    keys = [{layer: torch.randn(5, width, generator=generator) for layer in layers} for _ in range(n)]
    matrices = {}
    for layer in layers:
        factor = torch.randn(width, width, generator=generator, dtype=torch.float64)
        matrices[layer] = (factor @ factor.T + torch.eye(width)) / 100
    return keys, matrices, layers


def test_key_geometry_matches_original_factwise_equations():
    keys, matrices, layers = inputs()
    before = copy.deepcopy(keys)
    result = analyze_keys(keys, matrices, layers)
    for fi, fact in enumerate(keys):
        cosine, firing = [], []
        for layer in layers:
            K, M = fact[layer].double(), matrices[layer]
            Kn = K / K.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            cos = Kn @ Kn.T
            cosine.append(np.mean([float(cos[i, j]) for i, j in PAIRS]))
            firing.append(optimal_key_stats((K @ M @ K.T).numpy())[0])
        assert result['cosine_per_fact'][fi] == pytest.approx(np.mean(cosine), abs=1e-12)
        np.testing.assert_allclose(result['single_layer_firing'][fi], firing, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(result['combined_firing'][fi], combined_A(firing), atol=1e-12, rtol=1e-12)
        for layer in layers:
            assert torch.equal(fact[layer], before[fi][layer])
    assert result['cosine']['std'] == pytest.approx(np.std(result['cosine_per_fact']))
    assert result['weak_fact_count'] == sum(value < 0.62 for value in result['amin_per_fact'])


def test_rank4_uses_global_centered_language_means_and_raw_key_residuals():
    keys, matrices, layers = inputs()
    result = analyze_rank4(keys, matrices, layers)
    original, residual = [], []
    for layer in layers:
        K = torch.stack([fact[layer].double() for fact in keys])
        means = K.mean(0)
        _, singular, vh = torch.linalg.svd(means - means.mean(0, keepdim=True), full_matrices=False)
        V = vh[:4].T
        recorded = result['per_layer'][str(layer)]
        np.testing.assert_allclose(recorded['pca_variance'], singular.square() / singular.square().sum())
        so, sr = [], []
        for fi, k in enumerate(K):
            projection = (k @ V) @ V.T
            kr = k - projection
            M = matrices[layer]
            ratio = ((kr @ M * kr).sum(1) / (k @ M * k).sum(1)).numpy()
            np.testing.assert_allclose(recorded['metric_energy_retained'][fi], ratio, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(recorded['energy_share'][fi], projection.square().sum(1) / k.square().sum(1))
            for natural, target in ((k, so), (kr, sr)):
                star = opt_key_of(natural, M)
                mk = M @ star
                target.append((natural @ mk / (1.0 + float(star @ mk))).numpy())
        np.testing.assert_allclose(recorded['qp_firing_original'], so, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(recorded['qp_firing_residual'], sr, atol=1e-12, rtol=1e-12)
        original.append(np.array(so))
        residual.append(np.array(sr))
    Ao = np.array([combined_A([s[fi] for s in original]) for fi in range(len(keys))])
    Ar = np.array([combined_A([s[fi] for s in residual]) for fi in range(len(keys))])
    np.testing.assert_allclose(result['combined_original'], Ao, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(result['combined_residual'], Ar, atol=1e-12, rtol=1e-12)
    assert result['summary']['residual_mean_min'] == pytest.approx(Ar.min(1).mean())


@pytest.mark.parametrize('invalid', ['empty', 'layers', 'shape', 'nan', 'zero'])
def test_key_geometry_rejects_invalid_cache_tensors(invalid):
    keys, matrices, layers = inputs()
    if invalid == 'empty':
        keys = []
    elif invalid == 'layers':
        layers = layers[:4]
    elif invalid == 'shape':
        matrices[7] = matrices[7][:-1]
    elif invalid == 'nan':
        keys[0][7][0, 0] = float('nan')
    else:
        keys[0][7][0].zero_()
    with pytest.raises(ValueError):
        analyze_keys(keys, matrices, layers)


def test_span_overlap_ignores_special_tokens_and_padding():
    from slea.key_geometry import span_to_tokens
    assert span_to_tokens([(0, 0), (0, 3), (3, 6), (6, 8), (0, 0)], [1, 1, 1, 1, 0], (3, 7)) == [2, 3]


class CharacterTokenizer:
    padding_side = 'right'

    def __call__(self, prompts, **kwargs):
        width = max(len(prompt) for prompt in prompts) + 1
        ids = torch.zeros(len(prompts), width, dtype=torch.long)
        mask = torch.zeros_like(ids)
        offsets = torch.zeros(len(prompts), width, 2, dtype=torch.long)
        for i, prompt in enumerate(prompts):
            mask[i, :len(prompt) + 1] = 1
            for j in range(len(prompt)):
                offsets[i, j + 1] = torch.tensor([j, j + 1])
        return {'input_ids': ids, 'attention_mask': mask, 'offset_mapping': offsets}


def token_inputs():
    from slea.prompts import LANGUAGES
    keys, matrices, layers = inputs(n=3)
    entries = [{'case_id': fi, 'eval': {lang: {'locality_prompts': ['in Paris'] * 10} for lang in LANGUAGES}} for fi in range(3)]
    tokenizer = CharacterTokenizer()
    generator = torch.Generator().manual_seed(19)
    neighbors = [{'lens': torch.full((50,), 9), 'keys': {layer: torch.randn(50, 9, 32, generator=generator).half() for layer in layers}} for _ in entries]
    return entries, keys, neighbors, matrices, layers, tokenizer


def test_token_diagnostics_preserve_signed_last_and_absolute_subject_protocols():
    from slea.key_geometry import analyze_token_firing
    entries, keys, neighbors, matrices, layers, tokenizer = token_inputs()
    result = analyze_token_firing(entries, keys, neighbors, matrices, layers, tokenizer)
    assert result['span_matches']['en'] == [12, 12]
    assert result['span_matches']['zh'] == [0, 12]
    assert result['subject_summary']['7']['valid_fact_language_groups'] == 9
    fi, layer = 1, 7
    K, M = keys[fi][layer].double(), matrices[layer]
    star = opt_key_of(K, M)
    mk = M @ star
    denominator = 1.0 + float(star @ mk)
    selected = result['metadata'][fi]['en'][0]
    span_values = (neighbors[fi]['keys'][layer][0, selected['token_indices']].double() @ mk).abs() / denominator
    record = result['subject_per_fact'][str(fi)]['en'][str(layer)][0]
    assert record['subject_max'] == round(float(span_values.max()), 4)
    last_rows = [li * 10 + slot for li in range(5) for slot in range(5)]
    last = neighbors[fi]['keys'][layer][last_rows, 8].double()
    expected = float((last @ mk / denominator).mean())
    assert result['last_token_signed_per_fact_layer']['opt']['nb_own'][fi] == pytest.approx(expected, abs=1e-12)
    assert result['last_token_signed_summary']['opt']['nb_own'] == pytest.approx(np.mean(result['last_token_signed_per_fact_layer']['opt']['nb_own']))


def test_neighbor_retokenization_must_match_cache_lengths():
    from slea.key_geometry import neighbor_token_metadata
    entries, _, neighbors, _, _, tokenizer = token_inputs()
    neighbors[0]['lens'][0] -= 1
    with pytest.raises(ValueError, match='lengths'):
        neighbor_token_metadata(entries, neighbors, tokenizer)


def test_qp_mean_geometry_matches_original_difference_and_projection():
    from slea.key_geometry import analyze_qp_mean, qp_mean_cosine
    keys, matrices, layers = inputs()
    result = analyze_qp_mean(keys, matrices, layers)
    for layer in layers:
        Kall = torch.stack([fact[layer].double() for fact in keys])
        M = matrices[layer]
        D = (Kall - Kall.mean(1, keepdim=True)).reshape(-1, Kall.shape[-1])
        _, singular, vh = torch.linalg.svd(D, full_matrices=False)
        row = result['per_layer'][str(layer)]
        np.testing.assert_allclose(row['svd_var_ratio_top64'], (singular.square() / singular.square().sum()).tolist()[:64])
        for fi, K in enumerate(Kall):
            qp = opt_key_of(K, M)
            mean = K.mean(0)
            mean /= torch.sqrt(mean @ M @ mean)
            difference = qp - mean
            sq, sm = (qp @ M @ K.T).numpy(), (mean @ M @ K.T).numpy()
            worst = int(np.argmin(sm))
            assert row['cos_qp_mean'][fi] == pytest.approx(qp_mean_cosine(qp, mean), abs=1e-12)
            assert row['worst_lang'][fi] == worst
            assert row['cos_d_worst'][fi] == pytest.approx(qp_mean_cosine(difference, K[worst] - mean), abs=1e-12)
            np.testing.assert_allclose(row['s_qp'][fi], sq, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(row['s_mean'][fi], sm, atol=1e-12, rtol=1e-12)
            coeff = vh @ difference
            for rank in result['ranks']:
                expected = float(coeff[:rank] @ coeff[:rank] / (difference @ difference))
                assert row['svd_explained'][str(rank)][fi] == pytest.approx(expected, abs=1e-12)
            if layer == 11:
                assert row['exp2']['qp_pull']['en'][fi] == pytest.approx(qp_mean_cosine(qp, K[0]) - qp_mean_cosine(mean, K[0]), abs=1e-12)
    assert result['summary']['11']['cos_qp_mean']['std'] == pytest.approx(np.std(result['per_layer']['11']['cos_qp_mean']))
