from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slea.kl_capture import POSITIONS, capture_logprobs, compare_logprobs, neighbor_rows


class Batch(dict):
    def to(self, device):
        return Batch({key: value.to(device) for key, value in self.items()})


class LeftTokenizer:
    padding_side = 'left'

    def __call__(self, prompts, **kwargs):
        assert kwargs['add_special_tokens'] is False
        width = max(len(prompt) for prompt in prompts)
        ids = torch.zeros(len(prompts), width, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, prompt in enumerate(prompts):
            ids[i, -len(prompt):] = torch.arange(1, len(prompt) + 1)
            mask[i, -len(prompt):] = 1
        return Batch(input_ids=ids, attention_mask=mask)


class Model:
    config = SimpleNamespace(vocab_size=3)

    def __call__(self, input_ids, attention_mask):
        value = input_ids.float()
        return SimpleNamespace(logits=torch.stack((value, -value, value * 0), dim=-1))


def test_capture_records_both_indices_without_extra_forward_or_padding_fix(tmp_path):
    rows = [{'prompt': prompt} for prompt in ('a', 'abcd', 'ab')]
    record = capture_logprobs(Model(), LeftTokenizer(), rows, 'cpu', tmp_path / 'lp.npy', batch=2)
    saved = torch.from_numpy(np.load(record['path']))
    assert saved.shape == (3, 2, 3) and saved.dtype == torch.float32
    assert record['positions'][0] == {'length': 1, 'padded_width': 4, 'legacy_index': 0, 'true_index': 3, 'legacy_is_padding': True}
    expected_old = torch.log_softmax(torch.tensor([0., 0., 0.]), dim=0)
    expected_true = torch.log_softmax(torch.tensor([1., -1., 0.]), dim=0)
    torch.testing.assert_close(saved[0, 0], expected_old, atol=0, rtol=0)
    torch.testing.assert_close(saved[0, 1], expected_true, atol=0, rtol=0)
    assert torch.equal(saved[1, 0], saved[1, 1])
    assert torch.equal(saved[2, 0], saved[2, 1])
    assert record['positions'][2]['padded_width'] == 2
    with pytest.raises(FileExistsError):
        capture_logprobs(Model(), LeftTokenizer(), rows, 'cpu', tmp_path / 'lp.npy', batch=2)


def test_kl_per_prompt_arrays_match_full_float32_formula(tmp_path):
    generator = torch.Generator().manual_seed(194)
    pre = torch.randn(7, 2, 11, generator=generator).log_softmax(-1)
    post = torch.randn(7, 2, 11, generator=generator).log_softmax(-1)
    np.save(tmp_path / 'pre.npy', pre.numpy())
    np.save(tmp_path / 'post.npy', post.numpy())
    result = compare_logprobs(tmp_path / 'pre.npy', tmp_path / 'post.npy', batch=3)
    forward = (pre.exp() * (pre - post)).sum(-1)
    reverse = (post.exp() * (post - pre)).sum(-1)
    for i, name in enumerate(POSITIONS):
        np.testing.assert_allclose(result[name]['per_prompt_pre_post'], forward[:, i], atol=0, rtol=0)
        np.testing.assert_allclose(result[name]['per_prompt_post_pre'], reverse[:, i], atol=0, rtol=0)
        assert result[name]['KL_pre_post'] == float(forward[:, i].mean())
        assert result[name]['KL_post_pre'] == float(reverse[:, i].mean())
    same = compare_logprobs(tmp_path / 'pre.npy', tmp_path / 'pre.npy', batch=3)
    assert all(value['KL_pre_post'] == value['KL_post_pre'] == 0 for value in same.values())


def test_kl_rejects_silent_right_padding_and_shape_mismatch(tmp_path):
    tokenizer = LeftTokenizer()
    tokenizer.padding_side = 'right'
    with pytest.raises(ValueError, match='left padding'):
        capture_logprobs(Model(), tokenizer, [{'prompt': 'abc'}], 'cpu', tmp_path / 'lp.npy')
    np.save(tmp_path / 'pre.npy', np.zeros((3, 2, 4), dtype=np.float32))
    np.save(tmp_path / 'post.npy', np.zeros((3, 2, 5), dtype=np.float32))
    with pytest.raises(ValueError, match='identical'):
        compare_logprobs(tmp_path / 'pre.npy', tmp_path / 'post.npy')


def test_neighbor_distribution_order_is_fact_language_prompt():
    from slea.prompts import LANGUAGES
    entries = [{'case_id': cid, 'eval': {lang: {'locality_prompts': [f'{cid}-{lang}-0', f'{cid}-{lang}-1']} for lang in LANGUAGES}} for cid in (7, 3)]
    rows = neighbor_rows(entries)
    assert [row['case_id'] for row in rows] == [7] * 10 + [3] * 10
    assert [row['language'] for row in rows[:10]] == [lang for lang in LANGUAGES for _ in range(2)]
    assert rows[-1] == {'case_id': 3, 'language': 'de', 'prompt_index': 1, 'prompt': '3-de-1'}
