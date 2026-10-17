import copy
import json
import random
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from slea.artifacts import sha256_file
from slea.covariance import (SecondMoment, TokenizedDataset, collect_batch, corpus_files,
                             flatten_masked_batch, length_collation, main, prepare_documents,
                             read_selected_documents, restore_checkpoint, sample_indices,
                             save_checkpoint, save_moment)
from slea.pipeline import load_covariances
from slea.vendor.nethook import Trace


class Tokenizer:
    def encode(self, text, truncation, max_length):
        assert truncation
        return ([1] + [ord(char) % 13 + 2 for char in text])[:max_length]


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(112)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList()
        for _ in range(3):
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            layer.mlp.down_proj = torch.nn.Linear(4, 4, bias=False)
            layer.mlp.down_proj.weight.data.copy_(torch.randn(4, 4, generator=generator) / 4)
            self.model.layers.append(layer)
        self.config = SimpleNamespace(model_type='qwen3', num_hidden_layers=3, _attn_implementation='eager')
        self.finished = 0
        self.eval()
        self.requires_grad_(False)

    def forward(self, input_ids, attention_mask, position_ids):
        value = (input_ids.float() + position_ids.float()).unsqueeze(-1).expand(-1, -1, 4).contiguous()
        for layer in self.model.layers:
            value = layer.mlp.down_proj(value)
        self.finished += 1
        return value


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / 'corpus'
    root.mkdir()
    files = []
    expected = []
    for shard in range(2):
        rows = [{'id': str(shard * 110 + i), 'text': 'word' * (i % 7)} for i in range(110)]
        expected.extend(rows)
        file = root / f'train-{shard:03}.parquet'
        pq.write_table(pa.Table.from_pylist(rows), file, row_group_size=17)
        files.append({'path': file.name, 'sha256': sha256_file(file)})
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps({'repo_id': 'wikimedia/wikipedia', 'config': '20231101.en',
                                    'revision': 'a' * 40, 'num_examples': 220, 'files': files}))
    return manifest, expected


def test_sampling_is_full_python_shuffle_then_prefix():
    expected = list(range(301))
    random.Random(1).shuffle(expected)
    state = random.getstate()
    assert sample_indices(301, 200) == expected[:200]
    assert sample_indices(301, 5) == sample_indices(301, 200)[:5]
    assert state == random.getstate()
    for size in (0, -1, 302):
        with pytest.raises(ValueError):
            sample_indices(301, size)


def test_parquet_selection_preserves_source_order_and_shard_offsets(corpus, tmp_path):
    manifest, expected = corpus
    _, files = corpus_files(manifest, tmp_path / 'cache')
    indices = [211, 17, 3, 110, 109]
    documents = read_selected_documents(files, indices)
    assert documents == [{**expected[i], 'source_index': i} for i in indices]
    first, evidence = prepare_documents(manifest, 201, tmp_path / 'cache')
    second, reused = prepare_documents(manifest, 201, tmp_path / 'cache')
    assert first == second
    assert evidence['cache_event']['status'] == 'built' and reused['cache_event']['status'] == 'reused'
    assert [row['source_index'] for row in first] == sample_indices(220, 201)


@pytest.mark.parametrize('field', ['sha256', 'num_examples', 'order'])
def test_corpus_rejects_inconsistent_identity(corpus, tmp_path, field):
    path, _ = corpus
    record = json.loads(path.read_text())
    if field == 'sha256':
        record['files'][0]['sha256'] = '0' * 64
    elif field == 'num_examples':
        record['num_examples'] += 1
    else:
        record['files'].reverse()
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        corpus_files(path, tmp_path / 'cache')


def test_tokenization_padding_sorting_and_budget():
    dataset = TokenizedDataset([{'text': text} for text in ['x', 'abcdefgh', '', 'abc']], Tokenizer(), maxlen=7)
    items = [dataset[i] for i in range(4)]
    assert items[1]['input_ids'].tolist() == Tokenizer().encode('abcdefgh', True, 7)
    batches = length_collation(12)(items)
    assert [batch['input_ids'].shape for batch in batches] == [(1, 7), (3, 4)]
    assert batches[1]['attention_mask'].tolist() == [[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]]
    assert batches[1]['position_ids'].tolist() == [[0, 1, 2, 3], [0, 1, 0, 0], [0, 0, 0, 0]]
    assert batches[1]['input_ids'][1, 2:].tolist() == [0, 0]


def test_joint_layer_capture_matches_separate_original_stopped_forwards():
    model = Model()
    original = copy.deepcopy(model.state_dict())
    dataset = TokenizedDataset([{'text': text} for text in ['abcd', 'xy', '']], Tokenizer(), maxlen=8)
    names = ['model.layers.0.mlp.down_proj', 'model.layers.2.mlp.down_proj']
    simultaneous = {name: SecondMoment() for name in names}
    independent = {name: SecondMoment() for name in names}
    for batch in length_collation(10)([dataset[i] for i in range(3)]):
        collect_batch(model, batch, simultaneous, names)
        for name in names:
            with Trace(model, name, retain_input=True, retain_output=False, stop=True) as trace:
                model(**batch)
            values = flatten_masked_batch(trace.input, batch['attention_mask']).float()
            independent[name].add(values)
    for name in names:
        torch.testing.assert_close(simultaneous[name].mom2, independent[name].mom2, rtol=0, atol=0)
        assert simultaneous[name].count == independent[name].count == 9
    assert model.finished == 0
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)
    assert all(not layer.mlp.down_proj._forward_hooks for layer in model.model.layers)


def test_second_moment_save_and_existing_consumer_use_token_count(tmp_path):
    moment = SecondMoment()
    first = torch.tensor([[1., 2.], [3., 4.]])
    second = torch.tensor([[5., 7.]])
    moment.add(first)
    moment.add(second)
    expected = first.T @ first + second.T @ second
    assert moment.count == 3
    torch.testing.assert_close(moment.mom2, expected, rtol=0, atol=0)
    path = tmp_path / 'model.layers.7.mlp.down_proj_float32_mom2_2.npz'
    save_moment(path, moment, 2)
    loaded = load_covariances(tmp_path, SimpleNamespace(layers=[7], rewrite_module_tmp='model.layers.{}.mlp.down_proj', mom2_n_samples=2))
    torch.testing.assert_close(loaded['model.layers.7.mlp.down_proj'], expected / 3, rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        save_moment(path, moment, 2)
    with pytest.raises(ValueError):
        save_moment(tmp_path / 'empty.npz', SecondMoment(), 2)


def test_checkpoint_resume_preserves_float32_accumulation(tmp_path):
    first, rest = torch.randn(17, 4), torch.randn(23, 4)
    moment = SecondMoment()
    moment.add(first)
    checkpoint = tmp_path / 'checkpoint.pt'
    identity = {'source': 'test'}
    save_checkpoint(checkpoint, identity, 1, 1, 17, {'layer': moment})
    resumed = {'layer': SecondMoment()}
    assert restore_checkpoint(checkpoint, identity, resumed, 'cpu', 200) == (1, 1, 17)
    resumed['layer'].add(rest)
    moment.add(rest)
    torch.testing.assert_close(resumed['layer'].mom2, moment.mom2, rtol=0, atol=0)
    assert resumed['layer'].count == moment.count == 40
    with pytest.raises(ValueError, match='identity'):
        restore_checkpoint(checkpoint, {'source': 'other'}, resumed, 'cpu', 200)
    saved = torch.load(checkpoint, weights_only=True)
    saved['moments']['layer']['count'] = 0
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match='moment'):
        restore_checkpoint(checkpoint, identity, resumed, 'cpu', 200)


def test_cli_full_collection_and_resume_after_one_outer_group(corpus, tmp_path, monkeypatch):
    manifest_path, _ = corpus
    model_dir = tmp_path / 'model'
    model_dir.mkdir()
    monkeypatch.setattr('slea.covariance.load_model', lambda *args: (Model(), Tokenizer()))
    monkeypatch.setattr('slea.covariance.model_assets', lambda *args: {'model': 'hash'})
    output = tmp_path / 'new'
    args = ['covariance', '--model', str(model_dir), '--corpus-manifest', str(manifest_path),
            '--cache-root', str(tmp_path / 'cache'), '--layers', '0', '2', '--sample-size', '201', '--workers', '0', '--device', 'cpu']
    monkeypatch.setattr(sys, 'argv', args + ['--output', str(output)])
    main()
    full = json.loads((output / 'manifest.json').read_text())
    assert full['status'] == 'completed' and full['selected_document_count'] == 201
    documents, _ = prepare_documents(manifest_path, 201, tmp_path / 'cache')
    moments = {f'model.layers.{layer}.mlp.down_proj': SecondMoment() for layer in (0, 2)}
    dataset = TokenizedDataset(documents[:100], Tokenizer(), maxlen=4096)
    batches = length_collation(12288)([dataset[i] for i in range(100)])
    for batch in batches:
        collect_batch(Model(), batch, moments, list(moments))
    resumed = tmp_path / 'resumed'
    resumed.mkdir()
    previous = {**full, 'status': 'failed'}
    (resumed / 'manifest.json').write_text(json.dumps(previous))
    save_checkpoint(resumed / 'checkpoint.pt', full['identity'], 1, len(batches), next(iter(moments.values())).count, moments)
    monkeypatch.setattr(sys, 'argv', args + ['--output', str(resumed), '--resume'])
    main()
    after = json.loads((resumed / 'manifest.json').read_text())
    assert after['status'] == 'completed' and after['tokens'] == full['tokens']
    for item in full['outputs']:
        with np.load(output / item['filename']) as first, np.load(resumed / item['filename']) as second:
            np.testing.assert_array_equal(first['mom2.mom2'], second['mom2.mom2'])
    with pytest.raises(ValueError, match='completed'):
        main()


def test_output_cannot_overlap_source_corpus(corpus, tmp_path, monkeypatch):
    manifest_path, _ = corpus
    monkeypatch.setattr(sys, 'argv', ['covariance', '--model', str(tmp_path / 'model'), '--corpus-manifest', str(manifest_path),
                                    '--cache-root', str(tmp_path / 'cache'), '--layers', '0', '--output', str(manifest_path.parent / 'bad')])
    with pytest.raises(ValueError, match='overlaps'):
        main()
