import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .artifacts import code_identity, digest_json, guard_write_path, load_paths, sha256_file, write_json
from .prompts import LANGUAGES


POSITIONS = ('legacy_length_minus_one', 'true_last_column_same_legacy_edit')


def neighbor_rows(entries):
    return [{'case_id': entry['case_id'], 'language': lang, 'prompt_index': pi, 'prompt': prompt}
            for entry in entries for lang in LANGUAGES
            for pi, prompt in enumerate(entry['eval'][lang]['locality_prompts'])]


@torch.no_grad()
def capture_logprobs(model, tok, rows, device, destination, batch=25):
    if tok.padding_side != 'left':
        raise ValueError('This labeled historical KL diagnostic requires left padding')
    destination = guard_write_path(destination)
    temporary = guard_write_path(destination.with_name(destination.name + '.tmp'))
    if destination.exists() or temporary.exists():
        raise FileExistsError(destination)
    shape = (len(rows), 2, model.config.vocab_size)
    saved = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32, shape=shape)
    positions = []
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        encoded = tok([row['prompt'] for row in chunk], return_tensors='pt', padding=True, add_special_tokens=False).to(device)
        logits = model(**encoded).logits
        lengths = encoded['attention_mask'].sum(1)
        if (lengths < 1).any():
            raise ValueError('KL prompts must contain at least one token')
        old_indices = lengths - 1
        row_indices = torch.arange(len(chunk), device=logits.device)
        selected = torch.stack((logits[row_indices, old_indices], logits[:, -1]), dim=1)
        logprobs = F.log_softmax(selected.float(), dim=-1)
        if not torch.isfinite(logprobs).all():
            raise ValueError('Nonfinite neighborhood log probabilities')
        saved[start:start + len(chunk)] = logprobs.cpu().numpy()
        width = int(encoded['input_ids'].shape[1])
        for i, length in enumerate(lengths.tolist()):
            positions.append({'length': length, 'padded_width': width, 'legacy_index': length - 1,
                              'true_index': width - 1,
                              'legacy_is_padding': not bool(encoded['attention_mask'][i, length - 1])})
        if start % 1000 == 0:
            print(f'[kl-distributions] {destination.stem} {start + len(chunk)}/{len(rows)}', flush=True)
    saved.flush()
    del saved
    temporary.replace(destination)
    return {'path': str(destination), 'sha256': sha256_file(destination), 'shape': list(shape), 'dtype': 'float32',
            'positions': positions}


def compare_logprobs(pre_path, post_path, batch=25):
    pre = np.load(pre_path, mmap_mode='r', allow_pickle=False)
    post = np.load(post_path, mmap_mode='r', allow_pickle=False)
    if pre.shape != post.shape or pre.ndim != 3 or pre.shape[1] != 2:
        raise ValueError('KL distributions must cover identical prompt/position/vocabulary dimensions')
    forward, reverse = [], []
    for start in range(0, len(pre), batch):
        first = torch.from_numpy(np.array(pre[start:start + batch]))
        second = torch.from_numpy(np.array(post[start:start + batch]))
        forward.append((first.exp() * (first - second)).sum(-1))
        reverse.append((second.exp() * (second - first)).sum(-1))
    forward, reverse = torch.cat(forward), torch.cat(reverse)
    return {position: {'KL_pre_post': float(forward[:, i].mean()), 'KL_post_pre': float(reverse[:, i].mean()),
                       'per_prompt_pre_post': forward[:, i].tolist(), 'per_prompt_post_pre': reverse[:, i].tolist()}
            for i, position in enumerate(POSITIONS)}


def current_subject_positions(tok, requests):
    from .vendor.repr_tools import get_words_idxs_in_templates
    records = []
    for start in range(0, len(requests), 25):
        chunk = requests[start:start + 25]
        templates = [request['prompt'] for request in chunk]
        subjects = [request['subject'] for request in chunk]
        indices = get_words_idxs_in_templates(tok, templates, subjects, 'last')
        encoded = tok([prompt.format(subject) for prompt, subject in zip(templates, subjects)], padding=True, return_tensors='pt')
        width = int(encoded['input_ids'].shape[1])
        for index, mask in zip(indices, encoded['attention_mask']):
            padding = width - int(mask.sum())
            records.append({'legacy_indices': index, 'left_padding': padding,
                            'subject_aligned_indices': [value + padding for value in index]})
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--paths', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {'.', '..'}:
        parser.error('run-id must be one directory name')
    paths = load_paths(args.paths)
    for variable, child in {'HF_HOME': 'huggingface', 'TORCH_HOME': 'torch', 'TRITON_CACHE_DIR': 'triton',
                            'XDG_CACHE_HOME': 'xdg', 'CUDA_CACHE_PATH': 'cuda'}.items():
        os.environ[variable] = str(guard_write_path(paths['cache_root'] / child))
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from . import memit_write, pipeline
    from .firing import select_fire_positions
    from .key_geometry import load_analysis_inputs
    from .qp import opt_key_of
    from .requests import make_easyedit_req
    producer, entries, values, events = load_analysis_inputs(args.run, paths, ('phase_a', 'keys', 'neighbors', 'inverse_metrics'))
    config = producer['config']
    if (producer['arm'] != 'slea' or config['model_id'] != 'Qwen/Qwen3-8B-Base' or config['layers'] != [7, 8, 9, 10, 11]
            or config.get('value_mode', 'uniform') != 'uniform' or config.get('context_seed') is not None
            or config.get('value_languages', LANGUAGES) != LANGUAGES or config.get('protection_split', 'all') != 'all'
            or config.get('evaluation_neighborhood', 'original') != 'original'
            or config['mom2_update_weight'] != 15000 or config['alpha'] != 1 or config['tau'] != .05 or config['cap'] != 8):
        parser.error('KL capture requires the original uniform-value Qwen3-8B SLEA inputs')
    if any(len(entry['eval'][lang]['locality_prompts']) != 10 for entry in entries for lang in LANGUAGES):
        parser.error('Historical KL capture requires ten original neighbors per language')
    output = guard_write_path(paths['output_root'] / args.run_id)
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    manifest = {'run_id': args.run_id, 'status': 'running', 'mode': 'kl_distribution_capture',
                'result_origin': 'new_kl_distributions_under_labeled_legacy_edit_protocol', 'config': config,
                'assets': producer['assets'], 'case_ids': producer['case_ids'], 'code_sha256': code_identity(),
                'started_utc': datetime.now(timezone.utc).isoformat(), 'input_artifacts': events,
                'producer_manifest_sha256': sha256_file(args.run / 'manifest.json'), 'egl_evaluated': False,
                'edit_protocol': 'frozen_keys_bare_current_prompts_left_padding_unshifted_subject_indices',
                'distribution_positions': POSITIONS, 'not_headline_dynamic_baselines': True,
                'environment': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'numpy')},
                'torch_cuda': torch.version.cuda}
    write_json(output / 'manifest.json', manifest)
    model = clean = None
    try:
        torch.manual_seed(config['seed'])
        model, tok = pipeline.load_model(paths['model'], args.device)
        tok.padding_side = 'left'
        manifest['gpu'] = torch.cuda.get_device_name(torch.device(args.device))
        manifest['attention_implementation'] = model.config._attn_implementation
        layers, n = config['layers'], len(entries)
        hparams = SimpleNamespace(**config, device=args.device)
        hparams.covariances = pipeline.load_covariances(paths['covariance_dir'], hparams)
        matrices = {layer: values['inverse_metrics'][layer].to(args.device) for layer in layers}
        facts, keys, neighbors = values['phase_a'], values['keys'], values['neighbors']
        stars = [{layer: opt_key_of(fact[layer].to(args.device).double(), matrices[layer]).cpu() for layer in layers} for fact in keys]
        en_requests = [make_easyedit_req('en', entry['edit']) for entry in entries]
        pl_requests = [make_easyedit_req(lang, entry['eval'][lang]) for entry in entries for lang in LANGUAGES]
        write_json(output / 'current_subject_positions.json', {
            'en': current_subject_positions(tok, en_requests), 'pl': current_subject_positions(tok, pl_requests),
            'applied_policy': 'legacy_indices_without_left_padding_shift'})
        aligned = torch.stack([fact['target_align'].to(args.device).float() for fact in facts], dim=1)
        perlang = torch.stack([(fact['Vw'][li].float() + fact['delta'].float()).to(args.device) for fact in facts for li in range(5)], dim=1)
        edit_keys = {
            'en_frozen': {layer: torch.stack([fact[layer][0] for fact in keys], dim=1).float() for layer in layers},
            'pl_frozen': {layer: torch.stack([fact[layer][li] for fact in keys for li in range(5)], dim=1).float() for layer in layers},
            'slea_frozen': {layer: torch.stack([star[layer] for star in stars], dim=1).float() for layer in layers}}
        positions = [select_fire_positions(nb, star, matrices, layers, args.device, config['tau'], config['cap']) for nb, star in zip(neighbors, stars)]
        write_json(output / 'protection.json', {'case_ids': producer['case_ids'], 'positions': positions})
        protection = {layer: torch.cat([torch.stack([nb['keys'][layer].float()[p, t] for p, t in pos])
                                       for nb, pos in zip(neighbors, positions)]).T for layer in layers}
        empty = {layer: torch.zeros(edit_keys['slea_frozen'][layer].shape[0], 0) for layer in layers}
        rows = neighbor_rows(entries)
        write_json(output / 'prompts.json', rows)
        manifest['prompt_sha256'] = digest_json(rows)
        manifest['n_prompts'] = len(rows)
        pre = capture_logprobs(model, tok, rows, args.device, output / 'pre.npy')
        manifest['distributions'] = {'pre': {k: v for k, v in pre.items() if k != 'positions'}}
        write_json(output / 'distribution_positions.json', pre['positions'])
        clean = memit_write.snapshot_weights(model, hparams)
        measured = {}
        for arm in ('en_frozen', 'pl_frozen', 'slea_frozen'):
            target = perlang if arm == 'pl_frozen' else aligned
            requests = pl_requests if arm == 'pl_frozen' else en_requests
            current = memit_write.make_cur_zs_fn(model, tok, requests, hparams, layers, args.device)
            preserved = protection if arm == 'slea_frozen' else empty
            try:
                deltas = memit_write.execute_pairs_solve(model, tok, hparams, edit_keys[arm], target,
                    {layer: matrix.to(args.device) for layer, matrix in preserved.items()}, layers, current)
                pipeline.apply_deltas(model, deltas, args.device)
                del deltas
                post = capture_logprobs(model, tok, rows, args.device, output / (arm + '.npy'))
                if post['positions'] != pre['positions']:
                    raise ValueError('Pre/post distribution token positions changed')
                measured[arm] = compare_logprobs(pre['path'], post['path'])
                manifest['distributions'][arm] = {k: v for k, v in post.items() if k != 'positions'}
            finally:
                pipeline.restore_and_verify(model, clean)
            print(json.dumps({'arm': arm, 'kl': {position: {k: v for k, v in record.items() if not k.startswith('per_prompt')}
                                                       for position, record in measured[arm].items()}}), flush=True)
        write_json(output / 'analysis.json', {'result_origin': manifest['result_origin'], 'n': n, 'n_prompts': len(rows),
                   'arms': measured, 'positions': POSITIONS, 'prompt_sha256': manifest['prompt_sha256'],
                   'legacy_distribution_misindexed_count': sum(row['legacy_index'] != row['true_index'] for row in pre['positions']),
                   'legacy_distribution_padding_count': sum(row['legacy_is_padding'] for row in pre['positions']),
                   'limitations': ['True-column scores use the same legacy frozen-key, left-padded edit states, not headline dynamic baseline states.',
                                   'No ordinary efficacy, generality or string-locality evaluation was repeated.']})
        manifest['analysis_sha256'] = sha256_file(output / 'analysis.json')
        manifest['status'] = 'completed'
    except BaseException as error:
        manifest['status'] = 'failed'
        manifest['error'] = {'type': type(error).__name__, 'message': str(error)}
        raise
    finally:
        try:
            if clean is not None:
                pipeline.restore_and_verify(model, clean)
                manifest['weights_restored'] = True
        except Exception as error:
            manifest['weights_restored'] = False
            manifest['status'] = 'failed'
            manifest['restore_error'] = str(error)
            raise
        finally:
            manifest['seconds'] = time.monotonic() - started
            write_json(output / 'manifest.json', manifest)


if __name__ == '__main__':
    main()
