import argparse
import contextlib
from datetime import datetime, timezone
import importlib.metadata
import io
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .artifacts import Cache, code_identity, digest_json, guard_write_path, identify_assets, load_paths, sha256_file, write_json
from .data import load_entries
from .prepared import PreparedInputs, successful_manifest
from .prompts import LANGUAGES
from .value_opt import compute_z_multilingual


def fit_anchor_values(model, tok, entries, facts, hparams, anchor, device):
    index = LANGUAGES.index(anchor)
    records = []
    for fi, entry in enumerate(entries):
        requests = {lang: {key: entry['eval'][lang][key] for key in ('prompt', 'subject', 'target_new')} for lang in LANGUAGES}
        suppress = contextlib.nullcontext() if fi == 0 else contextlib.redirect_stdout(io.StringIO())
        with suppress:
            target = compute_z_multilingual(model, tok, requests, hparams, hparams.layers[-1], None, anchor_lang=anchor).detach()
        hidden = facts[fi]['Vw']
        delta = (target.float() - hidden[index].to(device)).detach()
        records.append({'case_id': entry['case_id'], 'target_align': target.cpu(), 'delta': delta.cpu(), 'Vw': hidden})
        print(f'[anchor-{anchor}] {fi + 1}/{len(entries)}', flush=True)
    return records


def compare_anchors(original, swapped, anchor):
    if len(original) != len(swapped) or not original:
        raise ValueError('Anchor comparison requires matching nonempty fact sets')
    result = {'v_cos': [], 'v_rel': [], 'd_cos': [], 'd_rel': [],
              'z_rel': {lang: [] for lang in LANGUAGES}, 'anchor_hidden_cos': []}
    index = LANGUAGES.index(anchor)
    for first, second in zip(original, swapped):
        if first['case_id'] != second['case_id'] or not torch.equal(first['Vw'], second['Vw']):
            raise ValueError('Anchor fits must share the ordered facts and cached hidden states')
        ve, vz = first['target_align'].float(), second['target_align'].float()
        de, dz = first['delta'].float(), second['delta'].float()
        if not all(torch.isfinite(value).all() and value.norm() > 0 for value in (ve, vz, de, dz)):
            raise ValueError('Anchor geometry requires finite nonzero targets and offsets')
        result['v_cos'].append(float(F.cosine_similarity(ve.flatten(), vz.flatten(), dim=0)))
        result['v_rel'].append(float((vz - ve).norm() / ve.norm()))
        result['d_cos'].append(float(F.cosine_similarity(de.flatten(), dz.flatten(), dim=0)))
        result['d_rel'].append(float((dz - de).norm() / de.norm()))
        for li, lang in enumerate(LANGUAGES):
            ze = first['Vw'][li].float() + de
            zz = second['Vw'][li].float() + dz
            result['z_rel'][lang].append(float((zz - ze).norm() / ze.norm()))
        hidden = first['Vw'].float()
        result['anchor_hidden_cos'].append(float(F.cosine_similarity(hidden[0].flatten(), hidden[index].flatten(), dim=0)))
    summary = {key: {'mean': float(np.mean(result[key])), 'std': float(np.std(result[key]))}
               for key in ('v_cos', 'v_rel', 'd_cos', 'd_rel', 'anchor_hidden_cos')}
    summary['z_rel_per_lang'] = {lang: float(np.mean(values)) for lang, values in result['z_rel'].items()}
    return result, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--paths', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--anchor', choices=LANGUAGES, default='zh')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {'.', '..'}:
        parser.error('run-id must be one directory name')
    producer = successful_manifest(args.run)
    config = producer['config']
    if (config['model_id'] != 'Qwen/Qwen3-8B-Base' or config['layers'] != [7, 8, 9, 10, 11]
            or config.get('dataset_format', 'multi_counterfact') != 'multi_counterfact'
            or config.get('value_mode', 'uniform') != 'uniform' or config.get('delta_init_std', 0) != 0
            or config.get('languages', LANGUAGES) != LANGUAGES or config.get('value_languages', LANGUAGES) != LANGUAGES
            or config.get('context_seed') is not None):
        parser.error('Anchor fitting requires the original uniform five-language Qwen3-8B preparation')
    paths = load_paths(args.paths)
    for variable, child in {'HF_HOME': 'huggingface', 'TORCH_HOME': 'torch', 'TRITON_CACHE_DIR': 'triton',
                            'XDG_CACHE_HOME': 'xdg', 'CUDA_CACHE_PATH': 'cuda'}.items():
        os.environ[variable] = str(guard_write_path(paths['cache_root'] / child))
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    output = guard_write_path(paths['output_root'] / args.run_id)
    output.mkdir(exist_ok=False)
    manifest = {'run_id': args.run_id, 'status': 'running', 'mode': 'value_optimization_only',
                'result_origin': 'new_anchor_value_optimization', 'anchor_language': args.anchor,
                'config': config, 'code_sha256': code_identity(), 'started_utc': datetime.now(timezone.utc).isoformat(),
                'producer_run_id': producer['run_id'], 'producer_manifest_sha256': sha256_file(args.run / 'manifest.json'),
                'model_parameters_optimized': False, 'model_edit_applied': False, 'egl_evaluated': False,
                'environment': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'numpy')}}
    write_json(output / 'manifest.json', manifest)
    started = time.monotonic()
    prepared = cache = None
    try:
        entries = load_entries(paths['dataset'], config['n'], config['offset'])
        assets = identify_assets(paths, config)
        prepared = PreparedInputs(args.run, config, entries, assets, paths['cache_root'] / 'file_identities')
        facts = prepared.get('phase_a')
        if [fact['case_id'] for fact in facts] != producer['case_ids']:
            raise ValueError('Uniform value artifact fact order mismatch')
        manifest.update(assets=assets, case_ids=producer['case_ids'], n_fit=len(entries))
        identity = {'kind': 'anchor_value_fit', 'config': config, 'anchor_language': args.anchor,
                    'assets': assets, 'case_ids': producer['case_ids'], 'entries_sha256': digest_json(entries),
                    'uniform_phase_a_sha256': prepared.events[0]['sha256'], 'code_sha256': manifest['code_sha256'],
                    'environment': manifest['environment']}
        cache = Cache(paths['cache_root'] / 'artifacts', identity)
        from .pipeline import load_model
        torch.manual_seed(config['seed'])
        model, tok = load_model(paths['model'], args.device)
        manifest['gpu'] = torch.cuda.get_device_name(torch.device(args.device))
        manifest['attention_implementation'] = model.config._attn_implementation
        hparams = SimpleNamespace(**config, device=args.device)
        swapped = cache.get('anchor_phase_a', lambda: fit_anchor_values(model, tok, entries, facts, hparams, args.anchor, args.device))
        measurements, summary = compare_anchors(facts, swapped, args.anchor)
        write_json(output / 'analysis.json', {'result_origin': manifest['result_origin'], 'n': len(entries),
                   'anchor_language': args.anchor, 'case_ids': producer['case_ids'], 'measurements': measurements,
                   'summary': summary, 'input_artifacts': prepared.events, 'value_artifacts': cache.events,
                   'analysis_code_sha256': manifest['code_sha256'],
                   'protocol': 'five-language uniform NLL/KL; swapped norm penalty/clamp/returned target anchor; no edit or E/G/L'})
        manifest['analysis_sha256'] = sha256_file(output / 'analysis.json')
        manifest['status'] = 'completed'
        print(json.dumps(summary), flush=True)
    except BaseException as error:
        manifest['status'] = 'failed'
        manifest['error'] = {'type': type(error).__name__, 'message': str(error)}
        raise
    finally:
        manifest['seconds'] = time.monotonic() - started
        manifest['cache_events'] = ([] if prepared is None else prepared.events) + ([] if cache is None else cache.events)
        write_json(output / 'manifest.json', manifest)


if __name__ == '__main__':
    main()
