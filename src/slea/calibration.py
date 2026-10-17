import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from .artifacts import code_identity, guard_write_path, load_paths, sha256_file
from .key_geometry import key_grams, load_analysis_inputs
from .prepared import check_config
from .prompts import LANGUAGES
from .qp import combined_A, maxmin_weights, optimal_key_stats
from .report import load_run


CONSTRUCTIONS = ('en', 'mean', 'maxmin')


def joint_firing(natural, shared, matrix):
    n = len(natural)
    B = shared.double() @ matrix
    P = B @ natural.reshape(n * 5, -1).T
    Q = B @ shared.double().T
    full = P - Q @ torch.linalg.solve(torch.eye(n, dtype=torch.float64) + Q, P)
    indices = torch.arange(n)
    return full.reshape(n, n, 5)[indices, indices].numpy()


def prediction_keys(natural, matrix):
    grams = key_grams(natural, matrix).numpy()
    means = natural.mean(1)
    means *= (natural.norm(dim=-1).mean(1) / means.norm(dim=-1)).unsqueeze(1)
    maxmin, optimal, firing, coefficients, ratios = [], [], [], [], []
    metric_keys = (natural.reshape(-1, natural.shape[-1]) @ matrix).reshape(natural.shape)
    for fi, K in enumerate(natural):
        weights = maxmin_weights(grams[fi])
        key = torch.tensor(weights, dtype=torch.float64) @ metric_keys[fi]
        key *= K.norm(dim=-1).mean() / key.norm()
        maxmin.append(key)
        s, c, norm = optimal_key_stats(grams[fi])
        key = torch.tensor(c, dtype=torch.float64) @ K / np.sqrt(norm)
        optimal.append(key)
        firing.append(s)
        coefficients.append(c / np.abs(c).sum())
        ratios.append(float(key.norm() / K.norm(dim=-1).mean()))
    return {'en': natural[:, 0], 'mean': means, 'maxmin': torch.stack(maxmin), 'opt': torch.stack(optimal)}, np.array(firing), ratios, coefficients


def single_firing(natural, shared, matrix):
    metric = shared @ matrix
    return ((natural * metric.unsqueeze(1)).sum(2) / (1.0 + (shared * metric).sum(1)).unsqueeze(1)).numpy()


def combine_layers(layers):
    return np.array([combined_A([layer[fi] for layer in layers]) for fi in range(len(layers[0]))])


def fit_logistic(X, y):
    def nll(th):
        a, b = th
        z = np.clip(a * X + b, -30, 30)
        p = 1 / (1 + np.exp(-z))
        return -(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)).sum()
    result = minimize(nll, x0=np.array([8.0, -4.0]), method='Nelder-Mead')
    return {'a': float(result.x[0]), 'b': float(result.x[1]), 'converged': bool(result.success),
            'message': str(result.message), 'nfev': int(result.nfev), 'nll': float(result.fun)}


def probabilities(A, fit):
    return 1 / (1 + np.exp(-(fit['a'] * A + fit['b'])))


def calibrate(constructions):
    X = np.concatenate([constructions[name][0].reshape(-1) for name in CONSTRUCTIONS])
    y = np.concatenate([constructions[name][1].reshape(-1) for name in CONSTRUCTIONS])
    fit = fit_logistic(X, y)
    fitted, held_out = {}, {}
    for held in CONSTRUCTIONS:
        A, outcomes = constructions[held]
        fitted[held] = {'predicted_mean': float(probabilities(A, fit).mean()), 'realized_mean': float(outcomes.mean())}
        train = [name for name in CONSTRUCTIONS if name != held]
        held_fit = fit_logistic(np.concatenate([constructions[name][0].reshape(-1) for name in train]),
                                np.concatenate([constructions[name][1].reshape(-1) for name in train]))
        predicted = float(probabilities(A, held_fit).mean())
        realized = float(outcomes.mean())
        held_out[held] = {'fit': held_fit, 'predicted_mean': predicted, 'realized_mean': realized,
                          'absolute_error': abs(predicted - realized)}
    return {'fit': fit, 'n_pairs': len(X), 'response_classes': np.unique(y).tolist(), 'fitted': fitted,
            'leave_one_construction_out': held_out,
            'pairs': {name: {'A': A.tolist(), 'y': outcome.tolist()} for name, (A, outcome) in constructions.items()}}


def prediction_summary(A, fit):
    predicted = probabilities(A, fit)
    return {'mean_A': float(A.mean()), 'mean_min_A': float(A.min(1).mean()),
            'predicted_mean': float(predicted.mean()), 'predicted_language_mean': predicted.mean(0).tolist(),
            'A': A.tolist(), 'probabilities': predicted.tolist()}


def analyze_calibration(candidate_keys, matrices, layers, calibrators):
    n_cal = len(calibrators['en']['natural'])
    calibration_scores = {policy: {name: [] for name in CONSTRUCTIONS} for policy in ('legacy_predictor', 'realized_key_definition')}
    candidate_scores = {response: {name: [] for name in (*CONSTRUCTIONS, 'opt')} for response in ('single_pair', 'joint')}
    ratios, coefficients, prefix_differences = [], [], {}
    for layer in layers:
        natural = torch.stack([fact[layer].double() for fact in candidate_keys])
        matrix = matrices[layer].double()
        predicted_keys, opt_fire, norms, coefs = prediction_keys(natural, matrix)
        ratios.extend(norms)
        coefficients.extend(coefs)
        prefix_differences[str(layer)] = {}
        for name, shared in predicted_keys.items():
            candidate_scores['single_pair'][name].append(opt_fire if name == 'opt' else single_firing(natural, shared, matrix))
            candidate_scores['joint'][name].append(joint_firing(natural, shared, matrix))
            if name in CONSTRUCTIONS:
                calibration_scores['legacy_predictor'][name].append(joint_firing(natural[:n_cal], shared[:n_cal], matrix))
                record = calibrators[name]
                own_natural = torch.stack([fact[layer].double() for fact in record['natural']])
                written = own_natural[:, 0] if name == 'en' else torch.stack([fact[layer].double() for fact in record['written']])
                own_matrix = matrix if name == 'en' else record['matrices'][layer].double()
                calibration_scores['realized_key_definition'][name].append(joint_firing(own_natural, written, own_matrix))
                prefix_differences[str(layer)][name] = float((own_natural - natural[:n_cal]).abs().max())
        print(f'[calibration] layer={layer} candidate_facts={len(natural)} calibration_facts={n_cal}', flush=True)
    fitted, predictions = {}, {}
    for policy, scores in calibration_scores.items():
        constructions = {name: (combine_layers(scores[name]), calibrators[name]['outcomes']) for name in CONSTRUCTIONS}
        fitted[policy] = calibrate(constructions)
        fit = fitted[policy]['fit']
        predictions[policy] = {response: {name: prediction_summary(combine_layers(scores), fit) for name, scores in candidates.items()}
                               for response, candidates in candidate_scores.items()}
    coefs = np.array(coefficients)
    shares = np.abs(coefs).mean(0)
    return {'calibration': fitted, 'candidate_predictions': predictions, 'prefix_key_maximum_absolute_differences': prefix_differences,
            'qp_key_in_calibration': False, 'opt_norm_ratio_mean': float(np.mean(ratios)),
            'opt_norm_ratio_p90': float(np.percentile(ratios, 90)), 'opt_norm_ratios': ratios,
            'opt_coefficient_shares': (shares / shares.sum()).tolist(),
            'opt_any_negative_coefficient_fraction': float((coefs.min(1) < 0).mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate-run', type=Path, required=True)
    parser.add_argument('--calibration-runs', type=Path, nargs=3, required=True)
    parser.add_argument('--qp-realization', type=Path, required=True)
    parser.add_argument('--paths', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    torch.set_num_threads(args.threads)
    paths = load_paths(args.paths)
    output = guard_write_path(args.output).resolve()
    if not output.is_relative_to(paths['output_root']):
        raise ValueError('Save calibration analysis inside the external output root')
    if output.exists():
        raise FileExistsError(output)
    manifest, entries, values, events = load_analysis_inputs(args.candidate_run, paths, ('keys', 'inverse_metrics'))
    config = manifest['config']
    if (config['model_id'] != 'Qwen/Qwen3-8B-Base' or config['layers'] != [7, 8, 9, 10, 11]
            or config.get('value_mode', 'uniform') != 'uniform' or config.get('context_seed') is not None
            or config['mom2_update_weight'] != 15000):
        raise ValueError('Calibration requires original Qwen3-8B uniform-value cached keys')
    calibrators, input_records, n_cal = {}, [], None
    mapping = {'en_key': 'en', 'mean_raw': 'mean', 'maxmin_natural_norm': 'maxmin'}
    for directory in args.calibration_runs:
        result, recorded = load_run(directory / 'result.json')
        arm = recorded['arm']
        if arm not in mapping or mapping[arm] in calibrators:
            raise ValueError('Provide exactly EN-Key, raw-mean and 50-iteration max-min realizations')
        names = ('keys',) if arm == 'en_key' else ('keys', 'inverse_metrics', 'realized_keys_' + arm)
        _, _, saved, input_events = load_analysis_inputs(directory, paths, names)
        if n_cal is None:
            n_cal = result['n_edit']
        if result['n_edit'] != n_cal or recorded['case_ids'] != manifest['case_ids'][:n_cal]:
            raise ValueError('Calibration realizations must share the candidate fact prefix')
        check_config({**recorded['config'], 'n': config['n']}, config)
        if recorded['assets'] != manifest['assets']:
            raise ValueError('Calibration model, data or covariance assets differ')
        data = {'natural': saved['keys'], 'outcomes': np.array([[row['lang_results'][lang]['efficacy'] for lang in LANGUAGES] for row in result['per_entry']])}
        if arm != 'en_key':
            actual = saved['realized_keys_' + arm]
            if actual['key_policy'] != arm:
                raise ValueError('Realized key artifact has a different construction')
            data.update(written=actual['keys'], matrices=saved['inverse_metrics'])
        calibrators[mapping[arm]] = data
        input_records.append({'run_id': recorded['run_id'], 'arm': arm, 'result_sha256': sha256_file(directory / 'result.json'),
                              'manifest_sha256': sha256_file(directory / 'manifest.json'), 'artifacts': input_events})
    reference, ref_manifest = load_run(args.qp_realization / 'result.json')
    if (ref_manifest['arm'] != 'no_protection' or reference['n_edit'] != n_cal
            or ref_manifest['case_ids'] != manifest['case_ids'][:n_cal] or ref_manifest['assets'] != manifest['assets']):
        raise ValueError('Held-out QP realization must be the same-prefix unprotected optimal-key control')
    check_config({**ref_manifest['config'], 'n': config['n']}, config)
    measurements = analyze_calibration(values['keys'], values['inverse_metrics'], config['layers'], calibrators)
    report = {'result_origin': 'new_calibration_of_recorded_new_realizations', 'n_candidate': len(entries), 'n_calibration': n_cal,
              'case_ids': manifest['case_ids'], 'languages': LANGUAGES, 'measurements': measurements,
              'candidate_run_id': manifest['run_id'], 'candidate_manifest_sha256': sha256_file(args.candidate_run / 'manifest.json'),
              'candidate_artifacts': events, 'calibration_inputs': input_records,
              'qp_realization': {'run_id': reference['run_id'], 'n': reference['n_edit'], 'efficacy': reference['aggregate']['mean']['efficacy'],
                                 'result_sha256': sha256_file(args.qp_realization / 'result.json')},
              'analysis_code_sha256': code_identity(), 'threads': args.threads,
              'protocol': {'optimizer': 'Nelder-Mead maximum likelihood, initial [8,-4], logits clipped only in fitting at [-30,30]',
                           'joint_response': 'original Woodbury P - Q solve(I+Q,P)',
                           'legacy_predictor': 'candidate n200 prefix for calibration; norm-matched mean and float64 200-iteration maxmin predictor',
                           'realized_key_definition': 'actual recorded float32 raw-mean and 50-iteration maxmin columns; frozen pre-edit EN response',
                           'candidate_definitions': 'the same historical EN/norm-matched-mean/200-iteration-maxmin/QP definitions under both response calculations'},
              'limitations': ['EN outcomes use the original dynamic-key baseline; all cached response proxies still use frozen pre-edit keys.',
                              'Historical calibration predictor definitions differ from the recorded mean/maxmin realizations.',
                              'Single-pair and joint candidate predictions are labeled separately, not silently equated.',
                              'Candidate prediction scale and held-out QP realization scale can differ; this is not a paired significance test.',
                              'No additional model forward, edit, or E/G/L evaluation.']}
    with output.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({policy: {'fit': value['fit'], 'n_pairs': value['n_pairs'], 'loo': value['leave_one_construction_out']}
                      for policy, value in measurements['calibration'].items()}))


if __name__ == '__main__':
    main()
