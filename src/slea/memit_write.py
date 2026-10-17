from __future__ import annotations

import torch
from .vendor import nethook
from .vendor.device import normalize_device, copy_to_param
from .vendor.compute_ks import compute_ks
from .vendor.lookup import get_module_input_output_at_words

def get_cov(model, tok, layer_name, hparams):
    return hparams.covariances[layer_name].to(normalize_device(hparams.device))


def upd_matrix_match_shape(matrix, shape):
    if matrix.shape == shape:
        return matrix
    elif matrix.T.shape == shape:
        return matrix.T
    raise ValueError('Update matrix shape mismatch')


def execute_memit_with_zs(model, tok, requests, hparams, zs, context_templates):
    device = normalize_device(getattr(hparams, 'device', None))
    deltas = {}
    weights = {f'{hparams.rewrite_module_tmp.format(layer)}.weight': nethook.get_parameter(model, f'{hparams.rewrite_module_tmp.format(layer)}.weight') for layer in hparams.layers}
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}
    z_layer = hparams.layers[-1]
    for i, layer in enumerate(hparams.layers):
        print(f'\n  LAYER {layer}')
        layer_ks = compute_ks(model, tok, requests, hparams, layer, context_templates).T
        print(f'    Writing {layer_ks.size(1)} key/value pair(s)')
        cur_zs = get_module_input_output_at_words(model, tok, z_layer, context_templates=[request['prompt'] for request in requests], words=[request['subject'] for request in requests], module_template=hparams.layer_module_tmp, fact_token_strategy=hparams.fact_token, track='out').T
        cur_zs = cur_zs.to(device=zs.device, dtype=zs.dtype)
        targets = zs - cur_zs
        print(f'    z error: {torch.linalg.norm(targets, dim=0).mean():.4f}')
        repeat_factor = layer_ks.size(1) // targets.size(1)
        targets = targets.repeat_interleave(repeat_factor, dim=1)
        cov = get_cov(model, tok, hparams.rewrite_module_tmp.format(layer), hparams)
        layer_ks, targets = (layer_ks.double().to(device), targets.double().to(device))
        adj_k = torch.linalg.solve(hparams.mom2_update_weight * cov.double() + layer_ks @ layer_ks.T, layer_ks)
        resid = targets / (len(hparams.layers) - i)
        upd_matrix = resid @ adj_k.T
        weight_name = f'{hparams.rewrite_module_tmp.format(layer)}.weight'
        upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)
        print(f'    orig norm: {torch.linalg.norm(weights[weight_name]):.2f}')
        print(f'    upd norm:  {torch.linalg.norm(upd_matrix):.4f}')
        with torch.no_grad():
            updated_weight = weights_copy[weight_name].to(device=upd_matrix.device, dtype=upd_matrix.dtype) + upd_matrix
            copy_to_param(weights[weight_name], updated_weight)
            deltas[weight_name] = (adj_k.detach().cpu(), resid.detach().cpu())
        cov.cpu()
        for x in [layer_ks, cur_zs, targets]:
            x.cpu()
            del x
        torch.cuda.empty_cache()
    with torch.no_grad():
        for k, v in weights.items():
            copy_to_param(v, weights_copy[k])
    return deltas


def execute_pairs_solve(model, tok, hparams, K_edit, R_edit, K_nb, layers, cur_zs_fn):
    deltas = {}
    weights = {f'{hparams.rewrite_module_tmp.format(layer)}.weight': nethook.get_parameter(model, f'{hparams.rewrite_module_tmp.format(layer)}.weight') for layer in layers}
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}
    for i, layer in enumerate(layers):
        Ke = K_edit[layer].double().to(R_edit.device)
        Kb = K_nb[layer].double().to(R_edit.device)
        K = torch.cat([Ke, Kb], dim=1)
        targets = R_edit.double() - cur_zs_fn(layer)
        resid = torch.cat([targets / (len(layers) - i), torch.zeros(R_edit.shape[0], Kb.shape[1], dtype=torch.float64, device=R_edit.device)], dim=1)
        cov = get_cov(model, tok, hparams.rewrite_module_tmp.format(layer), hparams)
        adj = torch.linalg.solve(hparams.mom2_update_weight * cov.double().to(K.device) + K @ K.T, K)
        upd = resid.to(adj.device) @ adj.T
        wname = f'{hparams.rewrite_module_tmp.format(layer)}.weight'
        upd = upd_matrix_match_shape(upd, weights[wname].shape)
        print(f'    L{layer} upd norm {upd.norm():.2f}', flush=True)
        with torch.no_grad():
            new_w = weights_copy[wname].to(device=upd.device, dtype=upd.dtype) + upd
            w = weights[wname]
            w[...] = new_w.to(device=w.device, dtype=w.dtype)
        deltas[wname] = (adj.detach().cpu(), resid.detach().cpu())
        del K, Ke, Kb, adj, cov
        torch.cuda.empty_cache()
    with torch.no_grad():
        for k, v in weights.items():
            w = nethook.get_parameter(model, k)
            w[...] = weights_copy[k].to(device=w.device, dtype=w.dtype)
    return deltas


def apply_zs_write(model, tok, requests, zs, per_req_templates, hparams):
    deltas = execute_memit_with_zs(model, tok, requests, hparams, zs, per_req_templates)
    with torch.no_grad():
        for w_name, (key_mat, val_mat) in deltas.items():
            upd = key_mat.to(zs.device) @ val_mat.to(zs.device).T
            w = nethook.get_parameter(model, w_name)
            upd = upd_matrix_match_shape(upd, w.shape)
            w[...] += upd.to(device=w.device, dtype=w.dtype)


@torch.no_grad()
def snapshot_weights(model, hparams):
    names = [f'{hparams.rewrite_module_tmp.format(l)}.weight' for l in hparams.layers]
    return {n: nethook.get_parameter(model, n).detach().clone() for n in names}


@torch.no_grad()
def restore_weights(model, snap):
    for n, v in snap.items():
        nethook.get_parameter(model, n).copy_(v.to(nethook.get_parameter(model, n).device))


def make_cur_zs_fn(model, tok, reqs, hparams, layers, ref_device):

    def cur_zs_fn(L):
        zs, bs = ([], 25)
        for b0 in range(0, len(reqs), bs):
            chunk = reqs[b0:b0 + bs]
            z = get_module_input_output_at_words(model, tok, layers[-1], context_templates=[r['prompt'] for r in chunk], words=[r['subject'] for r in chunk], module_template=hparams.layer_module_tmp, fact_token_strategy=hparams.fact_token, track='out').T
            zs.append(z)
        return torch.cat(zs, dim=1).to(ref_device).double()
    return cur_zs_fn


def execute_memit_shared_key(model, tok, en_requests, hparams, K_layers_list, zs, context_templates):
    device = normalize_device(getattr(hparams, 'device', None))
    deltas = {}
    weights = {f'{hparams.rewrite_module_tmp.format(layer)}.weight': nethook.get_parameter(model, f'{hparams.rewrite_module_tmp.format(layer)}.weight') for layer in hparams.layers}
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}
    z_layer = hparams.layers[-1]
    for i, layer in enumerate(hparams.layers):
        layer_ks = torch.stack([K_layers_list[j][layer] for j in range(len(K_layers_list))], dim=1)
        cur_zs = get_module_input_output_at_words(model, tok, z_layer, context_templates=[r['prompt'] for r in en_requests], words=[r['subject'] for r in en_requests], module_template=hparams.layer_module_tmp, fact_token_strategy=hparams.fact_token, track='out').T
        cur_zs = cur_zs.to(device=zs.device, dtype=zs.dtype)
        targets = zs - cur_zs
        print(f'  LAYER {layer}: z error {torch.linalg.norm(targets, dim=0).mean():.4f}')
        cov = get_cov(model, tok, hparams.rewrite_module_tmp.format(layer), hparams)
        layer_ks, targets = (layer_ks.double().to(device), targets.double().to(device))
        adj_k = torch.linalg.solve(hparams.mom2_update_weight * cov.double() + layer_ks @ layer_ks.T, layer_ks)
        resid = targets / (len(hparams.layers) - i)
        upd_matrix = resid @ adj_k.T
        weight_name = f'{hparams.rewrite_module_tmp.format(layer)}.weight'
        upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)
        print(f'    orig norm {torch.linalg.norm(weights[weight_name]):.2f} upd norm {torch.linalg.norm(upd_matrix):.4f}')
        with torch.no_grad():
            updated_weight = weights_copy[weight_name].to(device=upd_matrix.device, dtype=upd_matrix.dtype) + upd_matrix
            copy_to_param(weights[weight_name], updated_weight)
            deltas[weight_name] = (adj_k.detach().cpu(), resid.detach().cpu())
        for x in [layer_ks, cur_zs, targets]:
            x.cpu()
        del layer_ks, cur_zs, targets, cov
        torch.cuda.empty_cache()
    with torch.no_grad():
        for k, v in weights.items():
            copy_to_param(v, weights_copy[k])
    return deltas
