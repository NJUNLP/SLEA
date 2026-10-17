import torch

from .vendor import nethook
from .memit_write import upd_matrix_match_shape

NULLSPACE_THRESHOLD = 2e-2
L2 = 1.0


def execute_alphaedit_solve(model, tok, hparams, K_edit, R_edit, layers, cur_zs_fn, Ps):
    deltas = {}
    weights = {f'{hparams.rewrite_module_tmp.format(layer)}.weight': nethook.get_parameter(model, f'{hparams.rewrite_module_tmp.format(layer)}.weight') for layer in layers}
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}
    for i, layer in enumerate(layers):
        Ke = K_edit[layer].double().to(R_edit.device)
        targets = R_edit.double() - cur_zs_fn(layer)
        resid = targets / (len(layers) - i)
        P = Ps[layer].double()
        d = Ke.shape[0]
        upd_matrix = torch.linalg.solve(P @ (Ke @ Ke.T) + L2 * torch.eye(d, dtype=torch.float64, device=Ke.device), P @ Ke @ resid.T)
        wname = f'{hparams.rewrite_module_tmp.format(layer)}.weight'
        upd = upd_matrix_match_shape(upd_matrix, weights[wname].shape)
        print(f'    L{layer} upd norm {upd.norm():.2f}', flush=True)
        with torch.no_grad():
            new_w = weights_copy[wname].to(device=upd.device, dtype=upd.dtype) + upd
            weights[wname][...] = new_w.to(device=weights[wname].device, dtype=weights[wname].dtype)
        deltas[wname] = upd_matrix.cpu()
        del Ke, P, upd_matrix
        torch.cuda.empty_cache()
    with torch.no_grad():
        for k, v in weights.items():
            w = nethook.get_parameter(model, k)
            w[...] = weights_copy[k].to(device=w.device, dtype=w.dtype)
    return deltas


def apply_upds(model, deltas):
    with torch.no_grad():
        for w_name, upd_matrix in deltas.items():
            w = nethook.get_parameter(model, w_name)
            upd = upd_matrix_match_shape(upd_matrix.to(w.device), w.shape)
            w[...] += upd.to(dtype=w.dtype)
