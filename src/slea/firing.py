from __future__ import annotations

import torch
TAU = 0.05
CAP_PER_PROMPT = 8


def select_fire_positions(nb_fi, k_opt, Ms, layers, device, tau=TAU, cap=CAP_PER_PROMPT):
    lens = nb_fi['lens']
    P, seq = (lens.shape[0], nb_fi['keys'][layers[0]].shape[1])
    sel = torch.zeros(P, seq, dtype=torch.bool)
    smax = torch.full((P, seq), -1.0)
    for L in layers:
        keys = nb_fi['keys'][L].float().to(device).double()
        mk = Ms[L] @ k_opt[L].to(device).double()
        denom = 1.0 + k_opt[L].to(device).double() @ mk
        s = keys @ mk / denom
        valid = torch.arange(seq, device=keys.device).unsqueeze(0) < lens.unsqueeze(1).to(keys.device)
        s = torch.where(valid.to(device), s, torch.tensor(-1.0, dtype=s.dtype, device=s.device))
        sel |= (s >= tau).cpu()
        smax = torch.maximum(smax, s.cpu())
        del keys, mk, s
    pos = []
    for p in range(P):
        idx = sel[p].nonzero(as_tuple=True)[0].tolist()
        if not idx:
            idx = [int(smax[p].argmax())]
        idx = sorted(idx, key=lambda t: -smax[p, t])[:cap]
        pos += [(p, t) for t in idx]
    return pos


def fire_smap(keys_all, k_star, M, lens):
    keys = keys_all.float().to(k_star.device).double()
    mk = M @ k_star.double()
    denom = 1.0 + float(k_star.double() @ mk)
    s = keys @ mk / denom
    P, seq = s.shape
    valid = torch.arange(seq, device=s.device).unsqueeze(0) < lens.unsqueeze(1).to(s.device)
    s = torch.where(valid, s, torch.tensor(-1.0, dtype=s.dtype, device=s.device))
    return s.cpu()


def select_fire_positions_multi(nb_fi, key_list, Ms, layers, device, tau=TAU, cap=CAP_PER_PROMPT):
    lens = nb_fi['lens']
    P, seq = (lens.shape[0], nb_fi['keys'][layers[0]].shape[1])
    sel = torch.zeros(P, seq, dtype=torch.bool)
    smax = torch.full((P, seq), -1.0)
    for L in layers:
        ks_layer = nb_fi['keys'][L]
        for k_star in key_list:
            s = fire_smap(ks_layer, k_star[L].to(device), Ms[L], lens)
            sel |= s >= tau
            smax = torch.maximum(smax, s)
    pos = []
    for p in range(P):
        idx = sel[p].nonzero(as_tuple=True)[0].tolist()
        if not idx:
            idx = [int(smax[p].argmax())]
        idx = sorted(idx, key=lambda t: -smax[p, t])[:cap]
        pos += [(p, t) for t in idx]
    return pos


def fact_smax(nb_fi, k_opt, Ms, layers, device):
    smax = None
    for L in layers:
        s = fire_smap(nb_fi['keys'][L], k_opt[L].to(device), Ms[L], nb_fi['lens'])
        smax = s if smax is None else torch.maximum(smax, s)
    return smax
