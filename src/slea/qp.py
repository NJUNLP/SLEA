from __future__ import annotations

import time

import numpy as np
import torch


def qp_min_bQb(Ginv):
    import itertools
    n = Ginv.shape[0]
    best = (np.inf, None)
    idx = range(n)
    for r in range(n + 1):
        for T in itertools.combinations(idx, r):
            T = list(T)
            F = [i for i in idx if i not in T]
            b = np.ones(n)
            if F:
                Q_FF = Ginv[np.ix_(F, F)]
                Q_FT = Ginv[np.ix_(F, T)]
                rhs = -Q_FT @ np.ones(len(T)) if T else np.zeros(len(F))
                if not T:
                    continue
                try:
                    bF = np.linalg.solve(Q_FF, rhs)
                except np.linalg.LinAlgError:
                    continue
                if (bF < 1 - 1e-09).any():
                    continue
                b[F] = bF
            q = b @ Ginv @ b
            if T and ((Ginv @ b)[T] < -1e-07).any():
                continue
            if q < best[0]:
                best = (q, b)
    return best


def optimal_key_stats(G):
    Ginv = np.linalg.inv(G)
    q, b = qp_min_bQb(Ginv)
    t = 1.0 / np.sqrt(q)
    a = t * b
    c = Ginv @ a
    b_M = c @ G @ c
    s = a / (2.0 * np.sqrt(b_M))
    return (s, c, b_M)


def maxmin_weights(G, iters=200):
    H = G
    w = np.full(5, 0.2)
    for _ in range(iters):
        f = H @ w
        f = np.maximum(f, 1e-12)
        w = w * (f.mean() / f)
        w = w / w.sum()
    return w


def maxmin_key(ks, M, iters=50):
    adj = ks.double() @ M
    H = adj @ ks.double().T
    w = torch.full((5,), 0.2, dtype=torch.float64, device=ks.device)
    for _ in range(iters):
        f = H @ w
        f = f.clamp_min(1e-9)
        w = w * (f.mean() / f)
        w = w / w.sum()
    k = (w.unsqueeze(1) * adj).sum(0).float()
    f = H @ w
    k = k * (ks.norm(dim=-1).mean() / k.norm().clamp_min(1e-8))
    return k, f.min().item()


def opt_key_of(ks, M):
    G = (ks @ M @ ks.T).cpu().numpy()
    _, c_opt, bM = optimal_key_stats(G)
    c = torch.tensor(c_opt, dtype=torch.float64, device=ks.device)
    d = c @ ks
    return d / np.sqrt(bM)


def build_cluster2_keys_all(ks_cache, Ms, layers, n, device):
    import itertools
    splits, k2_opts = [], []
    fire2 = {L: [] for L in layers}
    fire1 = {L: [] for L in layers}
    t0 = time.time()
    for fi in range(n):
        best = (-1.0, None)
        K_all = {L: ks_cache[fi][L].to(device).double() for L in layers}
        cand = []
        for r in range(1, 3):
            for A in itertools.combinations(range(5), r):
                B = tuple(i for i in range(5) if i not in A)
                cand.append((tuple(sorted(A)), tuple(sorted(B))))
        layer_results = {}
        for split in cand:
            total = 0.0
            per_layer = {}
            for L in layers:
                ks = K_all[L]
                M = Ms[L]
                mins = []
                for cl in split:
                    kc = ks[list(cl)]
                    k_star = opt_key_of(kc, M)
                    mk = M @ k_star
                    s = ((kc @ mk) / (1.0 + float(k_star @ mk))).cpu().numpy()
                    mins.append(float(s.min()))
                per_layer[L] = mins
                total += min(mins)
            layer_results[split] = per_layer
            if total > best[0]:
                best = (total, split)
        split = best[1]
        splits.append(split)
        k2 = {}
        for L in layers:
            ks = K_all[L]
            M = Ms[L]
            keys = []
            for cl in split:
                kc = ks[list(cl)]
                k_star = opt_key_of(kc, M)
                keys.append(k_star.float().cpu())
                mk = M @ k_star
                fire2[L].append(((kc @ mk) / (1.0 + float(k_star @ mk))).cpu().numpy().min())
            k2[L] = tuple(keys)
            k_qp = opt_key_of(ks, M)
            mk = M @ k_qp
            fire1[L].append(((ks @ mk) / (1.0 + float(k_qp @ mk))).cpu().numpy().min())
        k2_opts.append(k2)
        if fi == 0 or (fi + 1) % 50 == 0:
            print(f"  [cluster2-keys] {fi + 1}/{n} {(time.time() - t0) / 60:.1f}min "
                  f"split={split}", flush=True)
    diag = {
        "fire_min_2cluster_per_layer": {str(L): float(np.mean(fire2[L])) for L in layers},
        "fire_min_single_qp_per_layer": {str(L): float(np.mean(fire1[L])) for L in layers},
        "split_counts": {},
    }
    for sp in splits:
        key = str(sp)
        diag["split_counts"][key] = diag["split_counts"].get(key, 0) + 1
    return splits, k2_opts, diag


def achieved(s5):
    frac = 1.0
    for i, s in enumerate(s5):
        frac *= 1 - s / (5 - i)
    return 1 - frac


def combined_A(S_layers):
    A = np.ones(5)
    for i, s in enumerate(S_layers):
        A *= 1 - np.asarray(s) / (5 - i)
    return 1 - A


def build_optimal_keys(ks_cache, Ms, layers, n_facts, device):
    K_list = []
    for fi in range(n_facts):
        Kf = {}
        for layer in layers:
            ks = ks_cache[fi][layer].to(device).double()
            M = Ms[layer]
            G = (ks @ M @ ks.T).cpu().numpy()
            _, c_opt, bM = optimal_key_stats(G)
            c = torch.tensor(c_opt, dtype=torch.float64, device=device)
            d = c @ ks
            k = d / np.sqrt(bM)
            Kf[layer] = k.float().cpu()
        K_list.append(Kf)
    return K_list


def fused_key_of(ks, M, stats):
    G = (ks @ M @ ks.T).cpu().numpy()
    scale = float(np.trace(G) / G.shape[0])
    d = None
    for eps in (0.0, 1e-10, 1e-08, 1e-06):
        try:
            _, c, _ = optimal_key_stats(G + eps * scale * np.eye(G.shape[0]))
            cand = torch.tensor(c, dtype=torch.float64, device=ks.device) @ ks
        except Exception:
            continue
        if torch.isfinite(cand).all() and float(cand @ M @ cand) > 1e-09:
            d = cand
            if eps > 0:
                stats[f'ridge_{eps:g}'] = stats.get(f'ridge_{eps:g}', 0) + 1
            break
        stats['nan_rejected'] = stats.get('nan_rejected', 0) + 1
    if d is None:
        stats['mean_fallback'] = stats.get('mean_fallback', 0) + 1
        d = ks.mean(0)
    return d / torch.sqrt((d @ M @ d).clamp_min(1e-12))
