import torch

DEDUP_THR = 0.9


def cand_keys(nb_fi, pos, layers):
    return torch.stack([torch.stack([nb_fi['keys'][L][p, t] for L in layers]) for p, t in pos])


def mcos_matrix(keys, Ms, device):
    m = keys.shape[0]
    cos_acc = torch.zeros(m, m, dtype=torch.float64)
    for i, L in enumerate(Ms):
        M = Ms[L].to(device).double()
        k = keys[:, i].to(device).double()
        Mk = k @ M
        nm = (k * Mk).sum(1).clamp_min(1e-12)
        cos = Mk @ k.T / torch.sqrt(nm.unsqueeze(1) * nm.unsqueeze(0))
        cos_acc += cos.cpu()
    return cos_acc / len(Ms)


def select_topk_s(smax, k):
    P, seq = smax.shape
    flat = smax.flatten()
    k = min(k, int((flat > -1).sum()))
    idx = torch.topk(flat, k).indices
    return [(int(i // seq), int(i % seq)) for i in idx]


def select_sdedup(smax, nb_fi, k, Ms, layers, device, thr=DEDUP_THR):
    P, seq = smax.shape
    order = torch.argsort(smax.flatten(), descending=True)
    picked, picked_keys = ([], [])
    for i in order:
        p, t = (int(i // seq), int(i % seq))
        if smax[p, t] <= -1:
            break
        kc = torch.stack([nb_fi['keys'][L][p, t] for L in layers])
        if picked_keys:
            cos = mcos_matrix(torch.stack(picked_keys + [kc]), Ms, device)[-1, :-1]
            if float(cos.max()) > thr:
                continue
        picked.append((p, t))
        picked_keys.append(kc)
        if len(picked) >= k:
            break
    return picked


def select_greedy(smax, nb_fi, k, Ms, layers, device):
    P, seq = smax.shape
    order = torch.argsort(smax.flatten(), descending=True)
    valid = [(int(i // seq), int(i % seq)) for i in order if smax[int(i // seq), int(i % seq)] > -1]
    pool = valid[:max(4 * k, 64)]
    keys = cand_keys(nb_fi, pool, layers)
    cos = mcos_matrix(keys, Ms, device) if pool else torch.zeros(0, 0, dtype=torch.float64)
    picked, sel = ([], [])
    for _ in range(min(k, len(pool))):
        best, best_score = (None, -2.0)
        for j, (p, t) in enumerate(pool):
            if j in sel:
                continue
            red = float(cos[j, sel].max()) if sel else 0.0
            score = float(smax[p, t]) * (1.0 - red)
            if score > best_score:
                best, best_score = (j, score)
        sel.append(best)
        picked.append(pool[best])
    return picked
