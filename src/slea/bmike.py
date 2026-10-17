import numpy as np
import torch

from . import memit_write
from .firing import fire_smap, select_fire_positions, select_fire_positions_multi
from .qp import fused_key_of, opt_key_of
from .requests import make_easyedit_req


ARMS = ("slea", "en_key", "pl_key", "fallback", "bmike_qp", "mean_protected", "fused")


def fused_protection(neighbors, stars, matrices, layers, device, n_lang, pins):
    fused, counts, stats, selections = [], [], {}, []
    for neighbor, star in zip(neighbors, stars):
        smax = None
        for layer in layers:
            score = fire_smap(neighbor["keys"][layer], star[layer].to(device), matrices[layer], neighbor["lens"])
            smax = score if smax is None else torch.maximum(smax, score)
        lens = neighbor["lens"]
        n_slots = lens.shape[0] // n_lang
        per_slot, positions = [], []
        for slot in range(n_slots):
            top_ids = []
            for li in range(n_lang):
                p = li * n_slots + slot
                kk = min(pins, int(lens[p]))
                top_ids.append(torch.topk(smax[p, :int(lens[p])], kk).indices.cpu())
            for j in range(pins):
                selected = [(li * n_slots + slot, int(top_ids[li][min(j, len(top_ids[li]) - 1)])) for li in range(n_lang)]
                columns = {}
                for layer in layers:
                    natural = torch.stack([neighbor["keys"][layer][p, t] for p, t in selected]).to(device).double()
                    columns[layer] = fused_key_of(natural, matrices[layer], stats).float().cpu()
                per_slot.append(columns)
                positions.append(selected)
        fused.append({layer: torch.stack([column[layer] for column in per_slot]) for layer in layers})
        counts.append(n_slots * pins)
        selections.append(positions)
    return {layer: torch.cat([fact[layer] for fact in fused]).T for layer in layers}, {
        "pins_per_fact": counts, "fuse_stats": stats, "fused_source_positions": selections,
        "fused_policy": "top_k_per_language_per_slot_repeat_last_available_rank", "pins_per_slot": pins}


def apply_bmike(model, tok, entries, facts, keys, neighbors, matrices, hparams, arm, device):
    from .pipeline import apply_deltas

    languages = list(entries[0]["eval"])
    layers, n = hparams.layers, len(entries)
    cpu_matrices = {layer: matrix.cpu() for layer, matrix in matrices.items()}
    stars, a_min, firing = [], [], {layer: [] for layer in layers}
    for fact in keys:
        star, layer_scores = {}, []
        for layer in layers:
            natural = fact[layer].to(device).double()
            if arm == "mean_protected":
                direction = natural.mean(0)
                shared = direction / torch.sqrt((direction @ matrices[layer] @ direction).clamp_min(1e-12))
            elif arm == "fused":
                shared = opt_key_of(natural, matrices[layer])
            else:
                shared = opt_key_of(natural.cpu(), cpu_matrices[layer]).to(device)
            mk = matrices[layer] @ shared
            scores = ((natural @ mk) / (1.0 + float(shared @ mk))).cpu().numpy()
            layer_scores.append(scores)
            firing[layer].append(scores.tolist())
            star[layer] = shared.float().cpu() if arm in {"bmike_qp", "mean_protected"} else shared.cpu()
        stars.append(star)
        combined = np.ones(len(languages))
        for index, scores in enumerate(layer_scores):
            combined *= 1 - np.asarray(scores) / (len(layers) - index)
        a_min.append(float((1 - combined).min()))
    threshold = hparams.tau_weak if arm == "fallback" else -1.0
    weak = [fi for fi in range(n) if a_min[fi] < threshold] if arm in {"slea", "fallback"} else []
    pairs = []
    for fi in range(n):
        if fi in weak:
            pairs.extend((fi, li) for li in range(len(languages)))
        else:
            pairs.append((fi, -1))
    edit = {layer: torch.stack([stars[fi][layer] if li == -1 else keys[fi][layer][li].cpu()
                               for fi, li in pairs], dim=1).float() for layer in layers}
    targets = torch.stack([facts[fi]["target_align"] if li == -1 else
                           facts[fi]["Vw"][li].float() + facts[fi]["delta"].float()
                           for fi, li in pairs], dim=1).to(device)
    if arm in {"bmike_qp", "mean_protected"}:
        targets = targets.float()
    requests = [make_easyedit_req("en", entries[fi]["edit"]) if li == -1 else
                make_easyedit_req(languages[li], entries[fi]["eval"][languages[li]]) for fi, li in pairs]
    current = memit_write.make_cur_zs_fn(model, tok, requests, hparams, layers, device)
    if arm == "fused":
        protection, pin_diagnostic = fused_protection(neighbors, stars, matrices, layers, device, len(languages), hparams.pins)
    else:
        positions = []
        for fi, nb in enumerate(neighbors):
            if arm in {"bmike_qp", "mean_protected"}:
                pos = select_fire_positions(nb, stars[fi], matrices, layers, device, hparams.tau, hparams.cap)
            else:
                edit_keys = [{layer: keys[fi][layer][li].cpu() for layer in layers}
                             for li in range(len(languages))] if fi in weak else [stars[fi]]
                pos = select_fire_positions_multi(nb, edit_keys, matrices, layers, device, hparams.tau, hparams.cap)
            positions.append(pos)
        protection = {layer: torch.cat([torch.stack([nb["keys"][layer].float()[p, t] for p, t in pos])
                                        for nb, pos in zip(neighbors, positions)]).T for layer in layers}
        pin_diagnostic = {"positions": positions, "pins_per_fact": [len(pos) for pos in positions]}
    deltas = memit_write.execute_pairs_solve(model, tok, hparams, edit, targets,
        {layer: (value * hparams.alpha).to(device) for layer, value in protection.items()}, layers, current)
    apply_deltas(model, deltas, device)
    return {**pin_diagnostic,
            "edit_pairs": len(pairs), "a_min": a_min, "weak_threshold": threshold,
            "weak_facts": [entries[fi]["case_id"] for fi in weak], "firing_per_layer": firing,
            "value_languages": hparams.value_languages,
            "protection_key_precision": "float32" if arm in {"bmike_qp", "mean_protected"} else "float64"}
