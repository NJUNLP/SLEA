import torch

from . import alphaedit, memit_write, preserve_select
from .artifacts import Cache
from .firing import fact_smax, select_fire_positions_multi
from .prompts import LANGUAGES
from .qp import build_cluster2_keys_all, build_optimal_keys, combined_A, fused_key_of, maxmin_key, opt_key_of
from .requests import make_easyedit_req
from .vendor import nethook


ARMS = (
    "no_protection", "en_protected", "pl_protected",
    "fallback", "slim", "fused", "alphaedit_perlang", "alphaedit_sharedkey", "merge_avg", "merge_mean_native", "source_key", "cluster2",
    "mean_raw", "maxmin_natural_norm",
)


def fused_protection(neighbors, stars, matrices, layers, device, n_target):
    fused, counts, stats, selections = [], [], {}, []
    n_lang = len(LANGUAGES)
    n_target = n_target if n_target > 0 else n_lang * 2
    for nb, star in zip(neighbors, stars):
        smax = fact_smax(nb, star, matrices, layers, device)
        lens = nb["lens"]
        n_slots = lens.shape[0] // n_lang
        per_slot_k = max(1, (n_target + n_slots - 1) // n_slots) if n_target > n_slots else 1
        n_selected = min(n_target, n_slots) if n_target <= n_slots * per_slot_k else n_slots
        slot_scores = []
        for slot in range(n_slots):
            mx = max(float(smax[li * n_slots + slot, :int(lens[li * n_slots + slot])].max())
                     for li in range(n_lang))
            slot_scores.append((mx, slot))
        slot_scores.sort(reverse=True)
        selected_slots = [slot for _, slot in slot_scores[:n_selected]]
        per_slot, selected = [], []
        for slot in selected_slots:
            for ki in range(per_slot_k):
                positions = []
                for li in range(n_lang):
                    p = li * n_slots + slot
                    vals = smax[p, :int(lens[p])]
                    t = int(vals.topk(min(ki + 1, len(vals))).indices[ki]) if ki < len(vals) else int(vals.argmax())
                    positions.append((p, t))
                columns = {}
                for layer in layers:
                    ks = torch.stack([nb["keys"][layer][p, t] for p, t in positions]).to(device).double()
                    columns[layer] = fused_key_of(ks, matrices[layer], stats).float().cpu()
                selected.append(positions)
                per_slot.append(columns)
        fused.append({layer: torch.stack([column[layer] for column in per_slot]) for layer in layers})
        counts.append(len(per_slot))
        selections.append(selected)
    return {layer: torch.cat([fact[layer] for fact in fused]).T for layer in layers}, {
        "pins_per_fact": counts, "fuse_stats": stats, "fused_source_positions": selections}


def alpha_projections(hparams, layers, device, cache):
    identity = {"kind": "alphaedit_nullspace", "threshold": alphaedit.NULLSPACE_THRESHOLD,
                "assets": {name: value for name, value in cache.identity["assets"].items()
                           if name.startswith("covariance/")},
                "code_sha256": cache.identity["code_sha256"]}
    projection_cache = Cache(cache.directory.parent, identity)

    def build():
        projections, dimensions = {}, {}
        for layer in layers:
            cov = memit_write.get_cov(None, None, hparams.rewrite_module_tmp.format(layer), hparams)
            U, S, _ = torch.linalg.svd(cov.to(device), full_matrices=False)
            idx = (S < alphaedit.NULLSPACE_THRESHOLD).nonzero(as_tuple=True)[0]
            dimensions[layer] = int(len(idx))
            projections[layer] = (U[:, idx] @ U[:, idx].T).float().cpu()
            print(f"[nullspace] layer={layer} dimensions={len(idx)}/{len(S)}", flush=True)
            del cov, U, S
            torch.cuda.empty_cache()
        return {"projections": projections, "dimensions": dimensions}

    saved = projection_cache.get("alphaedit_projections", build)
    cache.events.extend(projection_cache.events)
    return {layer: value.to(device) for layer, value in saved["projections"].items()}, saved["dimensions"]


def apply_variant(model, tok, entries, facts, keys, neighbors, matrices, hparams, templates, cache, arm, device):
    from .pipeline import apply_deltas

    layers, n = hparams.layers, len(entries)
    diagnostic = {"edit_key_policy": "frozen_pre_edit"}
    en_requests = [make_easyedit_req("en", entry["edit"]) for entry in entries]
    align = torch.stack([fact["target_align"].to(device).float() for fact in facts], dim=1)
    if arm == "cluster2":
        splits, clustered, cluster_diagnostic = build_cluster2_keys_all(keys, matrices, layers, n, device)
        edit = {layer: torch.stack([clustered[fi][layer][ci] for fi in range(n) for ci in (0, 1)], dim=1).float()
                for layer in layers}
        targets = torch.stack([facts[fi]["target_align"].to(device).float() for fi in range(n) for _ in (0, 1)], dim=1)
        requests = [en_requests[fi] for fi in range(n) for _ in (0, 1)]
        current = memit_write.make_cur_zs_fn(model, tok, requests, hparams, layers, device)
        positions = []
        for fi, neighbor in enumerate(neighbors):
            edit_keys = [{layer: clustered[fi][layer][ci] for layer in layers} for ci in (0, 1)]
            positions.append(select_fire_positions_multi(neighbor, edit_keys, matrices, layers, device, hparams.tau, hparams.cap))
        protection = {layer: torch.cat([torch.stack([neighbor["keys"][layer].float()[p, t] for p, t in pos])
                                        for neighbor, pos in zip(neighbors, positions)]).T for layer in layers}
        deltas = memit_write.execute_pairs_solve(model, tok, hparams, edit, targets,
            {layer: (value * hparams.alpha).to(device) for layer, value in protection.items()}, layers, current)
        apply_deltas(model, deltas, device)
        diagnostic.update(cluster_diagnostic, splits=splits, edit_pairs=2 * n,
                          positions=positions, pins_per_fact=[len(pos) for pos in positions])
        return diagnostic
    if arm in {"mean_raw", "maxmin_natural_norm"}:
        def build_realized_keys():
            shared = []
            for fact in keys:
                columns = {}
                for layer in layers:
                    natural = fact[layer].to(device).float()
                    column = natural.mean(0) if arm == "mean_raw" else maxmin_key(natural, matrices[layer])[0]
                    columns[layer] = column.cpu()
                shared.append(columns)
            return {"key_policy": arm, "keys": shared}
        saved = cache.get("realized_keys_" + arm, build_realized_keys)
        deltas = memit_write.execute_memit_shared_key(model, tok, en_requests, hparams, saved["keys"], align, [templates["en"]] * n)
        apply_deltas(model, deltas, device)
        diagnostic.update(key_policy=arm, key_artifact=cache.events[-1], pins_per_fact=[0] * n, edit_pairs=n)
        return diagnostic
    if arm == "no_protection":
        shared = build_optimal_keys(keys, matrices, layers, n, device)
        deltas = memit_write.execute_memit_shared_key(
            model, tok, en_requests, hparams, shared, align, [templates["en"]] * n)
        diagnostic["pins_per_fact"] = [0] * n
        diagnostic["edit_pairs"] = n
        apply_deltas(model, deltas, device)
        return diagnostic

    if arm == "source_key":
        lang = hparams.source_language
        li = LANGUAGES.index(lang)
        edit = {layer: torch.stack([fact[layer][li].to(device).float() for fact in keys], dim=1) for layer in layers}
        requests = [make_easyedit_req(lang, entry["eval"][lang]) for entry in entries]
        current = memit_write.make_cur_zs_fn(model, tok, requests, hparams, layers, device)
        empty = {layer: torch.zeros(edit[layer].shape[0], 0, device=device) for layer in layers}
        deltas = memit_write.execute_pairs_solve(model, tok, hparams, edit, align, empty, layers, current)
        apply_deltas(model, deltas, device)
        diagnostic.update(source_language=lang, pins_per_fact=[0] * n, edit_pairs=n)
        return diagnostic

    if arm in {"merge_avg", "merge_mean_native"}:
        # ``merge_avg`` is the historical SLEA control: five independent
        # clean-start solves that share SLEA's aligned value target.  The
        # native-target variant is intentionally separate: it is the closest
        # bridge to multilingual model merging, whose per-language edit solve
        # must retain its language's own value target.  Neither is labelled an
        # exact reproduction of an external Merging Methods result because the
        # model, benchmark, and metrics remain SLEA's.
        empty = {layer: torch.zeros(keys[0][layer].shape[1], 0) for layer in layers}
        updates = {}
        for li, lang in enumerate(LANGUAGES):
            edit = {layer: torch.stack([fact[layer][li] for fact in keys], dim=1).float() for layer in layers}
            requests = [make_easyedit_req(lang, entry["eval"][lang]) for entry in entries]
            current = memit_write.make_cur_zs_fn(model, tok, requests, hparams, layers, device)
            if arm == "merge_avg":
                targets = align
            else:
                targets = torch.stack(
                    [fact["Vw"][li].float() + fact["delta"].float() for fact in facts], dim=1
                ).to(device)
            deltas = memit_write.execute_pairs_solve(model, tok, hparams, edit, targets, empty, layers, current)
            for name, (adj, resid) in deltas.items():
                update = resid.double() @ adj.double().T
                updates[name] = updates.get(name, 0) + update.cpu()
            del deltas
            torch.cuda.empty_cache()
        with torch.no_grad():
            for name, update in updates.items():
                weight = nethook.get_parameter(model, name)
                update = memit_write.upd_matrix_match_shape((update / len(LANGUAGES)).to(weight.device), weight.shape)
                weight[...] += update.to(dtype=weight.dtype)
        diagnostic.update(pins_per_fact=[0] * n, independent_edits=len(LANGUAGES), edit_pairs_per_language=n,
                          merge_target_policy="slea_aligned" if arm == "merge_avg" else "per_language_native")
        return diagnostic

    unconditional_perlang = arm == "pl_protected" and getattr(hparams, "evaluation_neighborhood", "original") == "fresh"
    if unconditional_perlang:
        diagnostic["routing"] = "unconditional_per_language"
    stars, weak, a_min = [], [], []
    for fi, fact in enumerate(keys):
        star, firing = {}, []
        for layer in layers:
            if arm == "en_protected" or unconditional_perlang:
                continue
            natural = fact[layer].to(device).double()
            if arm in {"fallback", "pl_protected"}:
                star[layer] = opt_key_of(natural.cpu(), matrices[layer].cpu()).cpu()
                mk = matrices[layer] @ star[layer].to(device).double()
                denom = 1.0 + float(star[layer].to(device).double() @ mk)
                firing.append(((natural @ mk) / denom).cpu().numpy())
            else:
                star[layer] = opt_key_of(natural, matrices[layer]).cpu()
        stars.append(star)
        if firing:
            a_min.append(float(combined_A(firing).min()))
            threshold = 2.0 if arm == "pl_protected" else hparams.tau_weak
            if a_min[-1] < threshold:
                weak.append(fi)
    if a_min:
        diagnostic.update(a_min=a_min, weak_facts=[entries[fi]["case_id"] for fi in weak],
                          weak_threshold=2.0 if arm == "pl_protected" else hparams.tau_weak)

    pairs = []
    for fi in range(n):
        if unconditional_perlang or fi in weak or arm == "alphaedit_perlang":
            pairs.extend((fi, li) for li in range(len(LANGUAGES)))
        else:
            pairs.append((fi, 0 if arm == "en_protected" else -1))
    edit = {layer: torch.stack([stars[fi][layer] if li == -1 else keys[fi][layer][li].cpu()
                               for fi, li in pairs], dim=1).float() for layer in layers}
    requests = [make_easyedit_req("en", entries[fi]["edit"]) if li == -1 or arm == "en_protected"
                else make_easyedit_req(LANGUAGES[li], entries[fi]["eval"][LANGUAGES[li]]) for fi, li in pairs]
    if unconditional_perlang:
        targets = torch.stack([facts[fi]["Vw"][li].float() + facts[fi]["delta"].float() for fi, li in pairs], dim=1).to(device)
    else:
        targets = torch.stack([facts[fi]["target_align"] if li == -1 or arm == "en_protected"
                               else facts[fi]["Vw"][li] + facts[fi]["delta"] for fi, li in pairs], dim=1).to(device)
    if arm in {"fallback", "pl_protected", "alphaedit_perlang", "alphaedit_sharedkey"}:
        targets = targets.float()
    current = memit_write.make_cur_zs_fn(model, tok, requests, hparams, layers, device)
    diagnostic["edit_pairs"] = len(pairs)

    if arm.startswith("alphaedit_"):
        projections, dimensions = alpha_projections(hparams, layers, device, cache)
        deltas = alphaedit.execute_alphaedit_solve(model, tok, hparams, edit, targets, layers, current, projections)
        alphaedit.apply_upds(model, deltas)
        diagnostic.update(null_dimensions=dimensions, projection_mode="nullspace", pins_per_fact=[0] * n)
        return diagnostic

    if arm == "fused":
        protection, fused_diagnostic = fused_protection(neighbors, stars, matrices, layers, device, hparams.pins)
        diagnostic.update(fused_diagnostic)
    else:
        positions = []
        for fi, nb in enumerate(neighbors):
            if arm == "slim":
                smax = fact_smax(nb, stars[fi], matrices, layers, device)
                if hparams.selector == "s":
                    pos = preserve_select.select_topk_s(smax, hparams.pins)
                else:
                    selector = getattr(preserve_select, "select_" + hparams.selector)
                    pos = selector(smax, nb, hparams.pins, matrices, layers, device)
            else:
                if unconditional_perlang or fi in weak:
                    edit_keys = [{layer: keys[fi][layer][li].cpu() for layer in layers} for li in range(len(LANGUAGES))]
                elif arm == "en_protected":
                    edit_keys = [{layer: keys[fi][layer][0].cpu() for layer in layers}]
                else:
                    edit_keys = [stars[fi]]
                pos = select_fire_positions_multi(nb, edit_keys, matrices, layers, device, hparams.tau, hparams.cap)
            if hparams.protection_split == "half":
                pos = [(p, t) for p, t in pos if p % 10 < 5]
            positions.append(pos)
        protection = {layer: torch.cat([torch.stack([nb["keys"][layer].float()[p, t] for p, t in pos])
                                        for nb, pos in zip(neighbors, positions)]).T for layer in layers}
        diagnostic.update(positions=positions, pins_per_fact=[len(pos) for pos in positions])
    deltas = memit_write.execute_pairs_solve(model, tok, hparams, edit, targets,
        {layer: (value * hparams.alpha).to(device) for layer, value in protection.items()}, layers, current)
    apply_deltas(model, deltas, device)
    return diagnostic
