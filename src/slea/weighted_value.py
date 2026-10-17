import contextlib
import io

import numpy as np
import torch
import torch.nn.functional as F

from .vendor import nethook
from .vendor.device import normalize_device, get_module_device
from .vendor.lookup import find_fact_lookup_idx
from .prompts import LANGUAGES, FEW_SHOT_PREFIXES, KL_TEMPLATES, QA_SUFFIX
from .qp import optimal_key_stats

LAYERS = [7, 8, 9, 10, 11]


def compute_z_weighted(model, tok, request_multilingual, hparams, layer, weights):
    device = normalize_device(getattr(hparams, 'device', None))
    rewrite_module_name = hparams.layer_module_tmp.format(layer)
    rewrite_device = get_module_device(nethook.get_module(model, rewrite_module_name), device)
    lm_w, ln_f = (nethook.get_parameter(model, f'{hparams.lm_head_module}.weight').T, nethook.get_module(model, hparams.ln_f_module))
    try:
        lm_b = nethook.get_parameter(model, f'{hparams.lm_head_module}.bias')
    except LookupError:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)
    loss_layer = max(hparams.v_loss_layer, layer)
    rewriting_meta, kl_meta = ([], [])
    for lang in LANGUAGES:
        req = request_multilingual[lang]
        subject = req['subject']
        target_new = req['target_new']
        target_ids = tok.encode(target_new, return_tensors='pt', add_special_tokens=False).to(device)[0]
        if len(target_ids) > 0 and (target_ids[0] == tok.bos_token_id or target_ids[0] == tok.unk_token_id):
            target_ids = target_ids[1:]
        prompt_template = req['prompt']
        subject_in_prompt = subject in prompt_template
        if '{}' not in prompt_template:
            prompt_template = prompt_template.replace(subject, '{}') if subject_in_prompt else prompt_template + ' {}'
        wrapped_template = FEW_SHOT_PREFIXES[lang] + QA_SUFFIX[lang][0] + prompt_template + QA_SUFFIX[lang][1]
        target_prefix = tok.decode(target_ids[:-1]) if len(target_ids) > 1 else ''
        rewriting_prompts = [wrapped_template + target_prefix]
        kl_prompt = KL_TEMPLATES[lang]
        fact_token_strategy = hparams.fact_token if subject_in_prompt else 'last'

        def _abs_inj(prompt):
            raw = find_fact_lookup_idx(prompt, subject, tok, fact_token_strategy, verbose=False)
            if raw is not None and raw >= 0:
                return raw
            n_ids = tok(prompt.format(subject), add_special_tokens=False)['input_ids']
            return len(n_ids) - 1
        for rp in rewriting_prompts:
            rewriting_meta.append({'prompt': rp.format(subject), 'target_ids': target_ids, 'target_len': target_ids.size(0), 'inj': _abs_inj(rp)})
        kl_meta.append({'prompt': kl_prompt.format(subject), 'inj': _abs_inj(kl_prompt), 'lang': lang})
    n_rw = len(rewriting_meta)
    all_prompts = [m['prompt'] for m in rewriting_meta] + [m['prompt'] for m in kl_meta]
    input_tok = tok(all_prompts, return_tensors='pt', padding=True).to(device)
    global_len = input_tok['input_ids'].shape[1]
    rewriting_targets = torch.full((n_rw, global_len), -100, device=device, dtype=torch.long)
    for i, m in enumerate(rewriting_meta):
        ex_len = int(input_tok['attention_mask'][i].sum().item())
        tl = m['target_len']
        rewriting_targets[i, ex_len - tl:ex_len] = m['target_ids']
    inj_positions = [m['inj'] for m in rewriting_meta] + [m['inj'] for m in kl_meta]
    rw_target_lens = torch.tensor([m['target_len'] for m in rewriting_meta], device=device, dtype=torch.float32)
    w_nll = weights.to(device)
    w_kl = weights.to(device)
    d_model = model.config.hidden_size
    delta = torch.zeros((d_model,), requires_grad=True, device=rewrite_device)
    target_init = None
    kl_distr_init = None
    opt = torch.optim.Adam([delta], lr=hparams.v_lr)
    nethook.set_requires_grad(False, model)

    def edit_fn(output, layer):
        nonlocal target_init
        if layer == rewrite_module_name:
            layer_output = nethook.get_hidden_state(output)
            delta_for_hidden = delta.to(device=layer_output.device, dtype=layer_output.dtype)
            if target_init is None:
                target_init = layer_output[0, inj_positions[0]].detach().clone()
            for i, idx in enumerate(inj_positions):
                layer_output[i, idx, :] += delta_for_hidden
            return nethook.replace_hidden_state(output, layer_output)
        return output
    for it in range(hparams.v_num_grad_steps):
        opt.zero_grad()
        with nethook.TraceDict(module=model, layers=[hparams.layer_module_tmp.format(loss_layer), hparams.layer_module_tmp.format(layer)], retain_input=False, retain_output=True, edit_output=edit_fn) as tr:
            logits = model(**input_tok).logits
            kl_logits = torch.stack([logits[n_rw + j, kl_meta[j]['inj'], :] for j in range(len(kl_meta))], dim=0)
            kl_log_probs = F.log_softmax(kl_logits, dim=1)
            if kl_distr_init is None:
                kl_distr_init = kl_log_probs.detach().clone()
        output = nethook.get_hidden_state(tr[hparams.layer_module_tmp.format(loss_layer)].output)
        if output.shape[1] != rewriting_targets.shape[1]:
            output = torch.transpose(output, 0, 1)
        full_repr = ln_f(output[:n_rw])
        log_probs = torch.log_softmax(full_repr @ lm_w.to(full_repr.device) + lm_b.to(full_repr.device), dim=2)
        gathered = torch.gather(log_probs, 2, torch.where(rewriting_targets != -100, rewriting_targets, 0).unsqueeze(2).to(log_probs.device)).squeeze(2)
        mask = (rewriting_targets != -100).float()
        nll_per_row = -(gathered * mask.to(gathered.device)).sum(1) / rw_target_lens.to(gathered.device)
        nll_loss = (w_nll * nll_per_row).sum()
        kl_per_row = F.kl_div(kl_distr_init, kl_log_probs, log_target=True, reduction='none').sum(1)
        kl_loss = hparams.kl_factor * (w_kl * kl_per_row).sum().to(nll_loss.device)
        if target_init is not None:
            weight_decay = hparams.v_weight_decay * (torch.norm(delta) / torch.norm(target_init) ** 2)
        else:
            weight_decay = torch.tensor(0.0, device=device)
        loss_total = nll_loss + kl_loss + weight_decay.to(nll_loss.device)
        if loss_total.item() < 0.05 or it == hparams.v_num_grad_steps - 1:
            break
        loss_total.backward()
        opt.step()
        max_norm = hparams.clamp_norm_factor * target_init.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta[...] = delta * max_norm / delta.norm()
    return ((target_init + delta.to(device=target_init.device, dtype=target_init.dtype)).detach(), delta.detach())


def qp_weights_for_fact(ks_cache, Ms, fi):
    cts = []
    for L in LAYERS:
        ks = ks_cache[fi][L].to(Ms[L].device).double()
        G = (ks @ Ms[L] @ ks.T).cpu().numpy()
        _, c, _ = optimal_key_stats(G)
        cts.append(c / c.sum())
    w = np.mean(cts, axis=0)
    return (w / w.sum(), cts[-1] / cts[-1].sum())


def fit_weighted_values(model, tok, entries, facts, keys, matrices, hparams, mode):
    weights, weights_last, records = [], [], []
    for fi, entry in enumerate(entries):
        w, w_last = qp_weights_for_fact(keys, matrices, fi)
        weights.append(w)
        weights_last.append(w_last)
        requests = {lang: {key: entry["eval"][lang][key] for key in ("prompt", "subject", "target_new")}
                    for lang in LANGUAGES}
        record = {"case_id": entry["case_id"], "Vw0": facts[fi]["Vw"][0].float().cpu()}
        suppress = contextlib.nullcontext() if fi == 0 else contextlib.redirect_stdout(io.StringIO())
        with suppress:
            if mode == "qpcomb":
                offsets = []
                for li in range(len(LANGUAGES)):
                    one_hot = torch.zeros(5)
                    one_hot[li] = 1.0
                    _, delta = compute_z_weighted(model, tok, requests, hparams, hparams.layers[-1], one_hot)
                    offsets.append(delta.float().cpu())
                record["deltas"] = torch.stack(offsets)
            else:
                _, delta = compute_z_weighted(model, tok, requests, hparams, hparams.layers[-1],
                                              torch.tensor(w, dtype=torch.float32))
                record["delta"] = delta.float().cpu()
        records.append(record)
        print(f"[weighted-values:{mode}] {fi + 1}/{len(entries)}", flush=True)
    return {"records": records, "weights": np.array(weights).tolist(), "weights_last": np.array(weights_last).tolist(),
            "mode": mode, "languages": LANGUAGES}


def weighted_targets(saved, facts, device):
    if [record["case_id"] for record in saved["records"]] != [fact["case_id"] for fact in facts]:
        raise ValueError("Weighted offsets do not match the edited facts")
    h_en = torch.stack([fact["Vw"][0].float() for fact in facts])
    if saved["mode"] == "qpcomb":
        offsets = torch.stack([record["deltas"] for record in saved["records"]])
        weights = torch.tensor(np.array(saved["weights"]), dtype=torch.float32)
        columns = h_en + (weights.unsqueeze(2) * offsets).sum(1)
    else:
        offsets = torch.stack([record["delta"] for record in saved["records"]])
        columns = h_en + offsets
    return columns.to(device).float().T
