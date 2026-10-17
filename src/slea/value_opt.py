from __future__ import annotations

import torch
import torch.nn.functional as F
from .vendor import nethook
from .vendor.device import normalize_device, get_module_device
from .vendor.lookup import find_fact_lookup_idx
from .prompts import FEW_SHOT_PREFIXES, KL_TEMPLATES, QA_SUFFIX


def compute_z_multilingual(model, tok, request_multilingual, hparams, layer, context_templates, anchor_lang=None) -> torch.Tensor:
    device = normalize_device(getattr(hparams, 'device', None))
    rewrite_module_name = hparams.layer_module_tmp.format(layer)
    rewrite_device = get_module_device(nethook.get_module(model, rewrite_module_name), device)
    lm_w, ln_f = (nethook.get_parameter(model, f'{hparams.lm_head_module}.weight').T, nethook.get_module(model, hparams.ln_f_module))
    try:
        lm_b = nethook.get_parameter(model, f'{hparams.lm_head_module}.bias')
    except LookupError:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)
    loss_layer = max(hparams.v_loss_layer, layer)
    print(f'Rewrite layer is {layer}, loss layer is {loss_layer}')
    rewriting_meta = []
    kl_meta = []
    for lang in request_multilingual:
        req = request_multilingual[lang]
        subject = req['subject']
        target_new = req['target_new']
        target_ids = tok.encode(target_new, return_tensors='pt', add_special_tokens=False).to(device)[0]
        if len(target_ids) > 0 and (target_ids[0] == tok.bos_token_id or target_ids[0] == tok.unk_token_id):
            target_ids = target_ids[1:]
        prompt_template = req['prompt']
        subject_in_prompt = subject in prompt_template
        if '{}' not in prompt_template:
            if subject_in_prompt:
                prompt_template = prompt_template.replace(subject, '{}')
            else:
                prompt_template = prompt_template + ' {}'
        prefix_str = FEW_SHOT_PREFIXES[lang]
        q_start, a_end = QA_SUFFIX[lang]
        wrapped_template = prefix_str + q_start + prompt_template + a_end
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
    n_kl = len(kl_meta)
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
    anchor_row = 0 if anchor_lang is None else list(request_multilingual).index(anchor_lang)
    d_model = model.config.hidden_size
    delta = torch.zeros((d_model,), requires_grad=True, device=rewrite_device)
    noise_std = float(getattr(hparams, 'delta_init_std', 0.0))
    if noise_std > 0:
        g = torch.Generator(device=rewrite_device)
        g.manual_seed(int(getattr(hparams, 'delta_init_seed', 0)))
        delta.data = torch.randn((d_model,), generator=g, device=rewrite_device)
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
                target_init = layer_output[anchor_row, inj_positions[anchor_row]].detach().clone()
                if noise_std > 0:
                    with torch.no_grad():
                        delta.mul_((noise_std * target_init.norm() / delta.norm().clamp_min(1e-12)).item())
            for i, idx in enumerate(inj_positions):
                layer_output[i, idx, :] += delta_for_hidden
            return nethook.replace_hidden_state(output, layer_output)
        return output
    for it in range(hparams.v_num_grad_steps):
        opt.zero_grad()
        with nethook.TraceDict(module=model, layers=[hparams.layer_module_tmp.format(loss_layer), hparams.layer_module_tmp.format(layer)], retain_input=False, retain_output=True, edit_output=edit_fn) as tr:
            logits = model(**input_tok).logits
            kl_logits = torch.stack([logits[n_rw + j, kl_meta[j]['inj'], :] for j in range(n_kl)], dim=0)
            kl_log_probs = F.log_softmax(kl_logits, dim=1)
            if kl_distr_init is None:
                kl_distr_init = kl_log_probs.detach().clone()
        output = nethook.get_hidden_state(tr[hparams.layer_module_tmp.format(loss_layer)].output)
        if output.shape[1] != rewriting_targets.shape[1]:
            output = torch.transpose(output, 0, 1)
        full_repr = output[:n_rw]
        full_repr = ln_f(full_repr)
        log_probs = torch.log_softmax(full_repr @ lm_w.to(full_repr.device) + lm_b.to(full_repr.device), dim=2)
        gathered = torch.gather(log_probs, 2, torch.where(rewriting_targets != -100, rewriting_targets, 0).unsqueeze(2).to(log_probs.device)).squeeze(2)
        mask = (rewriting_targets != -100).float()
        nll_per_row = -(gathered * mask.to(gathered.device)).sum(1) / rw_target_lens.to(gathered.device)
        nll_loss = nll_per_row.mean()
        kl_per_row = F.kl_div(kl_distr_init, kl_log_probs, log_target=True, reduction='none').sum(1)
        kl_loss = hparams.kl_factor * kl_per_row.mean().to(nll_loss.device)
        if target_init is not None:
            weight_decay = hparams.v_weight_decay * (torch.norm(delta) / torch.norm(target_init) ** 2)
        else:
            weight_decay = torch.tensor(0.0, device=device)
        loss_total = nll_loss + kl_loss + weight_decay.to(nll_loss.device)
        print(f'  step {it:>2d}: loss={loss_total.item():.3f} nll={nll_loss.item():.3f} kl={kl_loss.item():.3f} wd={weight_decay.item():.3f} avg_prob={torch.exp(-nll_loss).item():.4f}')
        if loss_total.item() < 0.05:
            break
        if it == hparams.v_num_grad_steps - 1:
            break
        loss_total.backward()
        opt.step()
        max_norm = hparams.clamp_norm_factor * target_init.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta[...] = delta * max_norm / delta.norm()
    target = target_init + delta.to(device=target_init.device, dtype=target_init.dtype)
    print(f'  Init norm {target_init.norm():.2f} | Delta norm {delta.norm():.2f} | Target norm {target.norm():.2f}')
    return target
