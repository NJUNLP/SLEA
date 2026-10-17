from __future__ import annotations

import torch
from .vendor import nethook
from .vendor.lookup import find_fact_lookup_idx
from .prompts import FEW_SHOT_PREFIXES, QA_SUFFIX


def _abs_inj(tok, prompt_with_ph, subject, strategy):
    raw = find_fact_lookup_idx(prompt_with_ph, subject, tok, strategy, verbose=False)
    if raw is not None and raw >= 0:
        return raw
    n_ids = tok(prompt_with_ph.format(subject), add_special_tokens=False)['input_ids']
    return len(n_ids) - 1


def _encode_target(tok, target_new):
    tids = tok.encode(target_new, return_tensors='pt', add_special_tokens=False)[0]
    if len(tids) > 0 and (tids[0] == tok.bos_token_id or tids[0] == tok.unk_token_id):
        tids = tids[1:]
    return tids


def build_align_rows(tok, req_ml, hparams):
    rows = []
    for lang in req_ml:
        req = req_ml[lang]
        subject = req['subject']
        tids = _encode_target(tok, req['target_new'])
        pt = req['prompt']
        sip = subject in pt
        if '{}' not in pt:
            pt = pt.replace(subject, '{}') if sip else pt + ' {}'
        prefix = FEW_SHOT_PREFIXES[lang]
        qs, ae = QA_SUFFIX[lang]
        rp = prefix + qs + pt + ae + (tok.decode(tids[:-1]) if len(tids) > 1 else '')
        strat = hparams.fact_token if sip else 'last'
        rows.append((lang, rp.format(subject), _abs_inj(tok, rp, subject, strat)))
    return rows


@torch.no_grad()
def probe_hidden(model, tok, rows, layer_name, device):
    prompts = [r[1] for r in rows]
    positions = [r[2] for r in rows]
    enc = tok(prompts, return_tensors='pt', padding=True).to(device)
    with nethook.TraceDict(module=model, layers=[layer_name], retain_input=False, retain_output=True) as tr:
        model(**enc)
    out = nethook.get_hidden_state(tr[layer_name].output)
    return torch.stack([out[i, p].detach().float() for i, p in enumerate(positions)])


def make_easyedit_req(lang, ed):
    t = ed['target_new']
    if t[0] != ' ':
        t = ' ' + t
    pt = ed['prompt']
    if '{}' not in pt:
        pt = pt.replace(ed['subject'], '{}') if ed['subject'] in pt else pt + ' {}'
    return {'prompt': pt, 'subject': ed['subject'], 'target_new': t, 'target_true': ed.get('target_true', ''), 'lang': lang}
