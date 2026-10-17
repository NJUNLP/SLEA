from __future__ import annotations

import numpy as np
import torch
from .lookup import get_module_input_output_at_words


def compute_ks(model: AutoModelForCausalLM, tok: AutoTokenizer, requests: Dict, hparams: MEMITHyperParams, layer: int, context_templates: List[str]):
    layer_ks = get_module_input_output_at_words(model, tok, layer, context_templates=[context.replace('{}', req['prompt'], 1) for req, tmpl in zip(requests, context_templates) for context_type in tmpl for context in context_type], words=[req['subject'] for req, tmpl in zip(requests, context_templates) for context_type in tmpl for _ in context_type], module_template=hparams.rewrite_module_tmp, fact_token_strategy=hparams.fact_token)[0]
    ans = []
    offset = 0
    for req, tmpl in zip(requests, context_templates):
        context_type_lens = [0] + [len(context_type) for context_type in tmpl]
        context_type_csum = np.cumsum(context_type_lens).tolist()
        req_len = sum(context_type_lens)
        tmp = []
        for j in range(len(context_type_csum) - 1):
            start, end = (context_type_csum[j], context_type_csum[j + 1])
            tmp.append(layer_ks[offset + start:offset + end].mean(0))
        ans.append(torch.stack(tmp, 0).mean(0))
        offset += req_len
    return torch.stack(ans, dim=0)
