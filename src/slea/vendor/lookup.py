from __future__ import annotations

import torch
from . import repr_tools


def get_module_input_output_at_words(model: AutoModelForCausalLM, tok: AutoTokenizer, layer: int, context_templates: List[str], words: List[str], module_template: str, fact_token_strategy: str, track=None) -> Tuple[torch.Tensor]:
    word_repr_args = dict(model=model, tok=tok, layer=layer, module_template=module_template)
    if 'subject_' in fact_token_strategy and fact_token_strategy.index('subject_') == 0:
        context_info = dict(context_templates=context_templates, words=words)
        subtoken = fact_token_strategy[len('subject_'):]
        if track == 'out' or track == 'in':
            return repr_tools.get_reprs_at_word_tokens(track=track, subtoken=subtoken, **context_info, **word_repr_args)
        l_input, l_output = repr_tools.get_reprs_at_word_tokens(track='both', subtoken=subtoken, **context_info, **word_repr_args)
    elif fact_token_strategy == 'last':
        contexts = [tmp[i].replace('{}', words[i], 1) for i, tmp in enumerate(context_templates)]
        idxs = [[len(tok.encode(context)) - 1] for context in contexts]
        context_info = dict(contexts=contexts, idxs=idxs)
        if track == 'out' or track == 'in':
            return repr_tools.get_reprs_at_idxs(track=track, **context_info, **word_repr_args)
        l_input, l_output = repr_tools.get_reprs_at_idxs(track='both', **context_info, **word_repr_args)
    else:
        raise ValueError(f'fact_token={fact_token_strategy} not recognized')
    return (l_input.detach(), l_output.detach())


def find_fact_lookup_idx(prompt: str, subject: str, tok: AutoTokenizer, fact_token_strategy: str, verbose=True) -> int:
    ret = None
    if fact_token_strategy == 'last':
        ret = -1
    elif 'subject_' in fact_token_strategy and fact_token_strategy.index('subject_') == 0:
        ret = repr_tools.get_words_idxs_in_templates(tok=tok, context_templates=[prompt], words=[subject], subtoken=fact_token_strategy[len('subject_'):])[0][0]
    else:
        raise ValueError(f'fact_token={fact_token_strategy} not recognized')
    sentence = prompt.format(subject)
    if verbose:
        print(f'Lookup index found: {ret} | Sentence: {sentence} | Token:', tok.decode(tok(sentence)['input_ids'][ret]))
    return ret
