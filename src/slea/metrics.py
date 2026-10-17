from __future__ import annotations

from typing import Optional
import torch
import torch.nn.functional as F
from .prompts import FEW_SHOT_PREFIXES, QA_SUFFIX
DEFAULT_FEW_SHOT_PREFIX = FEW_SHOT_PREFIXES["en"]
DEFAULT_QA_SUFFIX = QA_SUFFIX["en"]


def wrap_qa_prompt(prompt: str, use_few_shot: bool=True, lang: str=None) -> str:
    if not use_few_shot:
        return prompt
    prefix = FEW_SHOT_PREFIXES.get(lang, DEFAULT_FEW_SHOT_PREFIX) if lang else DEFAULT_FEW_SHOT_PREFIX
    q_start, a_end = QA_SUFFIX.get(lang, DEFAULT_QA_SUFFIX) if lang else DEFAULT_QA_SUFFIX
    return f'{prefix}{q_start}{prompt}{a_end}'


@torch.no_grad()
def compute_token_log_likelihood(model, tokenizer, prompt: str, target: str, device: Optional[str]=None) -> float:
    if device is None:
        device = next(model.parameters()).device
    prompt_ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)['input_ids'].to(device)
    target_ids = tokenizer(target, return_tensors='pt', add_special_tokens=False)['input_ids'].to(device)
    full_ids = torch.cat([prompt_ids, target_ids], dim=1)
    prompt_len = prompt_ids.shape[1]
    outputs = model(full_ids)
    logits = outputs.logits
    target_logits = logits[0, prompt_len - 1:prompt_len - 1 + target_ids.shape[1], :]
    target_log_probs = F.log_softmax(target_logits, dim=-1)
    token_log_probs = target_log_probs.gather(1, target_ids[0].unsqueeze(1)).squeeze(1)
    total_ll = token_log_probs.sum().item()
    return total_ll


@torch.no_grad()
def compute_target_score(model, tokenizer, prompt: str, target_new: str, target_true: str, device: Optional[str]=None) -> dict:
    ll_new = compute_token_log_likelihood(model, tokenizer, prompt, target_new, device)
    ll_true = compute_token_log_likelihood(model, tokenizer, prompt, target_true, device)
    return {'ll_new': ll_new, 'll_true': ll_true, 'success': ll_new > ll_true, 'margin': ll_new - ll_true}


def compute_efficacy(model, tokenizer, prompt: str, target_new: str, target_true: str, device: Optional[str]=None, use_few_shot: bool=True, lang: str=None) -> dict:
    wrapped_prompt = wrap_qa_prompt(prompt, use_few_shot=use_few_shot, lang=lang)
    score = compute_target_score(model, tokenizer, wrapped_prompt, target_new, target_true, device)
    return {'efficacy': 1.0 if score['success'] else 0.0, 'margin': score['margin'], 'll_new': score['ll_new'], 'll_true': score['ll_true']}


def compute_generality(model, tokenizer, paraphrase_prompts: list[str], target_new: str, target_true: str, device: Optional[str]=None, use_few_shot: bool=True, lang: str=None) -> dict:
    if not paraphrase_prompts:
        return {'generality': 0.0, 'per_prompt': []}
    per_prompt = []
    for pp in paraphrase_prompts:
        wrapped_pp = wrap_qa_prompt(pp, use_few_shot=use_few_shot, lang=lang)
        score = compute_target_score(model, tokenizer, wrapped_pp, target_new, target_true, device)
        per_prompt.append({'prompt': pp, 'success': score['success'], 'margin': score['margin']})
    successes = sum((1 for p in per_prompt if p['success']))
    generality = successes / len(per_prompt) if per_prompt else 0.0
    return {'generality': generality, 'per_prompt': per_prompt}


def compute_locality(model, tokenizer, neighborhood_prompts: list[str], pre_edit_predictions: list[str], device: Optional[str]=None, use_few_shot: bool=True, lang: str=None) -> dict:
    if not neighborhood_prompts:
        return {'locality': 1.0, 'per_prompt': []}
    if device is None:
        device = next(model.parameters()).device
    per_prompt = []
    for np_, pre_pred in zip(neighborhood_prompts, pre_edit_predictions):
        wrapped = wrap_qa_prompt(np_, use_few_shot=use_few_shot, lang=lang)
        prompt_ids = tokenizer(wrapped, return_tensors='pt', add_special_tokens=False)['input_ids'].to(device)
        outputs = model(prompt_ids)
        last_logits = outputs.logits[0, -1, :]
        predicted_token_id = last_logits.argmax().item()
        post_pred = tokenizer.decode([predicted_token_id], skip_special_tokens=True)
        preserved = post_pred.strip() == pre_pred.strip()
        per_prompt.append({'prompt': np_, 'pre_prediction': pre_pred, 'post_prediction': post_pred, 'preserved': preserved})
    preserved_count = sum((1 for p in per_prompt if p['preserved']))
    locality = preserved_count / len(per_prompt) if per_prompt else 1.0
    return {'locality': locality, 'per_prompt': per_prompt}


@torch.no_grad()
def capture_greedy_predictions(model, tokenizer, prompts: list[str], device: Optional[str]=None, use_few_shot: bool=True, lang: str=None) -> list[str]:
    if device is None:
        device = next(model.parameters()).device
    predictions = []
    for prompt in prompts:
        wrapped = wrap_qa_prompt(prompt, use_few_shot=use_few_shot, lang=lang)
        prompt_ids = tokenizer(wrapped, return_tensors='pt', add_special_tokens=False)['input_ids'].to(device)
        outputs = model(prompt_ids)
        last_logits = outputs.logits[0, -1, :]
        predicted_token_id = last_logits.argmax().item()
        pred_text = tokenizer.decode([predicted_token_id], skip_special_tokens=True)
        predictions.append(pred_text)
    return predictions
