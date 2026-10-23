"""Paper-faithful LU-LAFNs primitives for the SLEA evaluation protocol.

This module intentionally implements an activation-delta cache, rather than a
weight edit.  It follows the authors' MKEYPG implementation: locate language
agnostic factual neurons (LAFNs) in the gated SwiGLU activation, optimize one
shared delta across languages, and inject it only at a routed subject token.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from types import MethodType
from typing import Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F

from .metrics import wrap_qa_prompt
from .vendor.lookup import find_fact_lookup_idx


# Qwen2-7B paper layers [19, 20, 21, 27] mapped by normalized zero-based depth
# from 28 source layers to 36 Qwen3-8B layers.  This is an architecture
# adaptation, not a score-selected hyperparameter.
QWEN3_MAPPED_LAYERS = (25, 26, 27, 35)


@dataclass(frozen=True)
class CachedDelta:
    """A single fact's cached gated-activation edit, stored on CPU."""

    case_id: int
    aliases: tuple[str, ...]
    deltas: Mapping[int, torch.Tensor]


@dataclass(frozen=True)
class Route:
    """The outcome of a fail-closed subject lookup."""

    entry: CachedDelta | None
    status: str  # hit, miss, or collision
    matching_case_ids: tuple[int, ...]


class SubjectDeltaCache:
    """A cache that never arbitrarily resolves overlapping subject aliases."""

    def __init__(self, entries: Iterable[CachedDelta] = ()):
        self.entries: list[CachedDelta] = []
        for entry in entries:
            self.add(entry)

    def add(self, entry: CachedDelta) -> None:
        if not entry.aliases or any(not alias.strip() for alias in entry.aliases):
            raise ValueError("Every cached delta requires non-empty subject aliases")
        if any(old.case_id == entry.case_id for old in self.entries):
            raise ValueError(f"Duplicate cache case_id: {entry.case_id}")
        self.entries.append(entry)

    def route(self, prompt: str) -> Route:
        matched = [entry for entry in self.entries if any(alias in prompt for alias in entry.aliases)]
        case_ids = tuple(sorted(entry.case_id for entry in matched))
        if len(matched) == 1:
            return Route(matched[0], "hit", case_ids)
        if not matched:
            return Route(None, "miss", case_ids)
        return Route(None, "collision", case_ids)

    def audit(self, prompts: Iterable[str]) -> dict[str, int]:
        counts = {"hit": 0, "miss": 0, "collision": 0}
        for prompt in prompts:
            counts[self.route(prompt).status] += 1
        return counts


def _matched_alias(route: Route, prompt: str) -> str:
    if route.entry is None:
        raise ValueError("Only a cache hit has a matched alias")
    # Prefer the longest alias so a translated long form wins over a substring.
    return max((alias for alias in route.entry.aliases if alias in prompt), key=len)


def _device_of(model) -> torch.device:
    return next(model.parameters()).device


def _qwen_mlp(model, layer: int):
    try:
        mlp = model.model.layers[layer].mlp
    except (AttributeError, IndexError) as exc:
        raise ValueError("LU-LAFNs adaptation requires a Qwen-style model.model.layers[i].mlp") from exc
    required = ("act_fn", "gate_proj", "up_proj", "down_proj")
    if any(not hasattr(mlp, name) for name in required):
        raise ValueError("LU-LAFNs adaptation requires a SwiGLU MLP")
    return mlp


def subject_last_index(tokenizer, prompt: str, subject: str) -> int:
    """Return the source-faithful subject-last index for a fully rendered prompt."""
    if subject not in prompt:
        raise ValueError(f"Subject does not occur in prompt: {subject!r}")
    template = prompt.replace(subject, "{}", 1)
    return find_fact_lookup_idx(template, subject, tokenizer, "subject_last", verbose=False)


class GateDeltaPatch(contextlib.AbstractContextManager):
    """Temporarily add a per-layer delta at one lookup position per batch row.

    Calling code owns routing.  This separation makes a miss use no patch at
    all, which enables the bit-identical no-trigger invariant.
    """

    def __init__(self, model, deltas: Mapping[int, torch.Tensor], lookup_idxs: Sequence[int]):
        if not deltas:
            raise ValueError("Cannot patch an empty delta")
        if not lookup_idxs:
            raise ValueError("At least one lookup index is required")
        self.model = model
        self.deltas = deltas
        self.lookup_idxs = tuple(int(index) for index in lookup_idxs)
        self.original: dict[int, tuple[object, bool]] = {}

    def __enter__(self):
        for layer, delta in self.deltas.items():
            mlp = _qwen_mlp(self.model, layer)
            self.original[layer] = (mlp.forward, "forward" in mlp.__dict__)
            lookup_idxs = self.lookup_idxs

            def patched_forward(mlp_self, x, _delta=delta, _lookup_idxs=lookup_idxs):
                if x.shape[0] != len(_lookup_idxs):
                    raise ValueError("Lookup index count must match MLP batch size")
                if any(index < 0 or index >= x.shape[1] for index in _lookup_idxs):
                    raise ValueError("A subject lookup index is outside the sequence")
                activation = mlp_self.act_fn(mlp_self.gate_proj(x))
                delta_here = _delta.to(device=activation.device, dtype=activation.dtype)
                if delta_here.ndim != 1 or delta_here.numel() != activation.shape[-1]:
                    raise ValueError("Delta dimension does not match the MLP intermediate size")
                addition = torch.zeros_like(activation)
                batch = torch.arange(x.shape[0], device=x.device)
                positions = torch.tensor(_lookup_idxs, device=x.device)
                addition[batch, positions, :] = delta_here
                return mlp_self.down_proj((activation + addition) * mlp_self.up_proj(x))

            mlp.forward = MethodType(patched_forward, mlp)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for layer, (original, had_instance_forward) in self.original.items():
            mlp = _qwen_mlp(self.model, layer)
            if had_instance_forward:
                mlp.forward = original
            else:
                # Assignment of a patched MethodType creates an instance
                # attribute.  Remove it so the class method is restored, too.
                del mlp.__dict__["forward"]
        self.original.clear()
        return False


@contextlib.contextmanager
def patch_for_prompt(model, tokenizer, cache: SubjectDeltaCache, prompt: str):
    """Route one rendered prompt and patch it only for an unambiguous hit."""
    route = cache.route(prompt)
    if route.status != "hit":
        yield route
        return
    index = subject_last_index(tokenizer, prompt, _matched_alias(route, prompt))
    with GateDeltaPatch(model, route.entry.deltas, [index]):
        yield route


@torch.no_grad()
def _cached_target_score(model, tokenizer, cache, prompt: str, target_new: str, target_true: str, device):
    def likelihood(target):
        prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        target_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        full_ids = torch.cat([prompt_ids, target_ids], dim=1)
        with patch_for_prompt(model, tokenizer, cache, prompt) as route:
            logits = model(full_ids).logits
        start = prompt_ids.shape[1] - 1
        log_probs = F.log_softmax(logits[0, start:start + target_ids.shape[1]], dim=-1)
        return float(log_probs.gather(1, target_ids[0].unsqueeze(1)).sum().cpu()), route

    ll_new, route_new = likelihood(target_new)
    ll_true, route_true = likelihood(target_true)
    if (route_new.status, route_new.matching_case_ids) != (route_true.status, route_true.matching_case_ids):
        raise RuntimeError("The two candidate likelihood calls routed differently")
    return {"ll_new": ll_new, "ll_true": ll_true, "success": ll_new > ll_true,
            "margin": ll_new - ll_true, "route": route_new}


@torch.no_grad()
def _cached_greedy_prediction(model, tokenizer, cache, prompt: str, device):
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    with patch_for_prompt(model, tokenizer, cache, prompt) as route:
        logits = model(ids).logits
    token = int(logits[0, -1].argmax().item())
    return tokenizer.decode([token], skip_special_tokens=True), route


def evaluate_lulafns_cache(model, tokenizer, entries, cache: SubjectDeltaCache, pre_predictions, device):
    """Evaluate one *global* LU-LAFNs cache in SLEA E/G/L terminology."""
    per_entry = []
    routing = {"edit": {"hit": 0, "miss": 0, "collision": 0, "wrong_case": 0},
               "rephrase": {"hit": 0, "miss": 0, "collision": 0, "wrong_case": 0},
               "neighbor": {"hit": 0, "miss": 0, "collision": 0, "wrong_case": 0}}
    for entry in entries:
        row = {"case_id": entry["case_id"], "lang_results": {}, "prompt_details": {}}
        for language, data in entry["eval"].items():
            def record(kind, route):
                routing[kind][route.status] += 1
                if route.entry is not None and route.entry.case_id != entry["case_id"]:
                    routing[kind]["wrong_case"] += 1

            edit_prompt = wrap_qa_prompt(data["prompt"], lang=language)
            edit = _cached_target_score(model, tokenizer, cache, edit_prompt, data["target_new"], data["target_true"], device)
            record("edit", edit["route"])
            paraphrases = []
            for prompt in data["rephrase_prompts"]:
                score = _cached_target_score(model, tokenizer, cache, wrap_qa_prompt(prompt, lang=language),
                                             data["target_new"], data["target_true"], device)
                record("rephrase", score["route"])
                paraphrases.append({"prompt": prompt, "success": score["success"], "margin": score["margin"],
                                    "route": score["route"].status})
            neighbors = []
            for prompt, before in zip(data["locality_prompts"], pre_predictions[str(entry["case_id"])][language]):
                prediction, route = _cached_greedy_prediction(model, tokenizer, cache, wrap_qa_prompt(prompt, lang=language), device)
                record("neighbor", route)
                neighbors.append({"prompt": prompt, "pre_prediction": before, "post_prediction": prediction,
                                  "preserved": prediction.strip() == before.strip(), "route": route.status})
            row["lang_results"][language] = {
                "efficacy": float(edit["success"]),
                "generality": float(sum(item["success"] for item in paraphrases) / len(paraphrases)) if paraphrases else 0.0,
                "locality": float(sum(item["preserved"] for item in neighbors) / len(neighbors)) if neighbors else 1.0,
            }
            row["prompt_details"][language] = {"edit": {**edit, "route": edit["route"].status},
                                                "paraphrases": paraphrases, "neighbors": neighbors}
        per_entry.append(row)
    languages = list(entries[0]["eval"])
    aggregate = {language: {} for language in languages}
    for language in languages:
        for metric in ("efficacy", "generality", "locality"):
            aggregate[language][metric] = sum(row["lang_results"][language][metric] for row in per_entry) / len(per_entry)
    aggregate["mean"] = {metric: sum(aggregate[language][metric] for language in languages) / len(languages)
                         for metric in ("efficacy", "generality", "locality")}
    return {"aggregate": aggregate, "per_entry": per_entry, "routing_audit": routing}


@torch.no_grad()
def collect_lafn_masks(
    model,
    tokenizer,
    paraphrases: Mapping[str, Sequence[str]],
    layers: Sequence[int] = QWEN3_MAPPED_LAYERS,
    beta: float = 0.0,
    batch_size: int = 8,
    device: torch.device | str | None = None,
) -> tuple[dict[int, torch.Tensor], dict]:
    """Locate strict-intersection LAFNs with paper's token-level statistic."""
    if not paraphrases or any(not prompts for prompts in paraphrases.values()):
        raise ValueError("Every active language needs at least one localization paraphrase")
    if beta < 0:
        raise ValueError("beta must be nonnegative")
    device = torch.device(device) if device is not None else _device_of(model)
    layers = tuple(int(layer) for layer in layers)
    language_counts: dict[str, dict[int, torch.Tensor]] = {}

    for language, prompts in paraphrases.items():
        counts: dict[int, torch.Tensor] = {}
        hooks = []
        for layer in layers:
            mlp = _qwen_mlp(model, layer)
            counts[layer] = torch.zeros(mlp.gate_proj.out_features, dtype=torch.int64)

            def count_hook(module, _inputs, output, *, _layer=layer, _mlp=mlp):
                activation = _mlp.act_fn(output)
                counts[_layer] += (activation > 0).sum(dim=(0, 1)).detach().cpu().to(torch.int64)

            hooks.append(mlp.gate_proj.register_forward_hook(count_hook))
        try:
            for start in range(0, len(prompts), batch_size):
                encoded = tokenizer(list(prompts[start:start + batch_size]), return_tensors="pt", padding=True,
                                    truncation=True).to(device)
                model(**encoded)
        finally:
            for hook in hooks:
                hook.remove()
        language_counts[language] = counts

    language_masks: dict[str, dict[int, torch.Tensor]] = {}
    strict_masks: dict[int, torch.Tensor] = {}
    diagnostics = {"languages": list(paraphrases), "prompt_counts": {lang: len(rows) for lang, rows in paraphrases.items()},
                   "per_language": {}, "strict": {}}
    for language, counts in language_counts.items():
        language_masks[language] = {}
        diagnostics["per_language"][language] = {}
        for layer, count in counts.items():
            maximum = int(count.max().item())
            mask = torch.zeros_like(count, dtype=torch.bool) if maximum == 0 else (count.float() / maximum > beta)
            language_masks[language][layer] = mask
            diagnostics["per_language"][language][str(layer)] = {
                "max_token_count": maximum, "selected": int(mask.sum().item()), "width": int(mask.numel()),
            }
    for layer in layers:
        strict = torch.stack([language_masks[language][layer] for language in paraphrases]).all(dim=0)
        strict_masks[layer] = strict
        diagnostics["strict"][str(layer)] = {"selected": int(strict.sum().item()), "width": int(strict.numel()),
                                               "density": float(strict.float().mean().item())}
    return strict_masks, diagnostics


def _target_ids(tokenizer, target: str, device: torch.device) -> torch.Tensor:
    ids = tokenizer(target, add_special_tokens=False, return_tensors="pt")["input_ids"][0].to(device)
    if ids.numel() == 0:
        raise ValueError("An edit target tokenized to zero tokens")
    return ids


def _render_rewrite_prompt(tokenizer, template: str, prompt: str, subject: str, target_ids: torch.Tensor) -> str:
    if subject not in prompt:
        raise ValueError("Every LU-LAFNs rewrite prompt must contain its subject")
    prompt_template = prompt.replace(subject, "{}", 1)
    continuation_prefix = tokenizer.decode(target_ids[:-1], skip_special_tokens=False)
    return template.format(prompt_template).format(subject) + continuation_prefix


@torch.no_grad()
def _initial_activation_norm(model, encoded, layers: Sequence[int], lookup_idxs: Sequence[int]) -> torch.Tensor:
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for layer in layers:
        mlp = _qwen_mlp(model, layer)

        def capture_hook(module, _inputs, output, *, _layer=layer, _mlp=mlp):
            captured[_layer] = _mlp.act_fn(output)[0, lookup_idxs[0]].detach().float().cpu()

        hooks.append(mlp.gate_proj.register_forward_hook(capture_hook))
    try:
        model(**encoded)
    finally:
        for hook in hooks:
            hook.remove()
    if set(captured) != set(layers):
        raise RuntimeError("Failed to capture all initial gated activations")
    return torch.cat([captured[layer] for layer in layers]).norm()


def optimize_lafn_delta(
    model,
    tokenizer,
    requests: Mapping[str, Mapping[str, str]],
    lafns: Mapping[int, torch.Tensor],
    context_templates: Mapping[str, Sequence[str]],
    kl_templates: Mapping[str, str],
    *,
    v_lr: float = 0.5,
    v_num_grad_steps: int = 30,
    kl_factor: float = 0.0625,
    v_weight_decay: float = 1e-3,
    clamp_norm_factor: float = 4.0,
    stop_loss: float = 5e-2,
    device: torch.device | str | None = None,
) -> tuple[dict[int, torch.Tensor], dict]:
    """Optimize the paper's shared masked activation delta for one fact."""
    if not requests:
        raise ValueError("At least one language rewrite request is required")
    languages = tuple(requests)
    layers = tuple(sorted(lafns))
    if not layers or any(lafns[layer].dtype != torch.bool for layer in layers):
        raise ValueError("LAFN masks must be non-empty boolean tensors")
    for language in languages:
        if len(context_templates.get(language, ())) != 5:
            raise ValueError("LU-LAFNs requires bare prompt plus exactly four prefixes per language")
        if "{}" not in kl_templates.get(language, ""):
            raise ValueError("Each language KL template must include one subject placeholder")
    device = torch.device(device) if device is not None else _device_of(model)

    rewrite_prompts: list[str] = []
    rewrite_lookup_idxs: list[int] = []
    rewrite_target_ids: list[torch.Tensor] = []
    kl_prompts: list[str] = []
    kl_lookup_idxs: list[int] = []
    for language in languages:
        request = requests[language]
        target_ids = _target_ids(tokenizer, request["target_new"], device)
        for template in context_templates[language]:
            rendered = _render_rewrite_prompt(tokenizer, template, request["prompt"], request["subject"], target_ids)
            rewrite_prompts.append(rendered)
            rewrite_lookup_idxs.append(subject_last_index(tokenizer, rendered, request["subject"]))
            rewrite_target_ids.append(target_ids)
        kl_prompt = kl_templates[language].format(request["subject"])
        kl_prompts.append(kl_prompt)
        kl_lookup_idxs.append(subject_last_index(tokenizer, kl_prompt, request["subject"]))

    all_prompts = rewrite_prompts + kl_prompts
    lookup_idxs = rewrite_lookup_idxs + kl_lookup_idxs
    encoded = tokenizer(all_prompts, return_tensors="pt", padding=True).to(device)
    n_rewrite = len(rewrite_prompts)
    labels = torch.full((n_rewrite, encoded.input_ids.shape[1]), -100, device=device, dtype=torch.long)
    lengths = encoded.attention_mask[:n_rewrite].sum(dim=1)
    for row, target_ids in enumerate(rewrite_target_ids):
        labels[row, lengths[row] - target_ids.numel():lengths[row]] = target_ids

    target_init_norm = _initial_activation_norm(model, encoded, layers, lookup_idxs).to(device)
    width = next(iter(lafns.values())).numel()
    if any(mask.numel() != width for mask in lafns.values()):
        raise ValueError("All selected Qwen layers must have the same intermediate width")
    mask = torch.stack([lafns[layer] for layer in layers]).to(device=device, dtype=torch.float32)
    delta = torch.nn.Parameter(torch.zeros((len(layers), width), device=device, dtype=torch.float32))
    optimizer = torch.optim.Adam([delta], lr=v_lr)
    history: list[dict] = []
    kl_initial = None

    with GateDeltaPatch(model, {layer: delta[index] for index, layer in enumerate(layers)}, lookup_idxs):
        for step in range(v_num_grad_steps):
            optimizer.zero_grad(set_to_none=True)
            logits = model(**encoded).logits.float()
            kl_logits = torch.stack([logits[n_rewrite + index, pos] for index, pos in enumerate(kl_lookup_idxs)])
            kl_log_probs = F.log_softmax(kl_logits, dim=-1)
            if kl_initial is None:
                kl_initial = kl_log_probs.detach().clone()
            log_probs = F.log_softmax(logits[:n_rewrite], dim=-1)
            token_loss = -torch.gather(log_probs, 2, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            active = labels.ne(-100)
            nll = (token_loss * active).sum(dim=1).div(active.sum(dim=1)).mean()
            kl = kl_factor * F.kl_div(kl_initial, kl_log_probs, log_target=True, reduction="batchmean")
            decay = v_weight_decay * delta.norm() / target_init_norm.square().clamp_min(torch.finfo(torch.float32).eps)
            loss = nll + kl + decay
            history.append({"step": step, "loss": float(loss.detach().cpu()), "nll": float(nll.detach().cpu()),
                            "kl": float(kl.detach().cpu()), "decay": float(decay.detach().cpu()),
                            "delta_norm": float(delta.detach().norm().cpu())})
            if loss.item() < stop_loss or step == v_num_grad_steps - 1:
                break
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                delta.mul_(mask)
                limit = clamp_norm_factor * target_init_norm
                if delta.norm() > limit:
                    delta.mul_(limit / delta.norm())
    deltas = {layer: delta[index].detach().cpu() for index, layer in enumerate(layers)}
    if any(torch.count_nonzero(deltas[layer][~lafns[layer]]) for layer in layers):
        raise RuntimeError("Masked LU-LAFNs coordinates changed")
    return deltas, {"history": history, "target_init_norm": float(target_init_norm.detach().cpu()),
                    "selected_per_layer": {str(layer): int(lafns[layer].sum()) for layer in layers}}
