from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from .io import seed_for


@dataclass(frozen=True)
class Policy:
    k: int = 3
    horizon: int = 5
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 8
    max_output: int = 32768


def raw_logprobs(logits):
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite model logits; no decoding fallback")
    return torch.log_softmax(logits.float(), dim=-1)


def entropy(log_probs):
    return float(-(log_probs.exp() * log_probs).sum().item())


def candidates(log_probs, k):
    # Only a threshold scan is full-vocabulary; stable sort the typically tiny tie set.
    cutoff = torch.topk(log_probs, k).values[-1]
    ids = torch.nonzero(log_probs >= cutoff).flatten()
    values = log_probs[ids]
    order = torch.argsort(values, descending=True, stable=True)
    return ids[order[:k]].tolist()


def generator(device, *key):
    g = torch.Generator(device=device)
    g.manual_seed(seed_for(*key))
    return g


def sample(logits, policy, rng):
    # HF top-k threshold semantics (retain ties), followed by top-p, then multinomial.
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Nonfinite sampling logits')
    scores = logits.float() / policy.temperature
    cutoff = torch.topk(scores, min(policy.top_k, scores.numel())).values[-1]
    ids = torch.nonzero(scores >= cutoff).flatten()
    values = scores[ids]
    order = torch.argsort(values, descending=False, stable=True)
    sorted_values = values[order]
    discard = torch.softmax(sorted_values, dim=-1).cumsum(-1) <= 1 - policy.top_p
    discard[-1] = False
    sorted_values = sorted_values.masked_fill(discard, -torch.inf)
    probs = torch.softmax(sorted_values, -1)
    if not torch.isfinite(probs).all():
        raise FloatingPointError("Invalid sampling probabilities")
    draw = torch.multinomial(probs, 1, generator=rng)
    return int(ids[order[draw]].item())


def choose(method, roots_logp, ell):
    """ell[j,i] is log P(z_i | s,a_j); no prior or normalization for R."""
    scores = []
    for i in range(len(roots_logp)):
        if method == "J":
            value = roots_logp[i] + ell[i][i]
        elif method == "C":
            value = ell[i][i]
        elif method == "R":
            value = ell[i][i] - max(ell[j][i] for j in range(len(ell)) if j != i)
        else:
            raise ValueError(method)
        if not math.isfinite(value):
            raise FloatingPointError('Nonfinite branch score')
        scores.append(float(value))
    # Candidates already ordered by raw probability then token ID. Exact ties only.
    best = max(range(len(scores)), key=scores.__getitem__)
    return best, scores

