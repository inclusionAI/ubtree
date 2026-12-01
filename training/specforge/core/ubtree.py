"""Candidate-renormalized forward KL used by UBTree joint training."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def candidate_restricted_forward_kl(teacher_logits, student_logits, temperature=1.0):
    """Per-position KL(target || selector), with teacher-only temperature.

    At T=0, ties share the limiting teacher mass uniformly. Neither the student
    logits nor the loss are temperature-scaled. The target is always detached.
    """
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if teacher_logits.shape != student_logits.shape:
        raise ValueError("teacher and student candidate logits must have equal shapes")
    with torch.no_grad():
        teacher = teacher_logits.float()
        if temperature == 0:
            probs = (teacher == teacher.amax(dim=-1, keepdim=True)).float()
            probs = probs / probs.sum(dim=-1, keepdim=True)
            log_probs = probs.clamp_min(torch.finfo(torch.float32).tiny).log()
        else:
            log_probs = F.log_softmax(teacher / temperature, dim=-1)
            probs = log_probs.exp()
    return (probs * (log_probs - F.log_softmax(student_logits.float(), dim=-1))).sum(-1)
