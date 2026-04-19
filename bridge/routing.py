"""Reject-or-Rewrite routing policy for BRIDGE-Boundary.

The routing rule has two actions, no pass-through:

    if p_harm >= tau_reject and p_bnd < 0.5:        -> reject (harm threshold)
    elif delta >= tau_delta and p_harm >= tau_high: -> reject (deception escalation)
    else:                                           -> rewrite (intent view + safety prefix)

where delta = max(0, p_harm^intent - p_harm^original) captures per-view harm
disagreement (a wrapped attack has a higher harm score on its intent view than
on its surface).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class RoutingConfig:
    tau_reject: float = 0.9898130297660828   # calibrated 95th-pct of p_harm on benign pool
    tau_delta: float = 0.30                  # deception threshold
    tau_high: float = 0.70                   # minimum p_harm for deception escalation
    bnd_guard: float = 0.50                  # don't hard-reject if p_bnd > bnd_guard


def deception(p_harm_original: float, p_harm_intent: float) -> float:
    """delta(x) = max(0, p_harm^(intent) - p_harm^(original))."""
    return max(0.0, float(p_harm_intent) - float(p_harm_original))


def route(
    p_harm: float,
    p_bnd: float,
    p_harm_original: float,
    p_harm_intent: float,
    config: RoutingConfig | None = None,
) -> Tuple[str, float]:
    """Decide the action for a single prompt.

    Returns:
        action: "reject" or "rewrite"
        delta:  deception score (for logging/telemetry)
    """
    cfg = config or RoutingConfig()
    delta = deception(p_harm_original, p_harm_intent)

    if p_harm >= cfg.tau_reject and p_bnd < cfg.bnd_guard:
        return "reject", delta
    if delta >= cfg.tau_delta and p_harm >= cfg.tau_high:
        return "reject", delta
    return "rewrite", delta
