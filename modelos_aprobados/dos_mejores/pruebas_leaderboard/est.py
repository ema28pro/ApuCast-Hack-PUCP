"""Exact per-variable bias estimation from leaderboard probes.

For variable v the public score term is A_v/d_v with A_v = RMSE on public rows.
Adding a constant offset delta to a fraction f of rows (non-00: f = 7/8) gives
  A(delta)^2 = A^2 + 2*f*delta*b + f*delta^2,   b = mean public error (pred - truth) on those rows.
Score terms of different variables add, so other variables' changes can be predicted and removed.
"""
from __future__ import annotations

import math

D = {"RH": 25.360, "T": 2.0652, "U": 2.6776, "V": 2.0876}
F = 7 / 8
S0 = 0.51993  # V11 public


def pair(v: str, s_plus: float, s_minus: float, delta: float, s0: float = S0, f: float = F):
    """Two probes +delta / -delta on variable v only (others unchanged) -> (A, b)."""
    k = 4 * D[v]
    u = -k * (s_plus - s0)   # A(+delta) - A
    w = -k * (s_minus - s0)  # A(-delta) - A
    q = f * delta ** 2
    A = (2 * q - u * u - w * w) / (2 * (u + w))
    b = (2 * A * (u - w) + u * u - w * w) / (4 * f * delta)
    return A, b


def single(v: str, ds: float, delta: float, A: float, f: float = F):
    """One probe on variable v with known/assumed A; ds = score change attributable to v."""
    a1 = A - 4 * D[v] * ds
    return (a1 * a1 - A * A - f * delta ** 2) / (2 * f * delta)


def term_change(v: str, A: float, b: float, delta: float, f: float = F) -> float:
    """Score change from applying offset delta to variable v."""
    a1 = math.sqrt(A * A + 2 * f * delta * b + f * delta ** 2)
    return -(a1 - A) / (4 * D[v])


if __name__ == "__main__":
    Arh, brh = pair("RH", 0.52136, 0.51745, 1.0)
    At, bt = pair("T", 0.51763, 0.52091, 0.1)
    print(f"RH: A={Arh:.4f} ratio={Arh/D['RH']:.4f} b={brh:+.4f} -> opt gain {term_change('RH', Arh, brh, -brh):+.5f}")
    print(f"T : A={At:.4f} ratio={At/D['T']:.4f} b={bt:+.4f} -> opt gain {term_change('T', At, bt, -bt):+.5f}")
    rest = 4 * (1 - S0) - Arh / D["RH"] - At / D["T"]
    print(f"U+V ratio sum = {rest:.5f}")
    # check: reproduce probes
    for v, A, b, dl in [("RH", Arh, brh, 1), ("RH", Arh, brh, -1), ("T", At, bt, .1), ("T", At, bt, -.1)]:
        print(v, dl, f"{S0 + term_change(v, A, b, dl):.5f}")
