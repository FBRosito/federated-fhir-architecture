#!/usr/bin/env python3
"""
renyi_group_composition.py
---------------------------
CLI wrapper printing the RDP group-composition privacy analysis for the
HERALD silo table. The accounting itself (group_composed_epsilon,
DEFAULT_ALPHAS) now lives in adaptive_clipping.accounting -- moved there so
it is importable as a proper library call from outside this experiment
(notably by experiments/privacy-cost's equalization operator E) and
re-exported here unchanged so this module's own CLI and
tests/test_renyi_group_composition.py keep working without modification.

Usage:
    cd experiments/adaptive-clipping && uv run python -m analysis.renyi_group_composition
"""

from __future__ import annotations

from adaptive_clipping.accounting import DEFAULT_ALPHAS, group_composed_epsilon

__all__ = ["DEFAULT_ALPHAS", "group_composed_epsilon"]


def main() -> None:
    """Print the RDP group-composition privacy analysis for the HERALD silo table."""
    G = 13
    delta = 1e-5
    silos = [
        (0, 155, 1550),
        (1, 150, 1508),
        (2, 151, 1518),
        (3, 152, 1527),
        (4, 149, 1492),
    ]
    R = 20

    for sigma in (1.0, 2.0):
        print(f"=== sigma={sigma} (G={G}) ===")
        epsilons = []
        for silo, k, n in silos:
            q = k / n
            steps = k * R
            eps, alpha = group_composed_epsilon(q, sigma, steps, delta, n_groups=G)
            epsilons.append(eps)
            print(
                f"  silo{silo}: q={q:.4f} steps={steps} -> eps={eps:.4f} (alpha={alpha})"
            )
        mean_eps = sum(epsilons) / len(epsilons)
        print(
            f"  mean={mean_eps:.4f}  range=[{min(epsilons):.4f}, {max(epsilons):.4f}]"
        )
        print()


if __name__ == "__main__":
    main()
