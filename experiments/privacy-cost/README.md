# Privacy-cost accounting

Library for comparing DP methods in HERALD **at equal privacy cost**. It computes ε for a training configuration without running any training, and finds the noise multiplier σ that makes a method spend exactly a target ε\*.

## Components

- `privacy_cost.accountant`
  - `MethodConfig` describes one DP configuration: σ, rounds, δ, and either `sample_rate`/`steps_per_round` or per-silo `(k, n)` pairs, plus the accountant to use.
  - `epsilon(config)` returns its ε under one of three accountants:
    - `rdp`: record-level DP-SGD, Opacus `RDPAccountant`. With `silos`, it is the mean of the per-silo ε, as the FL client reports it.
    - `rdp_group_composed`: per-layer clipping with `n_groups` independent Gaussian releases per step; RDP adds across groups (`adaptive_clipping.accounting`).
    - `client_level`: one non-subsampled Gaussian release per round on the aggregate (`client_level_epsilon`).
- `privacy_cost.equalize.equalize(template, eps_star)` bisects on σ, keeping every other accounting input fixed, until ε(σ) = ε\* within tolerance.
- `privacy_cost.registry.save_equalization_map` writes the original → equalized configuration mapping to JSON.
- `privacy_cost.live_silos.silos_for_equalization(url, q)` measures the per-silo train-split sizes `n` live from the FHIR server and derives `k = max(1, int(n q))`, the same formula the DP-SGD path uses.

## Setup and tests

```bash
cd experiments/privacy-cost
uv sync
uv run pytest
```

`test_live_silos.py` mocks the FHIR fetch, so no server is needed.

## Example

```python
from privacy_cost import MethodConfig, equalize

template = MethodConfig(
    method="fedprox_dpsgd",
    sigma=1.0,
    rounds=20,
    silos=((155, 1550), (150, 1508), (151, 1518), (152, 1527), (149, 1492)),
)
cfg, eps = equalize(template, eps_star=8.0)
print(cfg.sigma, eps)
```
