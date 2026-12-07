# Bayesian LoRA — variational LoRA under Poisson DP-SGD (HERALD)

Isolated experiment on top of [HERALD](../../README.md): no file outside this directory is modified. It tests whether the Micro-F1 collapse of DP-SGD (0.108–0.131 vs. 0.315 non-private) comes from the batch-1 noisy step rather than the long tail, and whether a variational LoRA (IVON) with precision-weighted aggregation and leakage-safe post-processing recovers utility at matched ε.

## Privacy model

The (ε, δ) guarantee comes **only** from DP-SGD with Poisson subsampling (`q = B/n`):

- each sampled example is backpropagated alone, and its likelihood (BCE) gradient is clipped to `C`
- one `N(0, σ²C²I)` draw is added per logical batch, and the sum is divided by `B = qn`
- the FedProx gradient is added after the noise, and so is the KL/prior term (IVON `weight_decay`)

IVON's mean `m` and Hessian `h` are computed from the privatized gradient and IVON's own data-independent weight noise, so they are DP post-processing. Posterior sampling is **not** used as a privacy mechanism.

ε is the record-level RDP of the subsampled Gaussian (Opacus, same α grid as `ai_client`), averaged over silos as the base client reports it. When a stage releases DP label counts (`dp_histogram` prior, `dp_counts` aggregation), it adds one Gaussian release (L2 clip `BLORA_COUNTS_CLIP`, noise multiplier `BLORA_COUNTS_SIGMA`) composed in RDP. `bayesian-lora-plan` calibrates σ so each stage hits the regime's ε.

| Regime | Target ε | Note |
|---|---|---|
| `legacy_parity` | 412.22 | E0 under the legacy accountant (per-silo `_compute_cumulative_epsilon`, mean over silos) |
| `eps6.7` | 6.7 | |
| `eps2.42` | 2.4214 | DP-LoRA / FFA-LoRA / Dual LoRA budget |

## Ladder

| Stage | Trainer | Split | Prior | LoRA agg | Head agg | Post-proc |
|---|---|---|---|---|---|---|
| `e0` | legacy `train_bert_one_round` (batch 1, σ=0.4508) | 80/20 | – | uniform | uniform | – |
| `e1_b64`, `e1_b128` | Poisson DP-SGD + AdamW | 70/10/20 | – | uniform | uniform | – |
| `e2` | Poisson DP-SGD + AdamW | 70/10/20 | log-odds | uniform | uniform | – |
| `e3` | Poisson DP-SGD + IVON | 70/10/20 | log-odds | uniform | uniform | – |
| `e4_ivon` | Poisson DP-SGD + IVON | 70/10/20 | log-odds | coord_precision | class_precision (h_IVON) | – |
| `e4_counts` | Poisson DP-SGD + IVON | 70/10/20 | log-odds | coord_precision | dp_counts | – |
| `e5` | as `e4_ivon` | 70/10/20 | log-odds | coord_precision | class_precision | per-class thresholds + sibling rules |

The 70/10/20 split takes the legacy 80/20 split first, so the **test set is identical to the legacy eval set**, and then carves `val` out of the training 80%.

Metrics:
- `micro_f1` / `macro_f1`: global threshold tuned on `val`, applied to `test`.
- `legacy_*`: the original protocol (threshold tuned on the evaluated set itself), kept only for comparability.
- `pp_*`: E5 post-processing.

Thresholds and sibling rules are fitted on each silo's own `val` and never released.

Prior: `e2`–`e5` default to `BLORA_PRIOR=dp_histogram` (accounted). To get ε = 0 for the prior, set `BLORA_PRIOR=public_json` and `BLORA_PRIOR_PATH` to a JSON `{code: prevalence}` taken from a **cited public source**. No such table is shipped here.

## Wire format

`[m_0..m_{P-1}, h_0..h_{P-1}, label_counts]`, with `P = n_lora + 3` and the `m` order matching `get_bert_parameters`. Server→client uses the same layout: the returned `h` is the n_k-weighted mean of the client `h`'s and warm-starts IVON's Hessian.

## Known limitation: h_IVON under DP noise

Per coordinate, the DP noise variance `(σC/B)²` (~1e-3 at σ≈2, B=64) dwarfs the gradient signal (~1e-6), so IVON's curvature estimate barely moves from `h0`. In the GPU smoke test the class-precision spread `tau_class_cv` was ~1e-7, so `class_precision` / `coord_precision` collapse to FedAvg. Every round logs `tau_class_cv`, `h_mean` and `h_std` so this can be checked on real runs. `e4_counts` is the high-SNR alternative.

## Setup and tests

```bash
cd experiments/bayesian-lora
uv sync
uv run pytest                              # CPU, no model download
uv run python scripts/smoke_round.py       # GPU preflight on real PubMedBERT (synthetic notes)
```

## Running

The FHIR server and ETL load must already be up (`make up-infra` at repo root). Port: `BLORA_PORT` (default 9096).

```bash
bash scripts/run_stage.sh e3 eps2.42 0                       # one run
bash scripts/run_ladder.sh                                    # full ladder (10 seeds)
SEEDS="0 1 2" REGIMES="eps2.42" bash scripts/run_ladder.sh e1_b64 e3 e4_ivon e4_counts e5
```

Logs go to `logs/<stage>_<regime>_seed<k>/<silo>/round_XXX.jsonl` (merged fit + eval metrics), and the resolved environment to `logs/<tag>_plan.env`.

Cost: about 0.03 s per sampled example on an RTX 3060. With `BLORA_EPOCHS_PER_ROUND=1` that is roughly 1.5 h per run (5 silos, 20 rounds, serialised by the GPU lock), so the full ladder (220 runs) takes about 2 weeks of GPU time.
