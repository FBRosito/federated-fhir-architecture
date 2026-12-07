"""GPU preflight: one Poisson DP-SGD round (AdamW and IVON) on the real
PubMedBERT PLMICDModel with synthetic notes (no FHIR), then a 2-client
precision-weighted merge applied back onto the model. Prints per-sample cost
so the ladder's wall-clock can be estimated before any multi-hour run.

    uv run python scripts/smoke_round.py [--n 64] [--batch 16]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from bayesian_lora.aggregation import merge_payloads
from bayesian_lora.payload import Payload
from bayesian_lora.training import BLoRATrainConfig, run_local_round

from ai_client.model_setup_bert import (
    ICD10MultiLabelDataset,
    get_bert_parameters,
    load_bert_model,
    set_bert_parameters,
)

WORDS = (
    "patient admitted with sepsis chest pain atrial fibrillation heart failure acute "
    "kidney injury pneumonia hypertension diabetes alcohol withdrawal syncope"
).split()


def synthetic(tokenizer, n: int, num_labels: int, seed: int) -> ICD10MultiLabelDataset:
    rng = np.random.default_rng(seed)
    texts = [" ".join(rng.choice(WORDS, size=400)) for _ in range(n)]
    labels = (rng.random((n, num_labels)) < 0.06).astype(int).tolist()
    return ICD10MultiLabelDataset(texts, labels, tokenizer, max_length=512)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--ivon-lr", type=float, default=0.2)
    parser.add_argument("--init-std", type=float, default=1e-3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    payloads = []
    for k, optimizer in enumerate(("adamw", "ivon")):
        model, tok = load_bert_model(num_labels=50)
        model.to(device)
        ds = synthetic(tok, args.n, 50, seed=k)
        cfg = BLoRATrainConfig(
            optimizer=optimizer,
            batch_size=args.batch,
            noise_multiplier=1.0,
            ivon_lr=args.ivon_lr,
            ivon_init_std=args.init_std,
        )
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        res = run_local_round(model, ds, cfg)
        dt = time.perf_counter() - t0
        samples = res.metrics["mean_logical_batch"] * res.steps
        peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0
        print(
            f"[{optimizer}] steps={res.steps} samples={samples:.0f} time={dt:.1f}s "
            f"({dt / max(samples, 1):.3f}s/sample) peak={peak:.0f}MiB loss={res.metrics['train_loss']:.4f} "
            f"clip_frac={res.metrics['clip_fraction']:.2f} pre_clip_norm={res.metrics['mean_pre_clip_norm']:.3f} "
            f"h_mean={res.metrics['h_mean']:.3e} h_std={res.metrics['h_std']:.3e} "
            f"tau_cv={res.metrics['tau_class_cv']:.3e}"
        )
        payloads.append(
            Payload(res.means, res.precisions, np.zeros(50, dtype=np.float32))
        )
        del model
        torch.cuda.empty_cache()

    merged = merge_payloads(
        payloads, [args.n, args.n], "coord_precision", "class_precision", prior=1e-4
    )
    model, _ = load_bert_model(num_labels=50)
    set_bert_parameters(model, merged.means)
    assert all(
        np.allclose(a, b) for a, b in zip(get_bert_parameters(model), merged.means)
    )
    assert all(np.all(np.isfinite(m)) for m in merged.means)
    print(
        f"merge OK: {len(merged.to_ndarrays())} arrays on the wire (P={len(merged.means)})"
    )


if __name__ == "__main__":
    main()
