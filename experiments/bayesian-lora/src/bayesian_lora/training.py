"""Local round: Poisson DP-SGD (dp_batch) driving AdamW or IVON.

With IVON, the whole logical batch (per-sample backward + clip + one noise
draw + post-noise prox) runs inside ``opt.sampled_params(train=True)``, so
IVON's ``avg_grad`` / ``avg_nxg`` statistics are computed from the privatized
gradient and IVON's own (data-independent) weight perturbation only: m and h
are DP post-processing. The KL/prior term is IVON's ``weight_decay``, applied
inside ``step()`` after privatization.
"""

from __future__ import annotations

import contextlib
import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from bayesian_lora.accounting import sample_rate as _sample_rate
from bayesian_lora.accounting import steps_per_round
from bayesian_lora.dp_batch import DPBatchPrivatizer, poisson_sample_indices
from peft import get_peft_model_state_dict
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

log = logging.getLogger(__name__)


@dataclass
class BLoRATrainConfig:
    optimizer: str = "ivon"
    batch_size: int = 64
    noise_multiplier: float = 1.0
    max_grad_norm: float = 1.0
    epochs_per_round: float = 1.0
    proximal_mu: float = 0.01
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    ivon_lr: float = 0.2
    ivon_init_std: float = 1e-3
    ivon_hess_init: float | None = None
    ivon_ess: float | None = None
    ivon_beta2: float = 0.999
    ivon_weight_decay: float = 1e-4
    ivon_clip_radius: float = 1e-3
    lr_scale: float = 1.0
    use_amp: bool = True


@dataclass
class RoundResult:
    means: list[np.ndarray]
    precisions: list[np.ndarray]
    num_examples: int
    steps: int
    sample_rate: float
    metrics: dict[str, float] = field(default_factory=dict)


def wire_parameters(model: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    """Trainable parameters in exactly ``get_bert_parameters`` order."""
    by_key: dict[str, torch.nn.Parameter] = {}
    for name, p in model.encoder.named_parameters():
        if "lora_" in name:
            by_key[name.replace(".default", "")] = p
    wire: list[tuple[str, torch.nn.Parameter]] = []
    for key in get_peft_model_state_dict(model.encoder):
        if key not in by_key:
            raise KeyError(f"LoRA state key {key!r} has no matching parameter")
        wire.append((key, by_key[key]))
    wire += [
        ("label_attention.weight", model.label_attention.weight),
        ("classifier.weight", model.classifier.weight),
        ("classifier.bias", model.classifier.bias),
    ]
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if trainable != {id(p) for _, p in wire}:
        raise ValueError(
            "trainable parameters differ from the wire set "
            "(FL_LORA_MODE must be 'standard' for this experiment)"
        )
    return wire


def _split_flat(
    flat: torch.Tensor, params: list[torch.nn.Parameter]
) -> list[np.ndarray]:
    out, offset = [], 0
    for p in params:
        out.append(
            flat[offset : offset + p.numel()]
            .view(p.shape)
            .detach()
            .float()
            .cpu()
            .numpy()
            .copy()
        )
        offset += p.numel()
    return out


def ivon_hess_init(cfg: BLoRATrainConfig, ess: float) -> float:
    """h0 such that the initial posterior std is ``ivon_init_std``: 1/sqrt(ess (h0 + wd))."""
    if cfg.ivon_hess_init is not None:
        return cfg.ivon_hess_init
    return max(1.0 / (ess * cfg.ivon_init_std**2) - cfg.ivon_weight_decay, 1e-8)


def _build_optimizer(cfg: BLoRATrainConfig, params, n: int, global_precisions):
    if cfg.optimizer == "ivon":
        from ivon import IVON

        ess = float(cfg.ivon_ess if cfg.ivon_ess is not None else n)
        opt = IVON(
            params,
            lr=cfg.ivon_lr * cfg.lr_scale,
            ess=ess,
            hess_init=ivon_hess_init(cfg, ess),
            beta2=cfg.ivon_beta2,
            weight_decay=cfg.ivon_weight_decay,
            clip_radius=cfg.ivon_clip_radius,
            mc_samples=1,
        )
        if global_precisions is not None:
            flat = torch.cat(
                [
                    torch.as_tensor(h, dtype=torch.float32).flatten()
                    for h in global_precisions
                ]
            ).to(params[0].device)
            if (
                flat.numel() == opt.param_groups[0]["hess"].numel()
                and torch.isfinite(flat).all()
            ):
                opt.param_groups[0]["hess"].copy_(flat.clamp_min(1e-12))
        return opt
    if cfg.optimizer == "adamw":
        return AdamW(
            params,
            lr=cfg.learning_rate * cfg.lr_scale,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


def run_local_round(
    model: torch.nn.Module,
    dataset: Any,
    cfg: BLoRATrainConfig,
    global_precisions: list[np.ndarray] | None = None,
    noise_generator: torch.Generator | None = None,
    sampling_generator: torch.Generator | None = None,
) -> RoundResult:
    wire = wire_parameters(model)
    params = [p for _, p in wire]
    device = params[0].device
    n = len(dataset)
    if n == 0:
        raise ValueError("empty dataset")
    q = _sample_rate(n, cfg.batch_size)
    expected_b = q * n
    steps = steps_per_round(n, cfg.batch_size, cfg.epochs_per_round)

    refs = [p.detach().float().clone() for p in params] if cfg.proximal_mu > 0 else None
    privatizer = DPBatchPrivatizer(
        params, cfg.max_grad_norm, cfg.noise_multiplier, expected_b, noise_generator
    )
    opt = _build_optimizer(cfg, params, n, global_precisions)
    is_ivon = cfg.optimizer == "ivon"
    scheduler = None
    warmup_steps = max(1, int(steps * cfg.warmup_ratio))
    if not is_ivon:
        scheduler = CosineAnnealingLR(
            opt,
            T_max=max(1, steps - warmup_steps),
            eta_min=cfg.learning_rate * cfg.lr_scale * 0.1,
        )

    amp = cfg.use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    model.train()
    losses: list[float] = []
    batch_sizes: list[int] = []
    skipped = 0

    for step in range(steps):
        idx = poisson_sample_indices(n, q, sampling_generator)
        batch_sizes.append(int(idx.numel()))
        privatizer.clear_grads()
        ctx = opt.sampled_params(train=True) if is_ivon else contextlib.nullcontext()
        with ctx:
            for i in idx.tolist():
                item = dataset[i]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    out = model(
                        input_ids=item["input_ids"].unsqueeze(0).to(device),
                        attention_mask=item["attention_mask"].unsqueeze(0).to(device),
                        labels=item["labels"].unsqueeze(0).to(device),
                    )
                loss = out["loss"]
                if not math.isfinite(float(loss)):
                    skipped += 1
                    privatizer.clear_grads()
                else:
                    loss.backward()
                    losses.append(float(loss))
                privatizer.accumulate_sample()
            privatizer.finalize(refs, cfg.proximal_mu)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if scheduler is not None and step >= warmup_steps:
            scheduler.step()

    means = [p.detach().float().cpu().numpy().copy() for p in params]
    if is_ivon:
        precisions = _split_flat(opt.param_groups[0]["hess"], params)
    else:
        precisions = [np.ones_like(m, dtype=np.float32) for m in means]

    norms = (
        np.asarray(privatizer.sample_norms) if privatizer.sample_norms else np.zeros(1)
    )
    h_all = np.concatenate([h.ravel() for h in precisions])
    tau = class_precision(precisions, cfg.ivon_weight_decay if is_ivon else 0.0)
    metrics = {
        "train_loss": float(np.mean(losses)) if losses else float("nan"),
        "dp_steps_this_round": float(steps),
        "dp_sample_rate": q,
        "dp_noise_draws": float(privatizer.noise_draws),
        "mean_logical_batch": float(np.mean(batch_sizes)),
        "mean_pre_clip_norm": float(norms.mean()),
        "clip_fraction": float((norms > cfg.max_grad_norm).mean()),
        "skipped_nonfinite": float(skipped),
        "h_mean": float(h_all.mean()),
        "h_std": float(h_all.std()),
        "h_min": float(h_all.min()),
        "h_max": float(h_all.max()),
        "tau_class_cv": float(tau.std() / max(tau.mean(), 1e-30)),
    }
    return RoundResult(means, precisions, n, steps, q, metrics)


def class_precision(precisions: list[np.ndarray], prior: float = 0.0) -> np.ndarray:
    u, w, b = precisions[-3], precisions[-2], precisions[-1]
    total = (u + prior).sum(axis=1) + (w + prior).sum(axis=1) + (b + prior)
    return total / (u.shape[1] + w.shape[1] + 1)
