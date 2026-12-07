"""
client.py
---------
BayesianLoRAClient — extends ai_client.fl_client.FHIRFederatedClient (BERT
backend only) with the bayesian-lora ladder. Every exchange uses the
``payload.Payload`` layout ``[m, h, label_counts]``; the base package is not
modified.

Environment variables (beyond everything ai_client.fl_client already reads):
    BLORA_TRAINER           legacy | dpsgd | ivon          (default: ivon)
    BLORA_SPLIT             legacy | three_way             (default: three_way)
    BLORA_BATCH_SIZE        expected logical batch B       (default: 64)
    BLORA_EPOCHS_PER_ROUND  local epochs per round         (default: 1.0)
    BLORA_PRIOR             none | public_json | dp_histogram (default: none)
    BLORA_PRIOR_PATH        JSON {code: prevalence} for public_json
    BLORA_HEAD_AGG          uniform | class_precision | dp_counts (counts released iff dp_counts)
    BLORA_COUNTS_SIGMA      noise multiplier of the label-count release (default: 10.0)
    BLORA_COUNTS_CLIP       L2 clip of each record's label vector       (default: 3.0)
    BLORA_POSTPROCESS       0 | 1 — per-class thresholds + sibling rules on val
    BLORA_IVON_LR / BLORA_IVON_INIT_STD / BLORA_IVON_BETA2 / BLORA_IVON_WD / BLORA_IVON_CLIP_RADIUS
    BLORA_IVON_HESS_INIT / BLORA_IVON_ESS  optional overrides (default: derived from INIT_STD / ess = n_train)
    FL_SEED                 seeds torch/numpy/random at process start
"""

from __future__ import annotations

import json
import logging
import os
import random

import flwr as fl
import numpy as np
import torch
from bayesian_lora.accounting import PoissonAccountant
from bayesian_lora.payload import Payload
from bayesian_lora.postprocess import Split, score_report
from bayesian_lora.priors import (
    apply_bias_prior,
    label_matrix,
    load_public_prevalence,
    log_odds_bias,
    noisy_label_counts,
    prevalence_from_counts,
)
from bayesian_lora.training import BLoRATrainConfig, ivon_hess_init, run_local_round
from flwr.client import ClientApp, start_client
from flwr.common import Context, NDArrays, Scalar
from torch.utils.data import DataLoader

from ai_client.fl_client import (
    _BATCH_SIZE,
    _DP_SUBSAMPLE_RATE,
    _FHIR_URL,
    _FL_ADDRESS,
    _MAX_GRAD_NORM,
    _MAX_SEQ_LEN,
    _MODEL_NAME,
    _NOISE_MULTIPLIER,
    _PARTITION_ID,
    _TARGET_DELTA,
    FHIRFederatedClient,
    _compute_cumulative_epsilon,
    _gpu_lock,
    _stratified_split,
    verify_effective_learning_rate,
)

log = logging.getLogger(__name__)

_TRAINER = os.getenv("BLORA_TRAINER", "ivon").lower()
_SPLIT = os.getenv("BLORA_SPLIT", "three_way").lower()
_LOGICAL_BATCH = int(os.getenv("BLORA_BATCH_SIZE", "64"))
_EPOCHS_PER_ROUND = float(os.getenv("BLORA_EPOCHS_PER_ROUND", "1.0"))
_PRIOR = os.getenv("BLORA_PRIOR", "none").lower()
_PRIOR_PATH = os.getenv("BLORA_PRIOR_PATH", "")
_HEAD_AGG = os.getenv("BLORA_HEAD_AGG", "uniform").lower()
_COUNTS_SIGMA = float(os.getenv("BLORA_COUNTS_SIGMA", "10.0"))
_COUNTS_CLIP = float(os.getenv("BLORA_COUNTS_CLIP", "3.0"))
_POSTPROCESS = os.getenv("BLORA_POSTPROCESS", "0") == "1"
_IVON_LR = float(os.getenv("BLORA_IVON_LR", "0.2"))
_IVON_INIT_STD = float(os.getenv("BLORA_IVON_INIT_STD", "1e-3"))
_IVON_HESS_INIT = (
    float(os.environ["BLORA_IVON_HESS_INIT"])
    if os.getenv("BLORA_IVON_HESS_INIT")
    else None
)
_IVON_ESS = float(os.environ["BLORA_IVON_ESS"]) if os.getenv("BLORA_IVON_ESS") else None
_IVON_BETA2 = float(os.getenv("BLORA_IVON_BETA2", "0.999"))
_IVON_WD = float(os.getenv("BLORA_IVON_WD", "1e-4"))
_IVON_CLIP_RADIUS = float(os.getenv("BLORA_IVON_CLIP_RADIUS", "1e-3"))
_BASE_LR = float(os.getenv("FL_LEARNING_RATE", "2e-4"))
_FL_SEED = int(os.getenv("FL_SEED", "42"))

TRAINERS = ("legacy", "dpsgd", "ivon")
SPLITS = ("legacy", "three_way")
PRIORS = ("none", "public_json", "dp_histogram")


class BayesianLoRAClient(FHIRFederatedClient):
    def __init__(
        self,
        *args,
        trainer: str = _TRAINER,
        split: str = _SPLIT,
        prior: str = _PRIOR,
        head_agg: str = _HEAD_AGG,
        postprocess: bool = _POSTPROCESS,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if self._backend != "bert":
            raise ValueError("bayesian-lora requires MODEL_BACKEND=bert")
        if os.getenv("FL_LORA_MODE", "standard").lower() != "standard":
            raise ValueError("bayesian-lora requires FL_LORA_MODE=standard")
        if trainer not in TRAINERS or split not in SPLITS or prior not in PRIORS:
            raise ValueError(
                f"invalid config trainer={trainer} split={split} prior={prior}"
            )
        if trainer == "legacy" and split != "legacy":
            log.warning(
                "legacy trainer with three_way split: E0 is no longer an exact reproduction"
            )
        self.trainer = trainer
        self.split = split
        self.prior = prior
        self.head_agg = head_agg
        self.postprocess = postprocess
        self._val_examples: list | None = None
        self._noisy_counts: np.ndarray | None = None
        self._accountant: PoissonAccountant | None = None
        self._counts_released = False

    @property
    def _releases_counts(self) -> bool:
        return self.head_agg == "dp_counts" or self.prior == "dp_histogram"

    def _ensure_data(self) -> None:
        if self._train_examples is not None:
            return
        super()._ensure_data()
        if self.split == "three_way" and self._train_examples:
            train, val = _stratified_split(
                self._train_examples, train_ratio=0.875, seed=43
            )
            self._train_examples, self._val_examples = train, val
            log.info(
                "three_way split: train=%d val=%d test=%d",
                len(train),
                len(val),
                len(self._eval_examples or []),
            )

    def _label_counts(self, num_labels: int) -> np.ndarray:
        if not self._releases_counts:
            return np.zeros(num_labels, dtype=np.float32)
        if self._noisy_counts is None:
            y = label_matrix(
                self._train_examples or [], self._label_index or {}, num_labels
            )
            self._noisy_counts = noisy_label_counts(y, _COUNTS_SIGMA, _COUNTS_CLIP)
            self._counts_released = True
            log.info(
                "Released DP label counts once (sigma=%.2f, clip=%.2f)",
                _COUNTS_SIGMA,
                _COUNTS_CLIP,
            )
        return self._noisy_counts

    def _apply_prior(self, num_labels: int) -> None:
        if self.prior == "none":
            return
        if self.prior == "public_json":
            if not _PRIOR_PATH or not os.path.exists(_PRIOR_PATH):
                raise FileNotFoundError(
                    "BLORA_PRIOR=public_json needs BLORA_PRIOR_PATH"
                )
            prev = load_public_prevalence(
                _PRIOR_PATH, self._label_index or {}, num_labels
            )
        else:
            counts = self._label_counts(num_labels)
            prev = prevalence_from_counts(counts, len(self._train_examples or []))
        apply_bias_prior(self._model, log_odds_bias(prev))
        log.info("Classifier bias initialised from %s prior", self.prior)

    def get_parameters(self, config: dict[str, Scalar]) -> NDArrays:
        from ai_client.model_setup_bert import get_bert_parameters

        self._ensure_data()
        with _gpu_lock():
            self._load_model()
            num_labels = self._model.num_labels
            self._apply_prior(num_labels)
            means = get_bert_parameters(self._model)
            self._unload_model()
        fill = 1.0
        if self.trainer == "ivon":
            cfg = self._train_config(0.0, 1.0)
            fill = ivon_hess_init(
                cfg, cfg.ivon_ess or float(max(len(self._train_examples or []), 1))
            )
        payload = Payload.from_means(means, precision_fill=fill)
        payload.label_counts = self._label_counts(num_labels)
        return payload.to_ndarrays()

    def _train_config(self, proximal_mu: float, lr_scale: float) -> BLoRATrainConfig:
        return BLoRATrainConfig(
            optimizer="ivon" if self.trainer == "ivon" else "adamw",
            batch_size=_LOGICAL_BATCH,
            noise_multiplier=_NOISE_MULTIPLIER,
            max_grad_norm=_MAX_GRAD_NORM,
            epochs_per_round=_EPOCHS_PER_ROUND,
            proximal_mu=proximal_mu,
            learning_rate=_BASE_LR,
            ivon_lr=_IVON_LR,
            ivon_init_std=_IVON_INIT_STD,
            ivon_hess_init=_IVON_HESS_INIT,
            ivon_ess=_IVON_ESS,
            ivon_beta2=_IVON_BETA2,
            ivon_weight_decay=_IVON_WD,
            ivon_clip_radius=_IVON_CLIP_RADIUS,
            lr_scale=lr_scale,
        )

    def _fit_legacy(self, means, proximal_mu, learning_rate, num_epochs):
        from ai_client.model_setup_bert import BertTrainingConfig, train_bert_one_round

        cfg = BertTrainingConfig(
            learning_rate=learning_rate,
            num_epochs=num_epochs,
            gradient_accum_steps=8,
            batch_size=_BATCH_SIZE,
            proximal_mu=proximal_mu,
            noise_multiplier=_NOISE_MULTIPLIER,
            max_grad_norm=_MAX_GRAD_NORM,
            target_delta=_TARGET_DELTA,
            dp_subsample_rate=_DP_SUBSAMPLE_RATE,
        )
        params, n, metrics = train_bert_one_round(
            model=self._model,
            tokenizer=self._tokenizer,
            examples=self._train_examples,
            label_index=self._label_index or {},
            train_cfg=cfg,
            max_length=self.max_length,
        )
        return Payload.from_means(params), n, metrics

    def _fit_blora(self, global_payload: Payload, proximal_mu: float, lr_scale: float):
        from ai_client.model_setup_bert import build_bert_dataset

        dataset = build_bert_dataset(
            self._train_examples,
            self._label_index or {},
            self._tokenizer,
            self.max_length,
            num_labels=self._model.num_labels,
        )
        cfg = self._train_config(proximal_mu, lr_scale)
        result = run_local_round(
            self._model,
            dataset,
            cfg,
            global_precisions=(
                global_payload.precisions if cfg.optimizer == "ivon" else None
            ),
        )
        payload = Payload(
            result.means, result.precisions, self._label_counts(self._model.num_labels)
        )
        return payload, result.num_examples, result.metrics

    def fit(
        self, parameters: NDArrays, config: dict[str, Scalar]
    ) -> tuple[NDArrays, int, dict[str, Scalar]]:
        from ai_client.model_setup_bert import set_bert_parameters

        server_round = int(config.get("server_round", 0))
        proximal_mu = float(config.get("proximal_mu", 0.01))
        learning_rate = float(config.get("learning_rate", _BASE_LR))
        num_epochs = int(config.get("num_epochs", 1))
        verify_effective_learning_rate(server_round, learning_rate)
        lr_scale = learning_rate / _BASE_LR if _BASE_LR > 0 else 1.0

        global_payload = Payload.from_ndarrays(parameters)
        self._ensure_data()
        if not self._train_examples:
            log.warning("No training data — returning global payload unchanged.")
            return global_payload.to_ndarrays(), 1, {"train_loss": float("nan")}

        with _gpu_lock():
            self._load_model()
            set_bert_parameters(self._model, global_payload.means)
            if self.trainer == "legacy":
                payload, n, metrics = self._fit_legacy(
                    global_payload.means, proximal_mu, learning_rate, num_epochs
                )
            else:
                payload, n, metrics = self._fit_blora(
                    global_payload, proximal_mu, lr_scale
                )
            self._unload_model()

        metrics = {
            k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))
        }
        metrics.update(self._epsilon_metrics(metrics))
        metrics["server_round"] = float(server_round)
        metrics["partition_id"] = float(self.partition_id)
        metrics["proximal_mu"] = proximal_mu
        log.info(
            "fit round %d | silo=%d | trainer=%s | n=%d | loss=%.4f | eps=%.4f",
            server_round,
            self.partition_id,
            self.trainer,
            n,
            metrics.get("train_loss", float("nan")),
            metrics.get("epsilon_cumulative", float("nan")),
        )
        return payload.to_ndarrays(), n, metrics

    def _epsilon_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        steps = int(metrics.pop("dp_steps_this_round", 0))
        metrics.pop("dp_epsilon", None)
        if steps <= 0 or _NOISE_MULTIPLIER <= 0:
            return {}
        if self.trainer == "legacy":
            self._dp_total_steps += steps
            q = float(metrics.get("dp_sample_rate", 1.0))
            eps = _compute_cumulative_epsilon(
                _NOISE_MULTIPLIER, q, self._dp_total_steps, _TARGET_DELTA
            )
            return {
                "epsilon_cumulative": round(eps, 4),
                "dp_total_steps": float(self._dp_total_steps),
            }
        if self._accountant is None:
            self._accountant = PoissonAccountant(
                noise_multiplier=_NOISE_MULTIPLIER,
                sample_rate=float(metrics["dp_sample_rate"]),
                delta=_TARGET_DELTA,
            )
        self._accountant.step(steps)
        if self._counts_released and not self._accountant.counts_releases:
            self._accountant.record_counts_release(_COUNTS_SIGMA)
        return {
            "epsilon_cumulative": round(self._accountant.get_epsilon(), 4),
            "dp_total_steps": float(self._accountant.total_steps),
            "dp_noise_multiplier": _NOISE_MULTIPLIER,
            "dp_counts_released": float(self._counts_released),
        }

    def _scores(self, examples) -> tuple[np.ndarray, np.ndarray, float]:
        from ai_client.model_setup_bert import build_bert_dataset

        ds = build_bert_dataset(
            examples,
            self._label_index or {},
            self._tokenizer,
            self.max_length,
            num_labels=self._model.num_labels,
        )
        dl = DataLoader(ds, batch_size=_BATCH_SIZE, shuffle=False)
        device = next(self._model.parameters()).device
        amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
        self._model.eval()
        logits, labels, total_loss = [], [], 0.0
        with torch.no_grad():
            for batch in dl:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    out = self._model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                        labels=batch["labels"].to(device),
                    )
                logits.append(out["logits"].float().cpu())
                labels.append(batch["labels"].float().cpu())
                total_loss += float(out["loss"])
        y_score = torch.sigmoid(torch.cat(logits)).numpy()
        return torch.cat(labels).numpy(), y_score, total_loss / max(len(dl), 1)

    def evaluate(
        self, parameters: NDArrays, config: dict[str, Scalar]
    ) -> tuple[float, int, dict[str, Scalar]]:
        from ai_client.model_setup_bert import set_bert_parameters

        server_round = int(config.get("server_round", 0))
        payload = Payload.from_ndarrays(parameters)
        self._ensure_data()
        if not self._eval_examples:
            return 0.0, 1, {"eval_loss": 0.0}

        with _gpu_lock():
            self._load_model()
            set_bert_parameters(self._model, payload.means)
            y_test, s_test, loss = self._scores(self._eval_examples)
            val = None
            if self._val_examples:
                y_val, s_val, _ = self._scores(self._val_examples)
                val = Split("val", y_val, s_val)
            self._unload_model()

        report = score_report(
            Split("test", y_test, s_test),
            val=val,
            label_index=self._label_index,
            postprocess=self.postprocess and val is not None,
        )
        report["eval_loss"] = loss
        report["server_round"] = float(server_round)
        report["partition_id"] = float(self.partition_id)
        if "micro_f1" not in report:
            report["micro_f1"] = report["legacy_micro_f1"]
        log.info(
            "evaluate round %d | silo=%d | %s",
            server_round,
            self.partition_id,
            json.dumps(report),
        )
        return float(loss), len(self._eval_examples), report


def client_fn(context: Context) -> fl.client.Client:
    """ClientApp factory: build this silo's client from run/node config."""
    partition_id = int(context.node_config.get("partition-id", _PARTITION_ID))
    return BayesianLoRAClient(partition_id=partition_id).to_client()


app = ClientApp(client_fn=client_fn)


def main() -> None:
    """Legacy ``start_client`` entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    torch.manual_seed(_FL_SEED)
    np.random.seed(_FL_SEED)
    random.seed(_FL_SEED)
    log.info(
        "=== bayesian-lora client | partition=%d | trainer=%s | split=%s | B=%d | "
        "prior=%s | head_agg=%s | pp=%s | seed=%d ===",
        _PARTITION_ID,
        _TRAINER,
        _SPLIT,
        _LOGICAL_BATCH,
        _PRIOR,
        _HEAD_AGG,
        _POSTPROCESS,
        _FL_SEED,
    )
    client = BayesianLoRAClient(
        fhir_url=_FHIR_URL,
        model_name=_MODEL_NAME,
        partition_id=_PARTITION_ID,
        max_length=_MAX_SEQ_LEN,
    )
    start_client(
        server_address=_FL_ADDRESS,
        client=client.to_client(),
        grpc_max_message_length=512 * 1024 * 1024,
        insecure=True,
    )


if __name__ == "__main__":
    main()
