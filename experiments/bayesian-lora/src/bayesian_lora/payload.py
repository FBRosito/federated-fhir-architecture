"""Wire format exchanged between BayesianLoRAClient and PrecisionWeightedFedProx.

Layout (both directions): ``[m_0..m_{P-1}, h_0..h_{P-1}, label_counts]`` where
``m`` follows ``ai_client.model_setup_bert.get_bert_parameters`` order (LoRA
tensors, then ``label_attention.weight``, ``classifier.weight``,
``classifier.bias``), ``h`` is the matching diagonal precision, and
``label_counts`` is a ``(num_labels,)`` vector (zeros when nothing is released).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_HEAD_TENSORS = 3


@dataclass
class Payload:
    means: list[np.ndarray]
    precisions: list[np.ndarray]
    label_counts: np.ndarray

    def __post_init__(self) -> None:
        if len(self.means) < N_HEAD_TENSORS:
            raise ValueError(
                f"need at least {N_HEAD_TENSORS} tensors, got {len(self.means)}"
            )
        if len(self.means) != len(self.precisions):
            raise ValueError(
                f"{len(self.means)} means vs {len(self.precisions)} precisions"
            )
        for i, (m, h) in enumerate(zip(self.means, self.precisions)):
            if m.shape != h.shape:
                raise ValueError(f"tensor {i}: mean {m.shape} vs precision {h.shape}")
        if self.label_counts.shape != (self.num_labels,):
            raise ValueError(
                f"label_counts shape {self.label_counts.shape} != ({self.num_labels},)"
            )
        u, w = self.means[-3], self.means[-2]
        if u.shape != w.shape or u.shape[0] != self.num_labels:
            raise ValueError(f"inconsistent head shapes {u.shape}, {w.shape}")

    @property
    def num_labels(self) -> int:
        return int(self.means[-1].shape[0])

    @property
    def n_lora(self) -> int:
        return len(self.means) - N_HEAD_TENSORS

    def to_ndarrays(self) -> list[np.ndarray]:
        return [*self.means, *self.precisions, self.label_counts]

    @classmethod
    def from_ndarrays(cls, arrays: list[np.ndarray]) -> Payload:
        if len(arrays) < 2 * N_HEAD_TENSORS + 1 or (len(arrays) - 1) % 2:
            raise ValueError(f"invalid payload length {len(arrays)} (expected 2P+1)")
        p = (len(arrays) - 1) // 2
        return cls(
            means=list(arrays[:p]),
            precisions=list(arrays[p : 2 * p]),
            label_counts=arrays[2 * p],
        )

    @classmethod
    def from_means(
        cls, means: list[np.ndarray], precision_fill: float = 1.0
    ) -> Payload:
        return cls(
            means=list(means),
            precisions=[
                np.full_like(m, precision_fill, dtype=np.float32) for m in means
            ],
            label_counts=np.zeros(means[-1].shape[0], dtype=np.float32),
        )
