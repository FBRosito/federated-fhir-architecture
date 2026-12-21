"""Poisson-subsampled DP-SGD with logical-batch accumulation.

One logical step: each example is included independently with probability
``q = B/n``; every included example is backpropagated alone and its gradient
(likelihood term only) is clipped to L2 norm ``C`` and added to a buffer; a
single draw of ``N(0, sigma^2 C^2 I)`` is added to the buffer sum, which is then
divided by the expected batch size ``B = q n``. Data-independent terms (FedProx
proximal gradient; the KL/prior term lives in the optimizer's weight decay) are
added only after the noise. This is exactly the mechanism analysed by Opacus's
subsampled-Gaussian RDP accountant with ``sample_rate=q``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def poisson_sample_indices(
    n: int, sample_rate: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    if not 0.0 < sample_rate <= 1.0:
        raise ValueError(f"sample_rate must be in (0, 1], got {sample_rate}")
    mask = torch.rand(n, generator=generator) < sample_rate
    return mask.nonzero(as_tuple=True)[0]


class DPBatchPrivatizer:
    def __init__(
        self,
        params: Sequence[torch.nn.Parameter],
        max_grad_norm: float,
        noise_multiplier: float,
        expected_batch_size: float,
        generator: torch.Generator | None = None,
    ) -> None:
        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be > 0")
        if noise_multiplier < 0:
            raise ValueError("noise_multiplier must be >= 0")
        if expected_batch_size <= 0:
            raise ValueError("expected_batch_size must be > 0")
        self.params = list(params)
        self.max_grad_norm = float(max_grad_norm)
        self.noise_multiplier = float(noise_multiplier)
        self.expected_batch_size = float(expected_batch_size)
        self.generator = generator
        self._sum = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.num_samples = 0
        self.noise_draws = 0
        self.sample_norms: list[float] = []

    def clear_grads(self) -> None:
        for p in self.params:
            p.grad = None

    def accumulate_sample(self) -> float:
        grads = [
            p.grad.detach().float() if p.grad is not None else torch.zeros_like(s)
            for p, s in zip(self.params, self._sum)
        ]
        norm = torch.sqrt(sum(g.pow(2).sum() for g in grads))
        scale = torch.clamp(self.max_grad_norm / (norm + 1e-12), max=1.0)
        for s, g in zip(self._sum, grads):
            s.add_(g * scale)
        self.clear_grads()
        self.num_samples += 1
        value = float(norm)
        self.sample_norms.append(value)
        return value

    def finalize(
        self,
        prox_refs: Sequence[torch.Tensor] | None = None,
        proximal_mu: float = 0.0,
    ) -> None:
        std = self.noise_multiplier * self.max_grad_norm
        with torch.no_grad():
            for i, (p, s) in enumerate(zip(self.params, self._sum)):
                if std > 0:
                    noise = torch.normal(
                        0.0,
                        std,
                        size=s.shape,
                        generator=self.generator,
                        device=s.device,
                    )
                    s.add_(noise)
                grad = s / self.expected_batch_size
                if proximal_mu > 0.0 and prox_refs is not None:
                    grad = grad + proximal_mu * (p.detach().float() - prox_refs[i])
                p.grad = grad.to(p.dtype)
                s.zero_()
        self.noise_draws += 1
        self.num_samples = 0
