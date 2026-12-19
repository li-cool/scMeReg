from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import torch


SCAI_OFFICIAL_DEFAULTS = {
    "s": 0.25,
    "alpha": 1.0,
    "lambda_": 100000.0,
    "gamma": 1.0,
}


def classify_scai_parameters(parameters: Mapping[str, float]) -> str:
    required = set(SCAI_OFFICIAL_DEFAULTS)
    if set(parameters) != required:
        raise ValueError("scAI parameter set must contain {}".format(sorted(required)))
    if all(
        np.isclose(float(parameters[name]), expected, rtol=0.0, atol=0.0)
        for name, expected in SCAI_OFFICIAL_DEFAULTS.items()
    ):
        return "official run_scAI API defaults"
    return "explicit non-default parameters"


def run_scai_multiplicative_updates(
    x1: np.ndarray,
    x2: np.ndarray,
    *,
    rank: int,
    seed: int,
    iterations: int = 500,
    s: float = 0.25,
    alpha: float = 1.0,
    lambda_: float = 100000.0,
    gamma: float = 1.0,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    initial: Optional[Mapping[str, np.ndarray]] = None,
    return_full_state: bool = False,
    diagnostic_interval: int = 10,
) -> dict:
    """Faithful tensor implementation of scAI's official Python updates.

    The update order and equations follow ``inst/scAImodel_py.py`` from the
    official scAI repository.  GPU execution and float32 are optional execution
    adaptations; float64 on CPU can be used to audit numerical parity.
    """

    x1_array = np.asarray(x1)
    x2_array = np.asarray(x2)
    if x1_array.ndim != 2 or x2_array.ndim != 2:
        raise ValueError("scAI inputs must be feature-by-cell matrices")
    if x1_array.shape[1] != x2_array.shape[1]:
        raise ValueError("scAI inputs must contain the same number of cells")
    if rank < 2 or iterations < 1:
        raise ValueError("rank must be >=2 and iterations must be >=1")
    if not np.isfinite(x1_array).all() or not np.isfinite(x2_array).all():
        raise ValueError("scAI inputs contain non-finite values")
    if np.min(x1_array, initial=0) < 0 or np.min(x2_array, initial=0) < 0:
        raise ValueError("scAI inputs must be non-negative")

    p, n_cells = x1_array.shape
    q = x2_array.shape[0]
    rng = np.random.RandomState(seed)

    def initialized(name: str, shape: tuple[int, ...], binary: bool = False):
        if initial is not None and name in initial:
            value = np.asarray(initial[name])
            if value.shape != shape:
                raise ValueError(
                    "initial {} has shape {}, expected {}".format(
                        name, value.shape, shape
                    )
                )
        elif binary:
            value = rng.binomial(1, s, size=shape)
        else:
            value = rng.rand(*shape)
        return torch.as_tensor(value, dtype=dtype, device=device).clone()

    x1_tensor = torch.as_tensor(x1_array, dtype=dtype, device=device)
    x2_tensor = torch.as_tensor(x2_array, dtype=dtype, device=device)
    w1 = initialized("W1", (p, rank))
    w2 = initialized("W2", (q, rank))
    h = initialized("H", (rank, n_cells))
    z = initialized("Z", (n_cells, n_cells))
    r = initialized("R", (n_cells, n_cells), binary=True)
    epsilon = torch.finfo(dtype).tiny
    ones = torch.ones((rank, rank), dtype=dtype, device=device)
    diagnostics = []

    with torch.no_grad():
        xtx2 = x2_tensor.T @ x2_tensor
        for iteration in range(1, iterations + 1):
            previous_h = h.clone() if (
                iteration == 1
                or iteration == iterations
                or iteration % diagnostic_interval == 0
            ) else None

            h = h / h.sum(dim=1, keepdim=True)
            hht = h @ h.T
            x1ht = x1_tensor @ h.T
            w1hht = w1 @ hht
            w1 = w1 * x1ht / (w1hht + epsilon)

            zr = z * r
            zrht = zr @ h.T
            x2zrht = x2_tensor @ zrht
            w2hht = w2 @ hht
            w2 = w2 * x2zrht / (w2hht + epsilon)

            w1tx1 = w1.T @ x1_tensor
            w2tx2 = w2.T @ x2_tensor
            w2tx2zr = w2tx2 @ zr
            hzz_t = h @ (z + z.T)
            w1tw1 = w1.T @ w1
            w2tw2 = w2.T @ w2
            h = h * (
                alpha * w1tx1 + w2tx2zr + lambda_ * hzz_t
            ) / (
                (
                    alpha * w1tw1
                    + w2tw2
                    + 2.0 * lambda_ * hht
                    + gamma * ones
                )
                @ h
                + epsilon
            )

            hth = h.T @ h
            x2tw2h = w2tx2.T @ h
            rx2tw2h = r * x2tw2h
            xtx2zr = xtx2 @ zr
            xtx2zrr = xtx2zr * r
            z = z * (rx2tw2h + lambda_ * hth) / (
                xtx2zrr + lambda_ * z + epsilon
            )

            if previous_h is not None:
                relative_h_change = torch.linalg.vector_norm(
                    h - previous_h
                ) / (torch.linalg.vector_norm(previous_h) + epsilon)
                diagnostics.append(
                    {
                        "iteration": iteration,
                        "relative_h_change": float(relative_h_change.cpu()),
                        "h_minimum": float(h.min().cpu()),
                        "h_maximum": float(h.max().cpu()),
                        "finite": bool(torch.isfinite(h).all().cpu()),
                    }
                )
            if not torch.isfinite(h).all() or not torch.isfinite(z).all():
                raise FloatingPointError(
                    "non-finite scAI state at iteration {}".format(iteration)
                )

    result = {
        "embedding": h.T.detach().cpu().numpy(),
        "diagnostics": diagnostics,
        "actual_iterations": iterations,
    }
    if return_full_state:
        result["W1"] = w1.detach().cpu().numpy()
        result["W2"] = w2.detach().cpu().numpy()
        result["H"] = h.detach().cpu().numpy()
        result["Z"] = z.detach().cpu().numpy()
        result["R"] = r.detach().cpu().numpy()
    return result
