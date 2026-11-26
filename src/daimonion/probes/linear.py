"""L2-regularised logistic-regression probe, solved on the GPU.

Objective (identical to scikit-learn's ``LogisticRegression(penalty="l2", C=C)`` on standardised
features, intercept unpenalised)::

    minimise  sum_i log(1 + exp(-y_i * (w . x_i + b)))  +  ||w||^2 / (2 C)

Features are standardised with the *training* mean and standard deviation, which are stored with the
probe so the exact same transform is applied at prediction time. Solved with full-batch L-BFGS in
float64 for reproducibility; a parity test checks agreement with scikit-learn.

Inputs may be NumPy arrays or torch tensors. Passing a tensor that is already on the GPU avoids
re-transferring the same feature matrix for each of the many fits a nested cross-validation makes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

ArrayLike = npt.NDArray[np.floating] | torch.Tensor


@dataclass(frozen=True)
class ProbeState:
    mean: npt.NDArray[np.float64]
    scale: npt.NDArray[np.float64]
    weight: npt.NDArray[np.float64]
    bias: float
    C: float
    converged: bool
    iterations: int


class LogisticProbe:
    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 500,
        tol: float | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """``dtype=float32`` is ~3x faster on consumer GPUs (slow float64) and was measured to give
        the same held-out AUROC as float64 to within 1e-5 at realistic size (12k x 4096)."""
        if C <= 0:
            raise ValueError("C must be positive")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be float32 or float64")
        self.C = C
        self.max_iter = max_iter
        self.dtype = dtype
        self.tol = tol if tol is not None else (1e-7 if dtype == torch.float64 else 1e-5)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.state: ProbeState | None = None

    def _as_tensor(self, X: ArrayLike) -> torch.Tensor:
        if isinstance(X, torch.Tensor):
            return X.to(device=self.device, dtype=self.dtype)
        return torch.as_tensor(np.asarray(X), dtype=self.dtype, device=self.device)

    def fit(self, X: ArrayLike, y: npt.NDArray[np.integer] | torch.Tensor) -> LogisticProbe:
        labels = y if isinstance(y, torch.Tensor) else torch.as_tensor(np.asarray(y))
        labels = labels.to(device=self.device)
        if set(torch.unique(labels).tolist()) != {0, 1}:
            raise ValueError("Training labels must contain both classes 0 and 1")
        x = self._as_tensor(X)
        mean = x.mean(0)
        scale = x.std(0, unbiased=False)
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        x = (x - mean) / scale
        target = labels.to(self.dtype) * 2 - 1

        w = torch.zeros(x.shape[1], dtype=self.dtype, device=self.device, requires_grad=True)
        b = torch.zeros((), dtype=self.dtype, device=self.device, requires_grad=True)
        optimiser = torch.optim.LBFGS(
            [w, b],
            lr=1.0,
            max_iter=self.max_iter,
            tolerance_grad=self.tol,
            tolerance_change=1e-12,
            history_size=20,
            line_search_fn="strong_wolfe",
        )
        penalty = 1.0 / (2.0 * self.C)

        def closure() -> torch.Tensor:
            optimiser.zero_grad()
            margins = target * (x @ w + b)
            loss = torch.nn.functional.softplus(-margins).sum() + penalty * (w @ w)
            loss.backward()
            return loss

        optimiser.step(closure)
        iterations = int(optimiser.state[w].get("n_iter", 0))
        self.state = ProbeState(
            mean=mean.double().cpu().numpy(),
            scale=scale.double().cpu().numpy(),
            weight=w.detach().double().cpu().numpy(),
            bias=float(b.detach()),
            C=self.C,
            converged=iterations < self.max_iter,
            iterations=iterations,
        )
        return self

    def decision_function(self, X: ArrayLike) -> npt.NDArray[np.float64]:
        if self.state is None:
            raise RuntimeError("Probe is not fitted")
        s = self.state
        if isinstance(X, torch.Tensor):
            x = X.to(dtype=torch.float64)
            params = [torch.as_tensor(a, device=x.device) for a in (s.mean, s.scale, s.weight)]
            z = ((x - params[0]) / params[1]) @ params[2] + s.bias
            return np.asarray(z.cpu().numpy(), dtype=np.float64)
        z_np = ((np.asarray(X, dtype=np.float64) - s.mean) / s.scale) @ s.weight + s.bias
        return np.asarray(z_np, dtype=np.float64)

    def predict_proba(self, X: ArrayLike) -> npt.NDArray[np.float64]:
        """P(hallucinated) for each row."""
        z = self.decision_function(X)
        return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=np.float64)

    @classmethod
    def from_state(cls, state: ProbeState) -> LogisticProbe:
        probe = cls(C=state.C, device="cpu")
        probe.state = state
        return probe
