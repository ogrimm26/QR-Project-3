"""CSA collateral mechanics and margin-period-of-risk close-out values."""

from __future__ import annotations

import numpy as np

from .models import CSAConfig


def collateral_path(values: np.ndarray, csa: CSAConfig) -> np.ndarray:
    """Generate signed variation-margin balances at discrete margin calls.

    Positive collateral is held from the counterparty; negative collateral is
    posted by the bank. A transfer is made only when the target balance differs
    from the current balance by at least the minimum transfer amount.
    """
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("values must have non-empty shape (paths, times)")
    if not np.all(np.isfinite(values)):
        raise ValueError("values must contain only finite values")
    collateral = np.zeros_like(values, dtype=float)
    balance = np.zeros(values.shape[0], dtype=float)
    for step in range(values.shape[1]):
        if step % csa.margin_interval_steps == 0:
            mark = values[:, step]
            target = np.sign(mark) * np.maximum(np.abs(mark) - csa.threshold, 0.0)
            transfer = np.abs(target - balance) >= csa.minimum_transfer_amount
            balance = np.where(transfer, target, balance)
        collateral[:, step] = balance
    return collateral


def closeout_net_values(
    values: np.ndarray,
    collateral: np.ndarray,
    mpor_steps: int,
    default_steps: int,
) -> np.ndarray:
    """Return close-out MTM less collateral held at the default time.

    For default time ``t_i``, close-out MTM is sampled at ``t_(i + MPOR)``
    while collateral is the last settled balance at ``t_i``. This is an
    explicit discrete MPOR proxy; it is not a full legal close-out/settlement
    simulation.
    """
    if values.shape != collateral.shape or values.ndim != 2:
        raise ValueError("values and collateral must have equal 2-D shapes")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(collateral)):
        raise ValueError("values and collateral must contain only finite values")
    if mpor_steps < 0 or default_steps < 0 or default_steps >= values.shape[1]:
        raise ValueError("invalid MPOR or default horizon")
    if default_steps + mpor_steps >= values.shape[1]:
        raise ValueError("paths must extend beyond the default horizon by MPOR steps")

    result = np.empty((values.shape[0], default_steps + 1), dtype=float)
    for step in range(default_steps + 1):
        closeout_step = step + mpor_steps
        result[:, step] = values[:, closeout_step] - collateral[:, step]
    return result
