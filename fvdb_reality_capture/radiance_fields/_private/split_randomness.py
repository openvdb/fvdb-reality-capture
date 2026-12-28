# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""Stateless random draws for classic Gaussian refinement."""

import numpy as np
import torch


def _logical_right_shift(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Clear the sign bits that PyTorch's signed int64 right shift fills in."""
    return (x >> bits).bitwise_and_((1 << (64 - bits)) - 1)


def _mix64_(x: torch.Tensor) -> None:
    """Apply the SplitMix64 finalizer in place, using signed int64 for the same 64-bit patterns."""
    x.bitwise_xor_(_logical_right_shift(x, 30)).mul_(0xBF58476D1CE4E5B9 - (1 << 64))
    x.bitwise_xor_(_logical_right_shift(x, 27)).mul_(0x94D049BB133111EB - (1 << 64))
    x.bitwise_xor_(_logical_right_shift(x, 31))


def update_child_keys_(keys: torch.Tensor, seed: int, step: int, *, noise: torch.Tensor | None = None) -> None:
    """Replace repeated parent keys in [child, parent] order and optionally fill split offsets."""
    if keys.numel() == 0:
        return

    # Assign one salt per child ordinal, separating duplication and splitting even on the same step.
    stream = np.random.SeedSequence(seed, spawn_key=(step, int(noise is not None)))
    salts = stream.generate_state(keys.shape[0], dtype=np.uint64).view(np.int64)
    keys.bitwise_xor_(torch.from_numpy(salts).to(keys.device, non_blocking=True)[:, None])
    _mix64_(keys)

    if noise is not None:
        # Three consecutive SplitMix64 counters per child. Midpoints of 52-bit intervals
        # keep both endpoints out of the inverse normal CDF in float64.
        counters = torch.arange(1, 4, device=keys.device) * (0x9E3779B97F4A7C15 - (1 << 64))
        bits = keys[..., None] + counters
        _mix64_(bits)
        uniform = _logical_right_shift(bits, 12).double().add_(0.5).mul_(2.0**-52)
        torch.special.ndtri(uniform, out=noise)


def filter_keys(keys: torch.Tensor, indices_or_mask: torch.Tensor, seed: int, filter_count: int) -> torch.Tensor:
    """Keep the original key for the first occurrence of each row and distinguish extra copies."""
    selected = keys[indices_or_mask]
    if indices_or_mask.dtype == torch.bool or selected.numel() < 2:
        return selected

    # A stable sort puts each parent's copies in their original gather order.
    ordered, order = selected.sort(stable=True)
    first = torch.ones_like(ordered, dtype=torch.bool)
    first[1:] = ordered[1:] != ordered[:-1]
    starts = torch.where(first)[0]
    if starts.numel() == selected.numel():
        return selected

    # Use a different odd stride per filter call. The first occurrence has rank zero
    # and each subsequent copy gets a distinct key modulo 2**64.
    ranks = torch.arange(selected.numel(), device=selected.device) - starts[first.cumsum(0) - 1]
    stream = np.random.SeedSequence(seed, spawn_key=(filter_count, 2))
    stride = stream.generate_state(1, dtype=np.uint64).view(np.int64).item() | 1
    selected[order] = ordered + ranks * stride
    return selected
