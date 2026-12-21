# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
from collections.abc import Sequence

import torch
from fvdb import Grid


def decay_and_prune(
    grid: Grid,
    sidecar: torch.Tensor,
    decay_factor: float,
    prune_threshold: float = 0.0,
    extra_sidecars: Sequence[torch.Tensor] = (),
) -> tuple[Grid, torch.Tensor, list[torch.Tensor]]:
    """Decay a per-voxel field and drop the voxels whose decayed magnitude falls to a threshold.

    This is the forgetting step of dynamic-scene fusion, like nvblox's ``Mapper.decay()``
    followed by block deallocation: voxels that are no longer observed lose weight each step
    and leave the grid once they fall to ``prune_threshold``.

    1. ``decayed = sidecar * decay_factor``
    2. ``keep = magnitude(decayed) > prune_threshold``
    3. ``new_grid = grid.pruned_grid(keep)``, and every sidecar keeps the same rows.

    Only ``sidecar`` is decayed. ``extra_sidecars`` (for example the TSDF values and features
    when ``sidecar`` is the integration weights) are pruned with the same mask but not scaled.

    .. code-block:: python

        # Decay the TSDF weights; the TSDF and features follow the pruned grid.
        grid, weights, [tsdf, features] = decay_and_prune(
            grid, weights, decay_factor=0.95, prune_threshold=0.01, extra_sidecars=[tsdf, features]
        )

    Args:
        grid (fvdb.Grid): The grid the sidecars are aligned to.
        sidecar (torch.Tensor): ``[num_voxels, ...]`` field to decay. Its decayed magnitude
            decides which voxels stay: the absolute value for a ``[num_voxels]`` field, otherwise
            the L2 norm over all of a voxel's elements.
        decay_factor (float): Multiplier applied to ``sidecar``. ``1.0`` leaves it unchanged.
        prune_threshold (float): Voxels whose decayed magnitude is ``<= prune_threshold`` are
            dropped. The default ``0.0`` never prunes: the grid is returned unchanged.
        extra_sidecars (Sequence[torch.Tensor]): More ``[num_voxels, ...]`` fields to prune with
            the same mask.

    Returns:
        new_grid (fvdb.Grid): The pruned grid, or ``grid`` itself if nothing was pruned.
        new_sidecar (torch.Tensor): The decayed and pruned ``sidecar``.
        new_extras (list[torch.Tensor]): Each of ``extra_sidecars``, pruned.

    Note:
        Pruning checks whether every voxel survives before rebuilding the grid, which waits for
        the GPU once per call.
    """
    num_voxels = grid.num_voxels
    if sidecar.dim() == 0 or sidecar.shape[0] != num_voxels:
        raise ValueError(
            f"sidecar must have shape [num_voxels, ...] with num_voxels={num_voxels}, got {tuple(sidecar.shape)}"
        )
    if sidecar.dim() > 1 and sidecar[0].numel() == 0:
        raise ValueError(f"sidecar has no channels (shape {tuple(sidecar.shape)}), so it has no magnitude")
    for i, extra in enumerate(extra_sidecars):
        if extra.dim() == 0 or extra.shape[0] != num_voxels:
            raise ValueError(
                f"extra_sidecars[{i}] must have shape [num_voxels, ...] with num_voxels={num_voxels}, "
                f"got {tuple(extra.shape)}"
            )

    decayed = sidecar * decay_factor
    if prune_threshold <= 0.0:
        return grid, decayed, list(extra_sidecars)

    if decayed.dim() == 1:
        magnitude = decayed.abs()
    else:
        magnitude = decayed.reshape(num_voxels, -1).norm(dim=1)
    keep = magnitude > prune_threshold

    if bool(keep.all()):
        return grid, decayed, list(extra_sidecars)

    return grid.pruned_grid(keep), decayed[keep], [extra[keep] for extra in extra_sidecars]
