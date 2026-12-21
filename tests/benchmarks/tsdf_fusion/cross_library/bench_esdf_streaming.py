# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""
Streaming ESDF: per-frame cost of keeping an ESDF up to date while LiDAR sweeps are fused.

`bench_esdf_vs_nvblox.py` times ESDF updates on a finished TSDF, with no mask or an
all-false mask. This driver times the loop a mapping system runs: after each sweep is
integrated, bring the ESDF up to date. It compares three ways to do that, each keeping its
own ESDF state across frames:

  full         `compute_esdf` from scratch every frame.
  incremental  `compute_esdf_incremental` from the previous ESDF, no dirty mask.
  dirty        `compute_esdf_incremental` with a dirty mask of the voxels the sweep changed.
               The timing includes building the mask.

The dirty mask marks voxels that are new or whose weight changed since the previous frame:

    old_on_new = grid.inject_from(prev_grid, prev_weights, default_value=float("nan"))
    dirty = old_on_new != weights  # NaN never compares equal, so new voxels are dirty

The integrators carry values for voxels a sweep does not touch over bit for bit, so this
marks exactly the voxels the sweep updated. This is the case nvblox's dirty-block tracking
is built for, and it is where cost should scale with the change rather than the map.

`compute_esdf_incremental` assumes surfaces are only added or refined. Free-space carving
can remove them, so every `--check-every` frames the driver also compares both incremental
ESDFs against the full recompute on the full recompute's voxels and reports the largest
difference and the fraction of voxels off by more than half a voxel.

Usage:

    cd fvdb-reality-capture/tests/benchmarks/tsdf_fusion/cross_library
    python bench_esdf_streaming.py --dataset kitti --root .../data/KITTI --sequence 00 \\
        --n-frames 200 --voxel-size 0.1 --json-out ./results/esdf_streaming_kitti.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fvdb  # noqa: E402
import torch  # noqa: E402


def _load_scene(dataset: str, root: str, sequence: str, n_frames: int):
    if dataset == "kitti":
        from kitti_loader import load_kitti_scene

        return load_kitti_scene(root_dir=root, sequence=sequence, max_frames=n_frames)
    from mai_city_loader import load_mai_city_scene

    return load_mai_city_scene(root_dir=root, sequence=sequence, max_frames=n_frames)


def _timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000.0


def dirty_mask(grid: fvdb.Grid, weights: torch.Tensor, prev_grid: fvdb.Grid, prev_weights: torch.Tensor):
    """Voxels of ``grid`` that are new or whose weight changed since ``prev_grid``."""
    old_on_new = grid.inject_from(prev_grid, prev_weights, default_value=float("nan"))
    return old_on_new != weights


def _compare(ref_grid, ref_esdf, grid, esdf, voxel_size: float) -> dict[str, float]:
    """Difference of ``esdf`` from ``ref_esdf`` on the reference ESDF's voxels."""
    on_ref = ref_grid.inject_from(grid, esdf, default_value=float("nan"))
    present = ~torch.isnan(on_ref)
    diff = (on_ref[present] - ref_esdf[present]).abs()
    n_ref = int(ref_grid.num_voxels)
    return {
        "max_abs_diff": float(diff.max()) if diff.numel() else 0.0,
        "frac_off_by_half_voxel": float((diff > 0.5 * voxel_size).sum()) / max(n_ref, 1),
        "frac_ref_voxels_missing": 1.0 - float(present.sum()) / max(n_ref, 1),
    }


def run(scene, voxel_size: float, truncation: float, max_distance: float, warmup_frames: int, check_every: int):
    device = "cuda"
    points = [torch.from_numpy(p).to(device=device, dtype=torch.float32) for p in scene.points_per_frame]
    origins = torch.from_numpy(scene.sensor_origins).to(device=device, dtype=torch.float32)
    esdf_kwargs = dict(truncation_distance=truncation, max_distance=max_distance, use_vbm=True)

    grid = fvdb.Grid.from_zero_voxels(device, voxel_size=voxel_size)
    tsdf = torch.zeros(0, device=device)
    weights = torch.zeros(0, device=device)

    state: dict[str, tuple[fvdb.Grid, torch.Tensor] | None] = {"incremental": None, "dirty": None}
    frames: list[dict[str, Any]] = []

    for i in range(scene.n_frames):
        prev_grid, prev_weights = grid, weights
        (grid, tsdf, weights), integrate_ms = _timed(
            lambda: grid.integrate_tsdf_from_points(
                truncation_distance=truncation,
                points=points[i],
                sensor_origin=origins[i],
                tsdf=tsdf,
                weights=weights,
                carve_free_space=True,
            )
        )
        row: dict[str, Any] = {"frame": i, "n_voxels": int(grid.num_voxels), "integrate_ms": integrate_ms}

        (full_grid, full_esdf), row["full_ms"] = _timed(lambda: grid.compute_esdf(tsdf, weights, **esdf_kwargs))

        if state["incremental"] is None:
            # Frame 0: both incremental strategies start from the one-shot ESDF.
            state["incremental"] = state["dirty"] = (full_grid, full_esdf)
            frames.append(row)
            continue

        prev = state["incremental"]
        state["incremental"], row["incremental_ms"] = _timed(
            lambda: grid.compute_esdf_incremental(tsdf, weights, prev[0], prev[1], **esdf_kwargs)
        )

        prev = state["dirty"]
        mask, row["dirty_mask_ms"] = _timed(lambda: dirty_mask(grid, weights, prev_grid, prev_weights))
        state["dirty"], dirty_esdf_ms = _timed(
            lambda: grid.compute_esdf_incremental(tsdf, weights, prev[0], prev[1], dirty_mask=mask, **esdf_kwargs)
        )
        row["dirty_ms"] = row["dirty_mask_ms"] + dirty_esdf_ms
        row["dirty_fraction"] = float(mask.sum()) / max(int(grid.num_voxels), 1)

        if check_every > 0 and (i % check_every == 0 or i == scene.n_frames - 1):
            for name in ("incremental", "dirty"):
                g, e = state[name]
                for key, value in _compare(full_grid, full_esdf, g, e, voxel_size).items():
                    row[f"{name}_{key}"] = value
        frames.append(row)

        if i % 20 == 0:
            print(
                f"[frame {i:4d}] voxels {row['n_voxels'] / 1e6:6.2f} M  dirty {100 * row['dirty_fraction']:5.1f}%  "
                f"full {row['full_ms']:7.2f} ms  incremental {row['incremental_ms']:7.2f} ms  "
                f"dirty {row['dirty_ms']:7.2f} ms"
            )

    timed = [f for f in frames if f["frame"] >= max(warmup_frames, 1)]

    def med(key: str) -> float:
        values = [f[key] for f in timed if key in f]
        return statistics.median(values) if values else float("nan")

    def worst(key: str) -> float:
        values = [f[key] for f in frames if key in f]
        return max(values) if values else float("nan")

    summary = {
        "frames_timed": len(timed),
        "final_n_voxels": frames[-1]["n_voxels"],
        "integrate_ms_median": med("integrate_ms"),
        "full_ms_median": med("full_ms"),
        "incremental_ms_median": med("incremental_ms"),
        "dirty_ms_median": med("dirty_ms"),
        "dirty_mask_ms_median": med("dirty_mask_ms"),
        "dirty_fraction_median": med("dirty_fraction"),
    }
    for name in ("incremental", "dirty"):
        summary[f"{name}_max_abs_diff_worst"] = worst(f"{name}_max_abs_diff")
        summary[f"{name}_frac_off_by_half_voxel_worst"] = worst(f"{name}_frac_off_by_half_voxel")
        summary[f"{name}_frac_ref_voxels_missing_worst"] = worst(f"{name}_frac_ref_voxels_missing")
    return summary, frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--dataset", choices=["kitti", "mai_city"], default="kitti")
    ap.add_argument("--root", required=True, help="dataset root (KITTI: contains dataset/sequences/...)")
    ap.add_argument("--sequence", default="00")
    ap.add_argument("--n-frames", type=int, default=200)
    ap.add_argument("--warmup-frames", type=int, default=10, help="frames left out of the medians")
    ap.add_argument("--voxel-size", type=float, default=0.1)
    ap.add_argument("--trunc-voxel-multiplier", type=float, default=3.0)
    ap.add_argument("--max-distance-voxel-multiplier", type=float, default=10.0)
    ap.add_argument("--check-every", type=int, default=10, help="compare against the full recompute every N frames")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    scene = _load_scene(args.dataset, args.root, args.sequence, args.n_frames)
    print(
        f"[load] {args.dataset} seq {args.sequence}: {scene.n_frames} frames, {scene.total_points / 1e6:.2f} M points"
    )

    vs = args.voxel_size
    summary, frames = run(
        scene,
        voxel_size=vs,
        truncation=vs * args.trunc_voxel_multiplier,
        max_distance=vs * args.max_distance_voxel_multiplier,
        warmup_frames=args.warmup_frames,
        check_every=args.check_every,
    )

    print("")
    print(
        f"voxel {vs} m, {summary['frames_timed']} timed frames, final map {summary['final_n_voxels'] / 1e6:.2f} M voxels"
    )
    print(f"  median dirty fraction  {100 * summary['dirty_fraction_median']:.1f}%")
    print(f"  integrate (per sweep)  {summary['integrate_ms_median']:8.2f} ms")
    print(f"  full                   {summary['full_ms_median']:8.2f} ms")
    print(f"  incremental            {summary['incremental_ms_median']:8.2f} ms")
    print(
        f"  dirty                  {summary['dirty_ms_median']:8.2f} ms"
        f"  (of which mask {summary['dirty_mask_ms_median']:.2f} ms)"
    )
    for name in ("incremental", "dirty"):
        print(
            f"  {name:<11} vs full: max |diff| {summary[f'{name}_max_abs_diff_worst']:.4f} m, "
            f"off by > half a voxel {100 * summary[f'{name}_frac_off_by_half_voxel_worst']:.3f}%, "
            f"missing {100 * summary[f'{name}_frac_ref_voxels_missing_worst']:.3f}% (worst checked frame)"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with args.json_out.open("w") as f:
            json.dump(
                {"config": vars(args) | {"root": str(args.root)}, "summary": summary, "frames": frames},
                f,
                indent=2,
                default=str,
            )


if __name__ == "__main__":
    main()
