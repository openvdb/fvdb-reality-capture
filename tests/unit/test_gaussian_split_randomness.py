# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
from contextlib import ExitStack
from unittest.mock import Mock, patch

import pytest
import torch

from fvdb_reality_capture import GaussianSplat3d
from fvdb_reality_capture.radiance_fields import GaussianSplatOptimizer, GaussianSplatOptimizerConfig
from fvdb_reality_capture.radiance_fields._private import split_randomness


def _optimizer(device="cpu", *, sort=True):
    rows = torch.arange(8, dtype=torch.float32)
    model = GaussianSplat3d.from_tensors(
        means=torch.stack([rows, -rows, rows.square()], dim=1),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(8, 1),
        log_scales=torch.zeros((8, 3)),
        logit_opacities=torch.zeros(8),
        sh0=rows[:, None, None].repeat(1, 1, 3),
        shN=torch.zeros((8, 3, 3)),
    ).to(device=device)
    model.requires_grad = True
    scene = Mock()
    scene.spatial_scale.return_value = 1.0
    config = GaussianSplatOptimizerConfig(
        insertion_duplication_factor=3, insertion_split_factor=3, post_refinement_sort=sort
    )
    return GaussianSplatOptimizer.from_model_and_scene(model, scene, config)


def _refine(optimizer, *, duplicate, split, delete):
    masks = torch.zeros((3, optimizer._model.num_gaussians), dtype=torch.bool)
    masks[0, duplicate] = True
    masks[1, split] = True
    masks[2, delete] = True
    duplicate_mask, split_mask, delete_mask = masks.to(optimizer._model.device).unbind()
    with (
        patch.object(optimizer, "_compute_insertion_masks", return_value=(duplicate_mask, split_mask)),
        patch.object(optimizer, "_compute_deletion_mask", return_value=delete_mask),
    ):
        optimizer.refine()


@pytest.fixture(params=["cpu", "dgx"])
def device(request):
    if request.param == "dgx":
        pytest.importorskip("torch_dgx")
        if not torch.dgx.is_available():
            pytest.skip("DGX unavailable")
    return request.param


def test_common_parents_keep_draws_after_selection_and_morton_sort(device):
    a = _optimizer(device, sort=False)
    b = _optimizer(device, sort=True)
    _refine(a, duplicate=[2, 5], split=[4, 6], delete=[7])
    _refine(b, duplicate=[1, 2, 5], split=[0, 4, 6], delete=[7])

    def common(optimizer):
        # SH0 labels each original parent even after duplication, splitting and sorting.
        keys = optimizer._gaussian_keys.cpu()
        assert keys.unique().numel() == optimizer._model.num_gaussians
        source = optimizer._model.sh0.detach().cpu()[:, 0, 0]
        assert not (source == 7).any()
        rows = torch.where(source >= 2)[0]
        rows = rows[keys[rows].argsort()]
        means = optimizer._model.means.detach().cpu()[rows]
        children = optimizer._compute_split_gaussians(rows.to(device))["means"].cpu()
        return keys[rows], means, children

    for left, right in zip(common(a), common(b)):
        assert torch.equal(left, right)


def test_filter_preserves_parent_keys_and_distinguishes_extra_copies(device):
    optimizer = _optimizer(device)
    _refine(optimizer, duplicate=[2], split=[1, 3], delete=[7])
    before = optimizer._compute_split_gaussians(torch.tensor([4, 0], device=device))["means"]
    optimizer.filter_gaussians(torch.tensor([0, 4, 4, 0, 4], device=device))
    optimizer.filter_gaussians(torch.tensor([True, True, True, False, True], device=device))
    after = optimizer._compute_split_gaussians(torch.tensor([1, 0], device=device))["means"]
    assert torch.equal(before.cpu(), after.cpu())

    optimizer.filter_gaussians(torch.tensor([0, 1, 2, 3, 1], device=device))
    assert optimizer._gaussian_keys.cpu().unique().numel() == 5


def test_split_keys_are_runtime_only_and_rebuilt_on_resume():
    optimizer = _optimizer()
    _refine(optimizer, duplicate=[2], split=[1, 3], delete=[7])
    rows = torch.arange(optimizer._model.num_gaussians)
    keys = optimizer._gaussian_keys.clone()
    assert not torch.equal(keys, rows)

    state = optimizer.state_dict()
    assert state["version"] == 3
    assert {"gaussian_keys", "split_seed", "filter_count"}.isdisjoint(state)
    assert torch.equal(optimizer._gaussian_keys, keys)

    def resume():
        model = GaussianSplat3d.from_state_dict(optimizer._model.state_dict())
        restored = GaussianSplatOptimizer.from_state_dict(model, state)
        assert torch.equal(restored._gaussian_keys, rows)
        assert restored._refine_count == optimizer._refine_count
        return restored._compute_split_gaussians(rows)["means"]

    assert torch.equal(resume(), resume())


def _children(parents, *, seed=42, step=7, split=True):
    keys = parents.repeat(3, 1)
    noise = torch.empty((*keys.shape, 3), device=parents.device) if split else None
    split_randomness.update_child_keys_(keys, seed, step, noise=noise)
    return keys, noise


def test_mix64_matches_unsigned_splitmix64(device):
    # The high bit must not propagate when shifting a negative int64 key.
    values = torch.tensor([0, 1, -1, -(1 << 63), (1 << 63) - 1], device=device)
    split_randomness._mix64_(values)
    expected = torch.tensor([0, 6238072747940578789, -5417735806833148549, 2720858781877447050, 6514504133438201533])
    assert torch.equal(values.cpu(), expected)


def test_split_noise_is_stateless_and_standard_normal():
    parents = torch.arange(16384)
    rng = torch.get_rng_state()
    keys, draws = _children(parents)
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(keys[:, [9, 5]], _children(parents[[9, 5]])[0])
    assert (keys != _children(parents, seed=43)[0]).all()
    assert (keys != _children(parents, step=8)[0]).all()
    assert (keys != _children(parents, split=False)[0]).all()
    samples = draws.transpose(0, 1).reshape(len(parents), 9)
    assert samples.mean(0).abs().max() < 0.04
    torch.testing.assert_close(samples.T.cov(), torch.eye(9), atol=0.04, rtol=0)


@pytest.mark.parametrize("device", ["cuda", "dgx"])
@pytest.mark.parametrize("num_parents", [0, 1, 1031])
def test_child_keys_and_noise_match_cpu(device, num_parents):
    if torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "dgx":
        pytest.importorskip("torch_dgx")

    # Exercise high bits, partial blocks, and fewer parents than GPUs on non-default streams.
    parents = torch.arange(num_parents) * -7046029254386353131
    with ExitStack() as stack:
        for index in range(torch.cuda.device_count() if device == "dgx" else 1):
            stack.enter_context(torch.cuda.stream(torch.cuda.Stream(device=index)))
        for split in (False, True):
            expected_keys, expected_noise = _children(parents, split=split)
            keys, noise = _children(parents.to(device), split=split)
            assert torch.equal(keys.cpu(), expected_keys)
            if split:
                torch.testing.assert_close(noise.cpu(), expected_noise, rtol=0, atol=0)
