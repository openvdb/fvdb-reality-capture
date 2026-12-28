# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#

import unittest

import torch

from fvdb_reality_capture.radiance_fields._private.split_randomness import filter_keys, update_child_keys_


class GaussianSplitRandomnessTests(unittest.TestCase):
    def test_split_offsets_are_independent_of_other_splitting_parents(self):
        def split(parent_keys: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
            keys = torch.tensor(parent_keys).repeat(3, 1)
            offsets = torch.empty((*keys.shape, 3))
            update_child_keys_(keys, seed=42, step=7, noise=offsets)
            return keys, offsets

        keys, offsets = split([11, 23, 47])
        solo_keys, solo_offsets = split([23])

        self.assertTrue(torch.equal(keys[:, 1], solo_keys[:, 0]))
        self.assertTrue(torch.equal(offsets[:, 1], solo_offsets[:, 0]))
        self.assertEqual(keys.unique().numel(), keys.numel())
        self.assertEqual(offsets.reshape(-1, 3).unique(dim=0).shape[0], keys.numel())

    def test_filter_keys_preserves_first_occurrences_and_distinguishes_copies(self):
        keys = torch.tensor([11, 23, 47])
        indices = torch.tensor([2, 0, 2, 1, 0, 2])
        filtered = filter_keys(keys, indices, seed=42, filter_count=1)

        self.assertTrue(torch.equal(filtered[[0, 1, 3]], keys[[2, 0, 1]]))
        self.assertEqual(filtered.unique().numel(), indices.numel())


if __name__ == "__main__":
    unittest.main()
