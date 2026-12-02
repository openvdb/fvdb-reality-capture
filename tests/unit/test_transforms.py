# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#

import pathlib
import tempfile
import unittest

import cv2
import numpy as np
import torch

from fvdb_reality_capture.sfm_scene import (
    SfmCache,
    SfmCameraMetadata,
    SfmPosedImageMetadata,
    SfmScene,
)
from fvdb_reality_capture.tools import download_example_data
from fvdb_reality_capture.transforms import (
    Compose,
    CropScene,
    CropSceneToPoints,
    DownsampleImages,
    FilterImagesWithLowPoints,
    Identity,
    NormalizeScene,
    PercentileFilterPoints,
)

from .common import remove_point_indices_from_scene


class BasicSfmSceneTransformTest(unittest.TestCase):
    def setUp(self):
        # Auto-download this dataset if it doesn't exist.
        self.dataset_path = pathlib.Path(__file__).parent.parent.parent / "data" / "gettysburg"
        if not self.dataset_path.exists():
            download_example_data("gettysburg", self.dataset_path.parent)

        self.expected_num_images = 154
        self.expected_num_cameras = 5
        self.expected_image_resolutions = {
            1: (10630, 14179),
            2: (10628, 14177),
            3: (10631, 14180),
            4: (10630, 14180),
            5: (10628, 14177),
        }

        # These bounds were determined by looking at the point cloud in a 3D viewer
        # and finding a reasonable bounding box that would crop out some points
        # but still leave a good number of points.
        # NOTE: These bounds are specific to this dataset and won't work for other datasets.
        # The format is [min_x, min_y, min_z, max_x, max_y, max_z]
        # NOTE: The dataset is in EPSG:26917 (UTM zone 17N) so the bounds are in meters
        # and are quite large.
        min_bound = [1075540.25, -4780800.5, 4043418.775]
        max_bound = [1090150.75, -4772843.5, 4058591.925]
        self.crop_bounds = min_bound + max_bound

    def assert_scenes_match(self, scene1: SfmScene, scene2: SfmScene, allow_different_point_indices: bool = False):
        self.assertTrue(np.all(scene2.points == scene1.points))
        self.assertTrue(np.all(scene2.points_err == scene1.points_err))
        self.assertEqual(len(scene2.images), len(scene1.images))
        for i, image_metadata in enumerate(scene2.images):
            self.assertIsInstance(image_metadata, SfmPosedImageMetadata)
            if not allow_different_point_indices:
                self.assertTrue(np.all(image_metadata.point_indices == scene1.images[i].point_indices))
            self.assertTrue(np.all(image_metadata.camera_to_world_matrix == scene1.images[i].camera_to_world_matrix))
            self.assertTrue(np.all(image_metadata.world_to_camera_matrix == scene1.images[i].world_to_camera_matrix))
            self.assertEqual(image_metadata.image_id, scene1.images[i].image_id)
            self.assertEqual(image_metadata.image_path, scene1.images[i].image_path)
            self.assertEqual(image_metadata.mask_path, scene1.images[i].mask_path)
            self.assertEqual(image_metadata.camera_id, scene1.images[i].camera_id)
            self.assertIsInstance(image_metadata.camera_metadata, SfmCameraMetadata)
            self.assertEqual(image_metadata.camera_metadata.camera_model, scene1.images[i].camera_metadata.camera_model)
            self.assertEqual(image_metadata.camera_metadata.width, scene1.images[i].camera_metadata.width)
            self.assertEqual(image_metadata.camera_metadata.height, scene1.images[i].camera_metadata.height)
            self.assertTrue(
                np.all(
                    image_metadata.camera_metadata.distortion_coeffs
                    == scene1.images[i].camera_metadata.distortion_coeffs
                )
            )
        self.assertEqual(len(scene2.cameras), len(scene1.cameras))
        for camera_id, camera_metadata in scene2.cameras.items():
            self.assertIsInstance(camera_metadata, SfmCameraMetadata)
            self.assertEqual(camera_metadata.camera_model, scene1.cameras[camera_id].camera_model)
            self.assertEqual(camera_metadata.width, scene1.cameras[camera_id].width)
            self.assertEqual(camera_metadata.height, scene1.cameras[camera_id].height)
            self.assertTrue(np.all(camera_metadata.distortion_coeffs == scene1.cameras[camera_id].distortion_coeffs))

    def test_normalize_scene_pca(self):
        transform = NormalizeScene(normalization_type="pca")

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        transformed_scene = transform(scene)

        cov = np.cov(transformed_scene.points, rowvar=False)
        scale = np.diag(1.0 / np.diag(cov))
        normalized_cov = scale @ cov
        self.assertTrue(np.allclose(normalized_cov, np.eye(3)))

        for i, image_metadata in enumerate(transformed_scene.images):
            self.assertIsInstance(image_metadata, SfmPosedImageMetadata)
            expected_c2w = transformed_scene.transformation_matrix @ scene.camera_to_world_matrices[i]
            self.assertTrue(np.allclose(image_metadata.camera_to_world_matrix, expected_c2w))

    def test_normalize_scene_similarity(self):
        transform = NormalizeScene(normalization_type="similarity")

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        transformed_scene = transform(scene)
        similarity = transformed_scene.transformation_matrix
        rotation = similarity[:3, :3] / np.linalg.norm(similarity[:3, 0])
        for original, transformed in zip(scene.images, transformed_scene.images, strict=True):
            expected_center = similarity[:3, :3] @ original.origin + similarity[:3, 3]
            np.testing.assert_allclose(transformed.origin, expected_center, atol=1e-7)
            np.testing.assert_allclose(
                transformed.camera_to_world_matrix[:3, :3],
                rotation @ original.camera_to_world_matrix[:3, :3],
                atol=1e-7,
            )
            # Both world-space rays and view-dependent colors recover the camera center from the rigid pose.
            view = transformed.world_to_camera_matrix
            np.testing.assert_allclose(-view[:3, :3].T @ view[:3, 3], expected_center, atol=1e-7)

    def test_normalize_scene_ecef2enu(self):
        transform = NormalizeScene(normalization_type="ecef2enu")

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        transformed_scene = transform(scene)

        for i, image_metadata in enumerate(transformed_scene.images):
            self.assertIsInstance(image_metadata, SfmPosedImageMetadata)
            expected_c2w = transformed_scene.transformation_matrix @ scene.camera_to_world_matrices[i]
            self.assertTrue(np.allclose(image_metadata.camera_to_world_matrix, expected_c2w))

    def test_normalize_scene_none(self):
        transform = NormalizeScene(normalization_type="none")

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        transformed_scene = transform(scene)

        self.assertTrue(np.all(transformed_scene.points == scene.points))

        for i, image_metadata in enumerate(transformed_scene.images):
            self.assertIsInstance(image_metadata, SfmPosedImageMetadata)
            expected_c2w = scene.camera_to_world_matrices[i]
            self.assertTrue(np.allclose(image_metadata.camera_to_world_matrix, expected_c2w))

    def test_identity_transform(self):
        transform = Identity()

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        transformed_scene = transform(scene)

        self.assert_scenes_match(scene, transformed_scene)

    def test_downsample_images(self):
        downsample_factor = 16
        transform = DownsampleImages(downsample_factor)

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        transformed_scene = transform(scene)

        self.assertIsInstance(transformed_scene, SfmScene)

        for camera_id, camera_metadata in transformed_scene.cameras.items():
            self.assertIsInstance(camera_metadata, SfmCameraMetadata)
            expected_h = int(self.expected_image_resolutions[camera_id][0] / downsample_factor)
            expected_w = int(self.expected_image_resolutions[camera_id][1] / downsample_factor)
            self.assertEqual(camera_metadata.height, expected_h)
            self.assertEqual(camera_metadata.width, expected_w)

        for i, image_metadata in enumerate(transformed_scene.images):
            self.assertIsInstance(image_metadata, SfmPosedImageMetadata)
            # These are big images so only test a few of them
            if i % 20 == 0:
                img = cv2.imread(image_metadata.image_path)
                assert img is not None
                self.assertTrue(img.shape[0] == image_metadata.camera_metadata.height)
                self.assertTrue(img.shape[1] == image_metadata.camera_metadata.width)

    def test_filter_images_with_low_points(self):
        min_num_points = 8000
        transform = FilterImagesWithLowPoints(min_num_points)

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        transformed_scene = transform(scene)
        self.assertIsInstance(transformed_scene, SfmScene)
        self.assertLess(transformed_scene.num_images, scene.num_images)

        for i, image_metadata in enumerate(transformed_scene.images):
            self.assertIsInstance(image_metadata, SfmPosedImageMetadata)
            assert image_metadata.point_indices is not None
            self.assertTrue(image_metadata.point_indices.shape[0] > min_num_points)

    def test_filter_images_with_low_points_no_point_indices(self):
        min_num_points = 8000
        transform = FilterImagesWithLowPoints(min_num_points)

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        # Remove point indices from all images
        scene_no_points = remove_point_indices_from_scene(scene)

        transformed_scene = transform(scene)
        transformed_scene_no_points = transform(scene_no_points)
        self.assertEqual(transformed_scene_no_points.num_images, scene.num_images)
        self.assertLess(transformed_scene.num_images, scene.num_images)

        self.assertIsInstance(transformed_scene, SfmScene)
        self.assert_scenes_match(scene_no_points, scene, allow_different_point_indices=True)

    def test_filter_images_with_low_points_delete_all_images(self):
        min_num_points = 1_000_000_000
        transform = FilterImagesWithLowPoints(min_num_points)

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        transformed_scene = transform(scene)

        self.assertIsInstance(transformed_scene, SfmScene)
        self.assertEqual(len(transformed_scene.images), 0)
        for i, image_metadata in enumerate(transformed_scene.images):
            self.assertIsInstance(image_metadata, SfmPosedImageMetadata)
            assert image_metadata.point_indices is not None
            self.assertTrue(image_metadata.point_indices.shape[0] > min_num_points)

    def test_filter_images_with_low_points_no_images_removed(self):
        min_num_points = 0
        transform = FilterImagesWithLowPoints(min_num_points)

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        transformed_scene = transform(scene)

        self.assertIsInstance(transformed_scene, SfmScene)
        self.assertEqual(len(transformed_scene.images), len(scene.images))
        for i, image_metadata in enumerate(transformed_scene.images):
            self.assertIsInstance(image_metadata, SfmPosedImageMetadata)
            assert image_metadata.point_indices is not None
            self.assertTrue(image_metadata.point_indices.shape[0] > min_num_points)

    def test_percentile_filter_points(self):
        percentile_min = (5, 5, 5)
        percentile_max = (95, 95, 95)
        transform = PercentileFilterPoints(percentile_min, percentile_max)

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        transformed_scene = transform(scene)

        self.assertIsInstance(transformed_scene, SfmScene)

        min_x = np.percentile(scene.points[:, 0], percentile_min[0])
        max_x = np.percentile(scene.points[:, 0], percentile_max[0])
        min_y = np.percentile(scene.points[:, 1], percentile_min[1])
        max_y = np.percentile(scene.points[:, 1], percentile_max[1])
        min_z = np.percentile(scene.points[:, 2], percentile_min[2])
        max_z = np.percentile(scene.points[:, 2], percentile_max[2])

        self.assertTrue(transformed_scene.points.shape[0] < scene.points.shape[0])
        self.assertTrue(transformed_scene.points.shape[0] > 0)
        self.assertTrue(transformed_scene.points_err.shape[0] == transformed_scene.points.shape[0])
        for i, image_metadata in enumerate(transformed_scene.images):
            self.assertIsInstance(image_metadata, SfmPosedImageMetadata)
            assert image_metadata.point_indices is not None
            self.assertTrue(np.all(image_metadata.point_indices >= 0))
            self.assertTrue(np.all(image_metadata.point_indices < transformed_scene.points.shape[0]))

        self.assertTrue(
            np.all(transformed_scene.points[:, 0] > min_x) and np.all(transformed_scene.points[:, 0] < max_x)
        )
        self.assertTrue(
            np.all(transformed_scene.points[:, 1] > min_y) and np.all(transformed_scene.points[:, 1] < max_y)
        )
        self.assertTrue(
            np.all(transformed_scene.points[:, 2] > min_z) and np.all(transformed_scene.points[:, 2] < max_z)
        )

    def test_percentile_filter_points_no_points_removed(self):
        percentile_min = (0, 0, 0)
        percentile_max = (100, 100, 100)
        transform = PercentileFilterPoints(percentile_min, percentile_max)

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        transformed_scene = transform(scene)

        self.assertIsInstance(transformed_scene, SfmScene)

        self.assertTrue(transformed_scene.points.shape[0] == scene.points.shape[0])
        self.assertTrue(transformed_scene.points_err.shape[0] == scene.points_err.shape[0])
        for i, image_metadata in enumerate(transformed_scene.images):
            self.assertIsInstance(image_metadata, SfmPosedImageMetadata)
            assert image_metadata.point_indices is not None
            self.assertTrue(np.all(image_metadata.point_indices >= 0))
            self.assertTrue(np.all(image_metadata.point_indices < transformed_scene.points.shape[0]))
            self.assertTrue(np.all(image_metadata.point_indices == scene.images[i].point_indices))
            self.assertTrue(np.all(image_metadata.point_indices == scene.images[i].point_indices))
        self.assertTrue(np.all(transformed_scene.points == scene.points))

    def test_percentile_filter_points_all_points_removed_is_an_error(self):
        percentile_min = (10, 10, 10)
        percentile_max = (9, 9, 9)
        transform = PercentileFilterPoints(percentile_min, percentile_max)

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        with self.assertRaises(ValueError):
            transformed_scene = transform(scene)

    def test_crop_scene(self):
        dowsample_transform = DownsampleImages(16)  # Cropping with large images is very slow, so downsample first
        transform = CropScene(self.crop_bounds)

        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)
        scene = dowsample_transform(scene)
        transformed_scene = transform(scene)

        self.assertIsInstance(transformed_scene, SfmScene)

        self.assertTrue(transformed_scene.points.shape[0] < scene.points.shape[0])
        self.assertTrue(transformed_scene.points.shape[0] > 0)
        self.assertTrue(transformed_scene.points_err.shape[0] == transformed_scene.points.shape[0])
        for i, image_metadata in enumerate(transformed_scene.images):
            self.assertIsInstance(image_metadata, SfmPosedImageMetadata)
            self.assertEqual(scene.images[i].image_id, image_metadata.image_id)
            self.assertEqual(scene.images[i].mask_path, "")
            self.assertTrue(len(image_metadata.mask_path) > 0)
            assert image_metadata.point_indices is not None
            self.assertTrue(np.all(image_metadata.point_indices >= 0))
            self.assertTrue(np.all(image_metadata.point_indices < transformed_scene.points.shape[0]))
            self.assertTrue(np.all(image_metadata.point_indices < scene.points.shape[0]))

    def test_compose(self):
        normalize_transform = NormalizeScene(normalization_type="similarity")
        dowsample_transform = DownsampleImages(16)  # Cropping with large images is very slow, so downsample first
        crop_transform = CropScene(self.crop_bounds)

        scene = SfmScene.from_colmap(self.dataset_path)

        scene_1 = crop_transform(dowsample_transform(normalize_transform(scene)))
        scene_2 = Compose(
            NormalizeScene(normalization_type="similarity"), DownsampleImages(16), CropScene(self.crop_bounds)
        )(scene)

        self.assert_scenes_match(scene_1, scene_2)

    def test_compose_no_point_indices(self):
        normalize_transform = NormalizeScene(normalization_type="similarity")
        dowsample_transform = DownsampleImages(16)  # Cropping with large images is very slow, so downsample first
        crop_transform = CropScene(self.crop_bounds)

        scene = SfmScene.from_colmap(self.dataset_path)
        scene_no_points = remove_point_indices_from_scene(scene)

        scene_1 = crop_transform(dowsample_transform(normalize_transform(scene_no_points)))
        scene_2 = Compose(
            NormalizeScene(normalization_type="similarity"), DownsampleImages(16), CropScene(self.crop_bounds)
        )(scene_no_points)
        scene_3 = crop_transform(dowsample_transform(normalize_transform(scene)))
        scene_4 = Compose(
            NormalizeScene(normalization_type="similarity"), DownsampleImages(16), CropScene(self.crop_bounds)
        )(scene)

        self.assert_scenes_match(scene_1, scene_2)
        self.assert_scenes_match(scene_3, scene_4)
        self.assert_scenes_match(scene_1, scene_3, allow_different_point_indices=True)
        self.assert_scenes_match(scene_2, scene_4, allow_different_point_indices=True)


class CropScenePrecisionTest(unittest.TestCase):
    """
    Cropping must keep float64 precision for ECEF-scale coordinates, where float32 spacing is 0.125-0.5 m.
    """

    # A point near Gettysburg in ECEF coordinates (meters). float32 spacing here is 0.125 m in x, 0.5 m in y and 0.25 m in z.

    ecef_base = np.array([1100000.0, -4780000.0, 4050000.0], dtype=np.float64)

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_dir.cleanup)

    def make_scene_without_images(self, points: np.ndarray) -> SfmScene:
        num_points = points.shape[0]
        return SfmScene(
            cameras={},
            images=[],
            points=points,
            points_err=np.zeros(num_points, dtype=np.float64),
            points_rgb=np.zeros((num_points, 3), dtype=np.uint8),
            scene_bbox=None,
            transformation_matrix=None,
            cache=SfmCache.get_cache(pathlib.Path(self.tmp_dir.name), name="test_cache", description="unit test"),
        )

    def test_crop_scene_bbox_keeps_float64_precision(self):
        # The y range [-4780000.2, -4779999.8] collapses to [-4780000.0, -4780000.0] in float32, which would drop
        # the point at y = -4780000.1 that lies inside the float64 box.
        bbox = [1099999.0, -4780000.2, 4049999.0, 1100001.0, -4779999.8, 4050001.0]
        inside_point = self.ecef_base + np.array([0.0, -0.1, 0.0])
        outside_point = self.ecef_base + np.array([0.0, -0.3, 0.0])

        cropped = CropScene(bbox)(self.make_scene_without_images(np.stack([inside_point, outside_point])))

        self.assertEqual(cropped.scene_bbox.dtype, np.float64)
        np.testing.assert_array_equal(cropped.scene_bbox, np.array(bbox, dtype=np.float64))
        np.testing.assert_array_equal(cropped.points, inside_point[np.newaxis, :])

    def test_crop_scene_to_points_bbox_keeps_float64_precision(self):
        # In float32 the min y of -4780000.2 rounds up to -4780000.0, which would drop the first two points.
        points = self.ecef_base + np.array([[0.0, -0.2, 0.0], [0.1, -0.1, 0.1], [0.2, 0.0, 0.2]])

        cropped = CropSceneToPoints(margin=0.0)(self.make_scene_without_images(points))

        expected_bbox = np.concatenate([points.min(axis=0), points.max(axis=0)])
        self.assertEqual(cropped.scene_bbox.dtype, np.float64)
        np.testing.assert_array_equal(cropped.scene_bbox, expected_bbox)
        # With margin 0 the bbox is exactly the points' extent, and its bounds are inclusive, so every point is kept
        np.testing.assert_array_equal(cropped.points, points)

    def test_crop_scene_to_points_margin_matches_docstring(self):
        # A unit cube: margin 0.1 expands the box by 10% of its size, 5% on each side
        points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]])

        expanded = CropSceneToPoints(margin=0.1)(self.make_scene_without_images(points))
        np.testing.assert_allclose(expanded.scene_bbox, [-0.05, -0.05, -0.05, 1.05, 1.05, 1.05])
        np.testing.assert_array_equal(expanded.points, points)

        shrunk = CropSceneToPoints(margin=-0.1)(self.make_scene_without_images(points))
        np.testing.assert_allclose(shrunk.scene_bbox, [0.05, 0.05, 0.05, 0.95, 0.95, 0.95])
        np.testing.assert_array_equal(shrunk.points, points[2:3])

    def test_crop_scene_copies_bbox(self):
        # Mutating the caller's array after construction must not change the transform's bounding box
        bbox = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
        transform = CropScene(bbox)
        bbox[3] = 100.0

        points = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]])
        cropped = transform(self.make_scene_without_images(points))
        np.testing.assert_array_equal(cropped.scene_bbox, [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(cropped.points, points[:1])

    def test_crop_scene_state_dict_does_not_alias_bbox(self):
        transform = CropScene([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
        transform.state_dict()["bbox"][3] = 100.0
        np.testing.assert_array_equal(transform.state_dict()["bbox"], [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])

    def test_crop_scene_rejects_invalid_bbox(self):
        invalid_bboxes = [
            [1.0, 0.0, 0.0, -1.0, 1.0, 1.0],  # min > max
            [0.0, 0.0, 0.0, float("nan"), 1.0, 1.0],
            [0.0, 0.0, 0.0, float("inf"), 1.0, 1.0],
            5.0,  # a scalar would otherwise broadcast to a single-point box
            [0.0, 0.0, 0.0],
            torch.zeros(3, dtype=torch.float64),
        ]
        for bbox in invalid_bboxes:
            with self.assertRaises(ValueError, msg=f"bbox={bbox}"):
                CropScene(bbox)

    def test_crop_scene_to_points_rejects_invalid_margin(self):
        for margin in (-1.0, -2.0, float("nan"), float("inf"), True, "0.1", None):
            with self.assertRaises(ValueError, msg=f"margin={margin!r}"):
                CropSceneToPoints(margin=margin)  # type: ignore[arg-type]

    def test_crop_scene_accepts_cuda_and_requires_grad_tensors(self):
        expected = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]
        bboxes = [torch.tensor(expected, requires_grad=True)]
        if torch.cuda.is_available():
            bboxes.append(torch.tensor(expected, device="cuda"))
        for bbox in bboxes:
            np.testing.assert_array_equal(CropScene(bbox).state_dict()["bbox"], expected)

    def test_crop_scene_to_points_rejects_degenerate_scene(self):
        single_location = np.repeat(self.ecef_base[np.newaxis, :], 3, axis=0)
        for points in (single_location, np.zeros((0, 3))):
            with self.assertRaises(ValueError, msg=f"{len(points)} points"):
                CropSceneToPoints(margin=0.1)(self.make_scene_without_images(points))

    def test_crop_scene_to_points_loads_v1_margin(self):
        # Version 1.0.0 padded each side by 2 * margin * size, which a 2.0.0 margin 4x larger reproduces
        state_dict = CropSceneToPoints(margin=0.1).state_dict()
        state_dict["version"] = "1.0.0"
        state_dict["margin"] = 0.025
        loaded = CropSceneToPoints.from_state_dict(state_dict)
        self.assertEqual(loaded.state_dict()["margin"], 0.1)
        self.assertEqual(loaded.state_dict()["version"], "2.0.0")

        # A 1.0.0 margin <= -0.25 inverted the box, so it cannot be loaded
        state_dict["margin"] = -0.25
        with self.assertRaises(ValueError):
            CropSceneToPoints.from_state_dict(state_dict)


if __name__ == "__main__":
    unittest.main()
