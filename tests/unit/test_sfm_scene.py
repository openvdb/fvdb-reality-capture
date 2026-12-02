# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#

import json
import pathlib
import tempfile
import unittest

import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

from fvdb_reality_capture import CameraModel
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
    DownsampleImages,
    NormalizeScene,
)

from .common import remove_point_indices_from_scene, sfm_scenes_match


class BasicSfmSceneTest(unittest.TestCase):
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

    def test_dataset_exists(self):
        self.assertTrue(self.dataset_path.exists(), "Dataset path does not exist.")

    def test_transform_scene(self):
        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        self.assertEqual(len(scene.images), self.expected_num_images)

        translation = np.array([10.0, 0.0, 0.0])
        rotation = R.from_euler("xyz", 2.0 * np.pi * np.random.rand(3)).as_matrix()
        scaling = np.diag([1.0, 2.0, 1.0])
        transform_matrix = np.eye(4)
        transform_matrix[:3, :3] = rotation @ scaling
        transform_matrix[:3, 3] = translation

        transformed_scene = scene.apply_transformation_matrix(transform_matrix)

        self.assertTrue(
            np.allclose(transformed_scene.transformation_matrix, transform_matrix @ scene.transformation_matrix)
        )
        self.assertEqual(len(transformed_scene.images), len(scene.images))
        self.assertEqual(len(transformed_scene.cameras), len(scene.cameras))
        self.assertEqual(len(transformed_scene.points), len(scene.points))

        expected_c2w = np.stack([transform_matrix @ image.camera_to_world_matrix for image in scene.images], axis=0)
        expected_w2c = np.stack([np.linalg.inv(expected_c2w[i]) for i in range(len(scene.images))], axis=0)

        self.assertTrue(np.allclose(transformed_scene.camera_to_world_matrices, expected_c2w))
        self.assertTrue(np.allclose(transformed_scene.world_to_camera_matrices, expected_w2c))
        self.assertTrue(np.allclose(transformed_scene.projection_matrices, scene.projection_matrices))

        expected_positions = expected_c2w[:, :3, 3]
        self.assertTrue(np.allclose(transformed_scene.image_camera_positions, expected_positions))

        expected_points = (transform_matrix[:3, :3] @ scene.points.T + transform_matrix[:3, 3][:, None]).T
        self.assertTrue(np.allclose(transformed_scene.points, expected_points))

    def test_select_images(self):
        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        self.assertEqual(len(scene.images), self.expected_num_images)

        select_every_other = list(range(0, len(scene.images), 2))
        selected_scene = scene.select_images(select_every_other)

        self.assertTrue(np.all(scene.transformation_matrix == selected_scene.transformation_matrix))
        self.assertEqual(selected_scene.num_images, len(select_every_other))
        self.assertEqual(len(selected_scene.projection_matrices), len(select_every_other))
        self.assertEqual(len(selected_scene.image_camera_positions), len(select_every_other))
        self.assertEqual(len(selected_scene.image_sizes), len(select_every_other))
        self.assertEqual(len(selected_scene.images), len(select_every_other))
        self.assertEqual(len(selected_scene.world_to_camera_matrices), len(select_every_other))
        self.assertEqual(len(selected_scene.camera_to_world_matrices), len(select_every_other))
        self.assertEqual(len(selected_scene.cameras), len(scene.cameras))
        self.assertEqual(selected_scene.num_cameras, scene.num_cameras)
        self.assertEqual(len(scene.points), len(selected_scene.points))
        self.assertEqual(len(scene.points_rgb), len(selected_scene.points_rgb))
        self.assertEqual(len(scene.points_err), len(selected_scene.points_err))
        self.assertTrue(np.all(selected_scene.scene_bbox == scene.scene_bbox))

    def test_select_images_with_duplicates(self):
        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        self.assertEqual(len(scene.images), self.expected_num_images)

        select_duplicated = list(range(0, len(scene.images), 2)) * 3
        selected_scene = scene.select_images(select_duplicated)

        self.assertTrue(np.all(scene.transformation_matrix == selected_scene.transformation_matrix))
        self.assertEqual(selected_scene.num_images, len(select_duplicated))
        self.assertEqual(len(selected_scene.projection_matrices), len(select_duplicated))
        self.assertEqual(len(selected_scene.image_camera_positions), len(select_duplicated))
        self.assertEqual(len(selected_scene.image_sizes), len(select_duplicated))
        self.assertEqual(len(selected_scene.images), len(select_duplicated))
        self.assertEqual(len(selected_scene.world_to_camera_matrices), len(select_duplicated))
        self.assertEqual(len(selected_scene.camera_to_world_matrices), len(select_duplicated))
        self.assertEqual(len(selected_scene.cameras), len(scene.cameras))
        self.assertEqual(selected_scene.num_cameras, scene.num_cameras)
        self.assertEqual(len(scene.points), len(selected_scene.points))
        self.assertEqual(len(scene.points_rgb), len(selected_scene.points_rgb))
        self.assertEqual(len(scene.points_err), len(selected_scene.points_err))
        self.assertTrue(np.all(selected_scene.scene_bbox == scene.scene_bbox))

        for i, im in enumerate(selected_scene.images):
            expected_im = scene.images[select_duplicated[i]]
            self.assertEqual(im.image_id, expected_im.image_id)
            self.assertEqual(im.image_path, expected_im.image_path)
            self.assertTrue(np.all(im.camera_to_world_matrix == expected_im.camera_to_world_matrix))
            self.assertTrue(np.all(im.world_to_camera_matrix == expected_im.world_to_camera_matrix))
            self.assertTrue(np.all(im.image_size == expected_im.image_size))
            self.assertTrue(np.all(im.point_indices == expected_im.point_indices))
            self.assertEqual(im.camera_id, expected_im.camera_id)

    def test_filter_images(self):
        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        self.assertEqual(len(scene.images), self.expected_num_images)
        every_other_mask = np.array([i % 2 == 0 for i in range(len(scene.images))])
        filtered_scene = scene.filter_images(every_other_mask)

        self.assertTrue(np.all(scene.transformation_matrix == filtered_scene.transformation_matrix))
        self.assertEqual(filtered_scene.num_images, every_other_mask.sum())
        self.assertEqual(len(filtered_scene.projection_matrices), every_other_mask.sum())
        self.assertEqual(len(filtered_scene.image_camera_positions), every_other_mask.sum())
        self.assertEqual(len(filtered_scene.image_sizes), every_other_mask.sum())
        self.assertEqual(len(filtered_scene.images), every_other_mask.sum())
        self.assertEqual(len(filtered_scene.world_to_camera_matrices), every_other_mask.sum())
        self.assertEqual(len(filtered_scene.camera_to_world_matrices), every_other_mask.sum())
        self.assertEqual(len(filtered_scene.cameras), len(scene.cameras))
        self.assertEqual(filtered_scene.num_cameras, scene.num_cameras)
        self.assertEqual(len(scene.points), len(filtered_scene.points))
        self.assertEqual(len(scene.points_rgb), len(filtered_scene.points_rgb))
        self.assertEqual(len(scene.points_err), len(filtered_scene.points_err))
        self.assertTrue(np.all(filtered_scene.scene_bbox == scene.scene_bbox))

    def test_filter_images_empty_mask(self):
        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        self.assertEqual(len(scene.images), self.expected_num_images)
        empty_mask = np.zeros(len(scene.images), dtype=bool)
        filtered_scene = scene.filter_images(empty_mask)

        self.assertTrue(np.all(scene.transformation_matrix == filtered_scene.transformation_matrix))
        self.assertEqual(filtered_scene.num_images, empty_mask.sum())
        self.assertEqual(len(filtered_scene.projection_matrices), empty_mask.sum())
        self.assertEqual(len(filtered_scene.image_camera_positions), empty_mask.sum())
        self.assertEqual(len(filtered_scene.image_sizes), empty_mask.sum())
        self.assertEqual(len(filtered_scene.images), empty_mask.sum())
        self.assertEqual(len(filtered_scene.world_to_camera_matrices), empty_mask.sum())
        self.assertEqual(len(filtered_scene.camera_to_world_matrices), empty_mask.sum())
        self.assertEqual(len(filtered_scene.cameras), len(scene.cameras))
        self.assertEqual(filtered_scene.num_cameras, scene.num_cameras)
        self.assertEqual(len(scene.points), len(filtered_scene.points))
        self.assertEqual(len(scene.points_rgb), len(filtered_scene.points_rgb))
        self.assertEqual(len(scene.points_err), len(filtered_scene.points_err))
        self.assertTrue(np.all(filtered_scene.scene_bbox == scene.scene_bbox))

    def test_filter_points(self):
        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        self.assertEqual(len(scene.images), self.expected_num_images)
        self.assertTrue(scene.points is not None)
        original_num_points = len(scene.points)

        every_other_mask = np.array([i % 2 == 0 for i in range(original_num_points)])

        filtered_scene = scene.filter_points(every_other_mask)

        self.assertTrue(filtered_scene.points is not None)
        self.assertLessEqual(len(filtered_scene.points), every_other_mask.sum())
        self.assertLessEqual(len(filtered_scene.points_rgb), every_other_mask.sum())
        self.assertLessEqual(len(filtered_scene.points_err), every_other_mask.sum())
        for image in filtered_scene.images:
            assert image.point_indices is not None
            self.assertTrue(np.all(image.point_indices >= 0))
            self.assertTrue(np.all(image.point_indices < filtered_scene.points.shape[0]))

    def test_load_from_colmap(self):
        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)

        self.assertEqual(len(scene.cameras), self.expected_num_cameras)
        self.assertEqual(len(scene.images), self.expected_num_images)

        for camera_id, camera_metadata in scene.cameras.items():
            self.assertIsInstance(camera_metadata, SfmCameraMetadata)
            expected_h = self.expected_image_resolutions[camera_id][0]
            expected_w = self.expected_image_resolutions[camera_id][1]
            self.assertEqual(camera_metadata.height, expected_h)
            self.assertEqual(camera_metadata.width, expected_w)

        for i, image_metadata in enumerate(scene.images):
            self.assertIsInstance(image_metadata, SfmPosedImageMetadata)
            # These are big images so only test a few of them
            if i % 20 == 0:
                img = cv2.imread(image_metadata.image_path)
                assert img is not None
                self.assertTrue(img.shape[0] == image_metadata.camera_metadata.height)
                self.assertTrue(img.shape[1] == image_metadata.camera_metadata.width)

    def test_save_load_basic(self):
        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)
        state_dict = scene.state_dict()
        loaded_scene = SfmScene.from_state_dict(state_dict)
        self.assertTrue(sfm_scenes_match(scene, loaded_scene))

    def test_save_load_after_transform(self):
        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)
        scene = Compose(
            NormalizeScene(normalization_type="similarity"), DownsampleImages(16), CropScene(self.crop_bounds)
        )(scene)
        state_dict = scene.state_dict()
        loaded_scene = SfmScene.from_state_dict(state_dict)
        self.assertTrue(sfm_scenes_match(scene, loaded_scene))

    def test_save_load_basic_no_point_indices(self):
        scene: SfmScene = SfmScene.from_colmap(self.dataset_path)
        scene_no_points = remove_point_indices_from_scene(scene)
        state_dict = scene_no_points.state_dict()
        loaded_scene = SfmScene.from_state_dict(state_dict)
        self.assertTrue(sfm_scenes_match(scene_no_points, loaded_scene))


class LargeCoordinatePrecisionTest(unittest.TestCase):
    """
    Scenes with large world coordinates (e.g. ECEF, ~6.4e6 m from the Earth's center) must keep float64
    precision. At these magnitudes the float32 spacing is 0.25-0.5 m, so casting to float32 collapses
    nearby points into duplicates and shifts the scene's georeferencing transform.
    """

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp_dir.name)

        # Four points 5 cm apart at ECEF magnitudes. All four round to the same float32 point.
        self.base = np.array([4751250.750213, 2171520.520182, 3647132.026718], dtype=np.float64)
        offsets = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]], dtype=np.float64)
        self.points = self.base + offsets
        assert len(np.unique(self.points.astype(np.float32), axis=0)) == 1

    def tearDown(self):
        self.temp_dir.cleanup()

    def _make_scene(self) -> SfmScene:
        camera_metadata = SfmCameraMetadata(
            img_width=640,
            img_height=480,
            fx=500.0,
            fy=500.0,
            cx=320.0,
            cy=240.0,
            camera_model=CameraModel.PINHOLE,
            distortion_coeffs=np.empty((0,), dtype=np.float32),
        )
        camera_to_world = np.eye(4, dtype=np.float64)
        camera_to_world[:3, 3] = self.base + np.array([0.0, 0.0, 50.0])
        image_metadata = SfmPosedImageMetadata(
            world_to_camera_matrix=np.linalg.inv(camera_to_world),
            camera_to_world_matrix=camera_to_world,
            camera_metadata=camera_metadata,
            camera_id=1,
            image_path=str(self.root / "image.jpg"),
            mask_path="",
            point_indices=np.arange(len(self.points), dtype=np.int32),
            image_id=0,
        )
        cache = SfmCache.get_cache(self.root / "cache_root", "precision_test_cache", "Precision test cache")
        return SfmScene(
            cameras={1: camera_metadata},
            images=[image_metadata],
            points=self.points.copy(),
            points_err=np.zeros((len(self.points),), dtype=np.float32),
            points_rgb=np.zeros((len(self.points), 3), dtype=np.uint8),
            scene_bbox=None,
            transformation_matrix=np.eye(4, dtype=np.float64),
            cache=cache,
        )

    def test_save_load_preserves_ecef_points(self):
        scene = self._make_scene()

        loaded_scene = SfmScene.from_state_dict(scene.state_dict())

        self.assertEqual(loaded_scene.points.dtype, np.float64)
        np.testing.assert_array_equal(loaded_scene.points, self.points)

    def test_save_load_preserves_ecef2enu_transformation_matrix(self):
        scene = NormalizeScene(normalization_type="ecef2enu")(self._make_scene())

        loaded_scene = SfmScene.from_state_dict(scene.state_dict())

        # The ECEF -> ENU translation is ~6.4e6 m, so a float32 round trip would move it by up to ~0.5 m.
        self.assertEqual(loaded_scene.transformation_matrix.dtype, np.float64)
        np.testing.assert_array_equal(loaded_scene.transformation_matrix, scene.transformation_matrix)
        np.testing.assert_array_equal(loaded_scene.points, scene.points)

    def test_constructor_stores_coordinates_as_float64(self):
        # Loaders and callers may hand in float32 arrays; the scene must still hold coordinates in float64
        num_points = len(self.points)
        scene = SfmScene(
            cameras={},
            images=[],
            points=np.zeros((num_points, 3), dtype=np.float32),
            points_err=np.zeros((num_points,), dtype=np.float32),
            points_rgb=np.zeros((num_points, 3), dtype=np.uint8),
            scene_bbox=np.array([-1, -1, -1, 1, 1, 1], dtype=np.float32),
            transformation_matrix=np.eye(4, dtype=np.float32),
            cache=SfmCache.get_cache(self.root / "cache_root", "precision_test_cache", "Precision test cache"),
        )

        self.assertEqual(scene.points.dtype, np.float64)
        self.assertEqual(scene.scene_bbox.dtype, np.float64)
        self.assertEqual(scene.transformation_matrix.dtype, np.float64)

    def test_ecef2enu_preserves_point_spacing(self):
        scene = NormalizeScene(normalization_type="ecef2enu")(self._make_scene())

        # The ECEF -> ENU transform is a rigid motion, so distances between points must be unchanged.
        self.assertEqual(len(np.unique(scene.points, axis=0)), len(self.points))
        enu_distances = np.linalg.norm(scene.points[1:] - scene.points[0], axis=1)
        np.testing.assert_allclose(enu_distances, [0.05, 0.05, 0.05], atol=1e-6)


class FromSimpleDirectoryTest(unittest.TestCase):
    """Tests for reading the points and colors in ``pointcloud.ply`` with ``SfmScene.from_simple_directory``."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp_dir.name)
        (self.root / "images").mkdir()
        cv2.imwrite(str(self.root / "images" / "000.png"), np.zeros((8, 8, 3), dtype=np.uint8))
        cameras = [
            {
                "camera_name": "cam0",
                "width": 8,
                "height": 8,
                "camera_intrinsics": [4.0, 0.0, 3.5, 0.0, 4.0, 3.5, 0.0, 0.0, 1.0],
                "world_to_camera": np.eye(4).ravel().tolist(),
                "image_path": "000.png",
            }
        ]
        (self.root / "cameras.json").write_text(json.dumps(cameras))
        self.ply_path = self.root / "pointcloud.ply"

        rng = np.random.default_rng(0)
        self.points = rng.normal(size=(100, 3)).astype(np.float32)
        self.points[1] = self.points[0]  # duplicate points must be kept
        self.colors = rng.integers(0, 256, size=(100, 3), dtype=np.uint8)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_loads_points_and_colors(self):
        trimesh.PointCloud(self.points, colors=self.colors).export(self.ply_path)

        scene = SfmScene.from_simple_directory(self.root)

        self.assertEqual(scene.points.dtype, np.float64)
        np.testing.assert_array_equal(scene.points, self.points)
        self.assertEqual(scene.points_rgb.dtype, np.uint8)
        self.assertEqual(scene.points_rgb.shape, (100, 3))
        np.testing.assert_array_equal(scene.points_rgb, self.colors)

    def test_preserves_double_precision_points(self):
        # Georeferenced points at ECEF magnitudes, 5 cm apart. All four collapse to one point in float32.
        base = np.array([4751250.750213, 2171520.520182, 3647132.026718], dtype=np.float64)
        points = base + np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]])
        colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [10, 20, 30]], dtype=np.uint8)
        vertex = np.empty(
            4, dtype=[("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
        )
        vertex["x"], vertex["y"], vertex["z"] = points.T
        vertex["red"], vertex["green"], vertex["blue"] = colors.T
        header = (
            "ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
            "property double x\nproperty double y\nproperty double z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        self.ply_path.write_bytes(header.encode("ascii") + vertex.tobytes())

        scene = SfmScene.from_simple_directory(self.root)

        np.testing.assert_array_equal(scene.points, points)
        np.testing.assert_array_equal(scene.points_rgb, colors)

    def test_loads_vertex_colors_from_mesh_ply(self):
        # A PLY with faces is still a valid point source: its vertices and vertex colors are used.
        faces = np.array([[0, 1, 2], [2, 3, 4]])
        trimesh.Trimesh(self.points, faces, vertex_colors=self.colors, process=False).export(self.ply_path)

        scene = SfmScene.from_simple_directory(self.root)

        np.testing.assert_array_equal(scene.points, self.points)
        np.testing.assert_array_equal(scene.points_rgb, self.colors)

    def test_point_cloud_without_colors_raises(self):
        trimesh.PointCloud(self.points).export(self.ply_path)

        with self.assertRaisesRegex(ValueError, "No colors found"):
            SfmScene.from_simple_directory(self.root)

    def test_mesh_without_vertex_colors_raises(self):
        # trimesh assigns default colors to meshes without vertex colors. These must not be used as point colors.
        trimesh.Trimesh(self.points, np.array([[0, 1, 2]]), process=False).export(self.ply_path)

        with self.assertRaisesRegex(ValueError, "No colors found"):
            SfmScene.from_simple_directory(self.root)


if __name__ == "__main__":
    unittest.main()
