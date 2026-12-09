#!/usr/bin/env python3
"""Computer Vision 1.2: fuse RGB-D captures in the Isaac Sim World frame.

Input layout::

    결과/computer_vision_1.1_rgbd/view_###/
        rgb.png
        depth_m.npy
        metadata.yaml

``metadata.yaml`` contains the intrinsic matrix and the actual ROS optical
camera pose in World.  Therefore no additional hand-eye calibration or robot
forward kinematics is required:

    point_world = R_world_camera @ point_camera_ros + position_world_camera
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import yaml
from scipy.spatial.transform import Rotation


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CAPTURE_DIR = SCRIPT_DIR / "결과" / "computer_vision_1.1_rgbd"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "결과" / "computer_vision_1.2_fusion" / "fusion"
DEFAULT_VIEW_OUTPUT_DIR = SCRIPT_DIR / "결과" / "computer_vision_1.2_fusion" / "views"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Computer Vision 1.2: fuse RGB-D captures into World-frame point clouds."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_CAPTURE_DIR,
        help="Directory containing view_### folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory (default: ./결과/computer_vision_1.2_fusion/fusion).",
    )
    parser.add_argument(
        "--view-output-dir",
        type=Path,
        default=DEFAULT_VIEW_OUTPUT_DIR,
        help=(
            "Directory for per-view RGB, colored depth, and reconstructed "
            "point clouds (default: ./결과/computer_vision_1.2_fusion/views)."
        ),
    )
    parser.add_argument("--min-depth", type=float, default=0.05)
    parser.add_argument("--max-depth", type=float, default=2.0)
    parser.add_argument("--voxel-size", type=float, default=0.003)
    parser.add_argument(
        "--crop-min",
        type=float,
        nargs=3,
        default=(-0.16, -0.16, -0.145),
        metavar=("X", "Y", "Z"),
        help="Object crop minimum relative to target_object_position_world.",
    )
    parser.add_argument(
        "--crop-max",
        type=float,
        nargs=3,
        default=(0.16, 0.16, 0.16),
        metavar=("X", "Y", "Z"),
        help="Object crop maximum relative to target_object_position_world.",
    )
    parser.add_argument("--outlier-neighbors", type=int, default=30)
    parser.add_argument("--outlier-std", type=float, default=2.0)
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Open an interactive Open3D window after fusion.",
    )
    return parser.parse_args()


def load_view(view_dir: Path) -> dict[str, np.ndarray]:
    """Load one capture using metadata.yaml as the authoritative calibration."""
    metadata_path = view_dir / "metadata.yaml"
    rgb_path = view_dir / "rgb.png"
    depth_path = view_dir / "depth_m.npy"

    for path in (metadata_path, rgb_path, depth_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required capture file: {path}")

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = yaml.safe_load(file)

    convention = metadata.get("camera_convention")
    if convention != "ros":
        raise ValueError(
            f"{metadata_path}: camera_convention must be 'ros', got {convention!r}"
        )

    rgb_bgr = cv2.imread(os.fspath(rgb_path), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise ValueError(f"Failed to read RGB image: {rgb_path}")
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    depth_m = np.load(depth_path).astype(np.float32, copy=False)

    if depth_m.shape != rgb.shape[:2]:
        raise ValueError(
            f"{view_dir}: RGB shape {rgb.shape[:2]} and depth shape "
            f"{depth_m.shape} do not match"
        )

    intrinsic = np.asarray(metadata["intrinsic_matrix"], dtype=np.float64)
    camera_position_world = np.asarray(
        metadata["camera_position_world"], dtype=np.float64
    )
    quaternion_wxyz = np.asarray(
        metadata["camera_quaternion_world_wxyz"], dtype=np.float64
    )
    target_position_world = np.asarray(
        metadata["target_object_position_world"], dtype=np.float64
    )

    if intrinsic.shape != (3, 3):
        raise ValueError(f"{metadata_path}: intrinsic_matrix must be 3x3")
    if camera_position_world.shape != (3,) or quaternion_wxyz.shape != (4,):
        raise ValueError(f"{metadata_path}: invalid camera pose shape")

    quaternion_norm = np.linalg.norm(quaternion_wxyz)
    if quaternion_norm < 1.0e-12:
        raise ValueError(f"{metadata_path}: camera quaternion has zero norm")
    quaternion_wxyz = quaternion_wxyz / quaternion_norm

    return {
        "rgb": rgb,
        "depth_m": depth_m,
        "intrinsic": intrinsic,
        "camera_position_world": camera_position_world,
        "camera_quaternion_world_wxyz": quaternion_wxyz,
        "target_position_world": target_position_world,
    }


def backproject_ros(
    depth_m: np.ndarray,
    rgb: np.ndarray,
    intrinsic: np.ndarray,
    min_depth: float,
    max_depth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project image-plane depth into the ROS optical camera frame."""
    valid = np.isfinite(depth_m) & (depth_m > min_depth) & (depth_m < max_depth)
    rows, cols = np.nonzero(valid)
    z = depth_m[rows, cols].astype(np.float64)

    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    x = (cols.astype(np.float64) - cx) * z / fx
    y = (rows.astype(np.float64) - cy) * z / fy

    points_camera_ros = np.column_stack((x, y, z))
    colors = rgb[rows, cols].astype(np.float64) / 255.0
    return points_camera_ros, colors


def camera_to_world(
    points_camera_ros: np.ndarray,
    camera_position_world: np.ndarray,
    quaternion_world_camera_wxyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform ROS optical camera points into World coordinates."""
    # scipy uses xyzw while Isaac Lab metadata uses wxyz.
    quaternion_xyzw = quaternion_world_camera_wxyz[[1, 2, 3, 0]]
    rotation_world_camera = Rotation.from_quat(quaternion_xyzw).as_matrix()
    points_world = points_camera_ros @ rotation_world_camera.T
    points_world += camera_position_world
    return points_world, rotation_world_camera


def make_point_cloud(points: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)
    point_cloud.colors = o3d.utility.Vector3dVector(colors)
    return point_cloud


def colorize_depth(
    depth_m: np.ndarray, min_depth: float, max_depth: float
) -> np.ndarray:
    """Create a consistent near-red/far-blue depth visualization."""
    valid = np.isfinite(depth_m) & (depth_m > min_depth) & (depth_m < max_depth)
    normalized = np.zeros(depth_m.shape, dtype=np.uint8)
    normalized[valid] = np.clip(
        (max_depth - depth_m[valid]) / (max_depth - min_depth) * 255.0,
        0.0,
        255.0,
    ).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


def save_view_outputs(
    output_dir: Path,
    rgb: np.ndarray,
    depth_m: np.ndarray,
    points_world: np.ndarray,
    colors: np.ndarray,
    min_depth: float,
    max_depth: float,
) -> dict[str, str]:
    """Save the three requested artifacts for one camera view."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "rgb": output_dir / "rgb.png",
        "colored_depth": output_dir / "depth_colored.png",
        "pointcloud_world": output_dir / "pointcloud_world.ply",
    }
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(os.fspath(paths["rgb"]), rgb_bgr):
        raise OSError(f"Failed to save RGB image: {paths['rgb']}")
    if not cv2.imwrite(
        os.fspath(paths["colored_depth"]),
        colorize_depth(depth_m, min_depth, max_depth),
    ):
        raise OSError(f"Failed to save colored depth: {paths['colored_depth']}")
    full_resolution_cloud = make_point_cloud(points_world, colors)
    if not o3d.io.write_point_cloud(
        os.fspath(paths["pointcloud_world"]), full_resolution_cloud
    ):
        raise OSError(f"Failed to save point cloud: {paths['pointcloud_world']}")
    return {name: os.fspath(path) for name, path in paths.items()}


def clean_point_cloud(
    point_cloud: o3d.geometry.PointCloud,
    voxel_size: float,
    outlier_neighbors: int,
    outlier_std: float,
) -> o3d.geometry.PointCloud:
    point_cloud = point_cloud.voxel_down_sample(voxel_size)
    if len(point_cloud.points) >= outlier_neighbors:
        point_cloud, _ = point_cloud.remove_statistical_outlier(
            nb_neighbors=outlier_neighbors,
            std_ratio=outlier_std,
        )
    return point_cloud


def point_cloud_bounds(point_cloud: o3d.geometry.PointCloud) -> dict[str, list[float]]:
    points = np.asarray(point_cloud.points)
    if len(points) == 0:
        return {"min": [], "max": []}
    return {
        "min": points.min(axis=0).tolist(),
        "max": points.max(axis=0).tolist(),
    }


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    view_output_dir = args.view_output_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    view_dirs = [Path(path) for path in sorted(glob.glob(os.fspath(input_dir / "view_*")))]
    if not view_dirs:
        raise FileNotFoundError(f"No view_### directories found in {input_dir}")

    merged_scene = o3d.geometry.PointCloud()
    camera_transforms: list[np.ndarray] = []
    target_positions: list[np.ndarray] = []
    per_view_counts: dict[str, int] = {}
    per_view_outputs: dict[str, dict[str, str]] = {}

    for view_dir in view_dirs:
        view = load_view(view_dir)
        points_camera, colors = backproject_ros(
            view["depth_m"],
            view["rgb"],
            view["intrinsic"],
            args.min_depth,
            args.max_depth,
        )
        points_world, rotation_world_camera = camera_to_world(
            points_camera,
            view["camera_position_world"],
            view["camera_quaternion_world_wxyz"],
        )

        per_view_outputs[view_dir.name] = save_view_outputs(
            view_output_dir / view_dir.name,
            view["rgb"],
            view["depth_m"],
            points_world,
            colors,
            args.min_depth,
            args.max_depth,
        )

        view_cloud = make_point_cloud(points_world, colors)
        view_cloud = view_cloud.voxel_down_sample(args.voxel_size)
        merged_scene += view_cloud
        per_view_counts[view_dir.name] = len(view_cloud.points)
        target_positions.append(view["target_position_world"])

        transform_world_camera = np.eye(4)
        transform_world_camera[:3, :3] = rotation_world_camera
        transform_world_camera[:3, 3] = view["camera_position_world"]
        camera_transforms.append(transform_world_camera)

        print(
            f"[VIEW] {view_dir.name}: raw={len(points_world):,}, "
            f"voxel={len(view_cloud.points):,}"
        )
        print(f"[EXPORT] {view_dir.name}: {view_output_dir / view_dir.name}")

    merged_scene = clean_point_cloud(
        merged_scene,
        args.voxel_size,
        args.outlier_neighbors,
        args.outlier_std,
    )

    target_position_world = np.median(np.stack(target_positions), axis=0)
    crop_min = target_position_world + np.asarray(args.crop_min)
    crop_max = target_position_world + np.asarray(args.crop_max)
    object_aabb = o3d.geometry.AxisAlignedBoundingBox(crop_min, crop_max)
    merged_object = merged_scene.crop(object_aabb)
    merged_object = clean_point_cloud(
        merged_object,
        args.voxel_size,
        args.outlier_neighbors,
        args.outlier_std,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    scene_path = output_dir / "merged_scene.ply"
    object_path = output_dir / "merged_object.ply"
    o3d.io.write_point_cloud(os.fspath(scene_path), merged_scene)
    o3d.io.write_point_cloud(os.fspath(object_path), merged_object)

    summary = {
        "input_dir": os.fspath(input_dir),
        "views": per_view_counts,
        "per_view_output_dir": os.fspath(view_output_dir),
        "per_view_files": per_view_outputs,
        "camera_convention": "ros",
        "transform": "point_world = R_world_camera @ point_camera_ros + position_world_camera",
        "voxel_size_m": args.voxel_size,
        "depth_range_m": [args.min_depth, args.max_depth],
        "target_object_position_world": target_position_world.tolist(),
        "object_crop_world_min": crop_min.tolist(),
        "object_crop_world_max": crop_max.tolist(),
        "merged_scene_points": len(merged_scene.points),
        "merged_object_points": len(merged_object.points),
        "merged_scene_bounds": point_cloud_bounds(merged_scene),
        "merged_object_bounds": point_cloud_bounds(merged_object),
    }
    with (output_dir / "fusion_summary.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(summary, file, sort_keys=False)

    print(f"[FUSION] scene:  {len(merged_scene.points):,} points -> {scene_path}")
    print(f"[FUSION] object: {len(merged_object.points):,} points -> {object_path}")

    if args.visualize:
        geometries: list[o3d.geometry.Geometry] = [merged_object]
        geometries.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.15))
        for transform_world_camera in camera_transforms:
            camera_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
            camera_frame.transform(transform_world_camera)
            geometries.append(camera_frame)
        o3d.visualization.draw_geometries(
            geometries,
            window_name="Multi-View RGB-D Fusion (World / ROS optical)",
            width=1280,
            height=720,
        )


if __name__ == "__main__":
    main()
