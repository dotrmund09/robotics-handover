#!/usr/bin/env python3
"""Computer Vision 1.1: capture four synchronized RGB-D views.

Default output: ./결과/computer_vision_1.1_rgbd/view_###/.
Next step: computer_vision_1.2_fuse_pointclouds.py.

The four fixed cameras use the exact view positions requested by ``myenv.py``.
They are specified directly in the World frame using the ROS optical
convention, so this script contains no Franka, IK, or end-effector transform
logic.  The robot-only 180-degree roll from myenv View 4 is intentionally
removed so every saved image remains upright.

Each ``view_###`` directory contains:

* ``rgb.png``
* ``depth_m.npy`` (metric float32 image-plane depth)
* ``depth_colored.png``
* ``pointcloud_world.ply`` (RGB point cloud in World coordinates)
* ``metadata.yaml``

The optional uint16 depth image and run-level summary code are retained below
as comments so they can be enabled again if needed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "결과" / "computer_vision_1.1_rgbd"

parser = argparse.ArgumentParser(
    description="Capture four synchronized fixed-camera RGB-D views without Franka."
)
parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
parser.add_argument("--settle-steps", type=int, default=120)
parser.add_argument("--min-depth", type=float, default=0.05)
parser.add_argument("--max-depth", type=float, default=2.0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.settle_steps < 0:
    parser.error("--settle-steps must be nonnegative")
if args_cli.min_depth < 0.0 or args_cli.max_depth <= args_cli.min_depth:
    parser.error("depth range must satisfy 0 <= min-depth < max-depth")

# RTX camera rendering is required even when --headless is used.
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


# Isaac Sim / Isaac Lab imports must follow AppLauncher creation.
import os
from typing import Any

import cv2
import numpy as np
import open3d as o3d
import yaml
from scipy.spatial.transform import Rotation

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR


# Exact target camera poses from myenv.py without robot IK residuals.
# Quaternion order is wxyz and the convention is ROS optical (+Z forward,
# +X right, +Y down). Every optical +Z axis points at (0, 0, 1.15).
STATIC_CAMERA_POSES_ROS = (
    (
        (0.30, 0.00, 1.50),
        (-0.24, 0.66, 0.66, -0.24),
    ),
    (
        (0.18, 0.28, 1.47),
        (-0.11, 0.25, 0.88, -0.37),
    ),
    (
        (0.30, -0.18, 1.48),
        (-0.34, 0.79, 0.45, -0.19),
    ),
    (
        (-0.12, -0.12, 1.32),
        (0.35, -0.85, 0.35, -0.14),
    ),
)


def make_camera_cfg(index: int) -> CameraCfg:
    """지정한 view의 World pose와 공통 intrinsic으로 고정 카메라 설정을 만든다."""
    position, quaternion = STATIC_CAMERA_POSES_ROS[index]
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Camera_{index}",
        width=640,
        height=480,

        update_latest_camera_pose=True,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=8.0,
            # 아래 두 값은 PinholeCameraCfg 기본값과 같아 생략 가능하다.
            # focus_distance=400.0,
            # horizontal_aperture=20.955,
            clipping_range=(0.02, 5.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=position,
            rot=quaternion,
            convention="ros",
        ),
    )


@configclass
class StaticMultiCameraSceneCfg(InteractiveSceneCfg):
    """The myenv tabletop and object, with four cameras and no robot."""

    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(50.0, 50.0),
            color=(0.0, 0.0, 0.0),
        ),
    )

    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(1.0, 1.0, 1.0),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.5, 0.5, 0.5)
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5)),
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            intensity=4000.0,
            color=(1.0, 1.0, 1.0),
        ),
    )

    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object1",
        spawn=sim_utils.UsdFileCfg(
            usd_path=(
                f"{ISAAC_NUCLEUS_DIR}/Props/YCB/"
                "Axis_Aligned_Physics/003_cracker_box.usd"
            ),
            scale=(0.9, 0.9, 0.9),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.03),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    camera_0 = make_camera_cfg(0)
    camera_1 = make_camera_cfg(1)
    camera_2 = make_camera_cfg(2)
    camera_3 = make_camera_cfg(3)


def colorize_depth(
    depth_m: np.ndarray, min_depth: float, max_depth: float
) -> np.ndarray:
    """미터 단위 depth를 가까운 곳은 빨강, 먼 곳은 파랑인 컬러 영상으로 만든다."""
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


def backproject_to_world(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsic: np.ndarray,
    camera_position_world: np.ndarray,
    camera_quaternion_world_wxyz: np.ndarray,
    min_depth: float,
    max_depth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """RGB-D와 intrinsic, ROS optical 카메라 pose로 World RGB point cloud를 복원한다."""
    valid = (
        np.isfinite(depth_m)
        & (depth_m > min_depth)
        & (depth_m < max_depth)
    )
    rows, columns = np.nonzero(valid)
    z = depth_m[rows, columns].astype(np.float64)
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    x = (columns.astype(np.float64) - cx) * z / fx
    y = (rows.astype(np.float64) - cy) * z / fy
    points_camera_ros = np.column_stack((x, y, z))

    quaternion_xyzw = camera_quaternion_world_wxyz[[1, 2, 3, 0]]
    rotation_world_camera = Rotation.from_quat(quaternion_xyzw).as_matrix()
    points_world = points_camera_ros @ rotation_world_camera.T
    points_world += camera_position_world
    colors = rgb[rows, columns].astype(np.float64) / 255.0
    return points_world, colors


def read_camera(camera: Any) -> dict[str, np.ndarray]:
    """동시 렌더 후 한 카메라의 RGB-D, intrinsic, World pose를 CPU로 복사한다."""
    rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
    depth_m = (
        camera.data.output["distance_to_image_plane"][0]
        .squeeze(-1)
        .detach()
        .cpu()
        .numpy()
    )
    return {
        "rgb": rgb.astype(np.uint8, copy=False),
        "depth_m": depth_m.astype(np.float32, copy=False),
        "intrinsic": camera.data.intrinsic_matrices[0].detach().cpu().numpy(),
        "camera_position_world": camera.data.pos_w[0].detach().cpu().numpy(),
        "camera_quaternion_world_wxyz": (
            camera.data.quat_w_ros[0].detach().cpu().numpy()
        ),
    }


def save_capture(
    output_dir: Path,
    capture: dict[str, np.ndarray],
    target_position_world: np.ndarray,
    min_depth: float,
    max_depth: float,
) -> dict[str, Any]:
    """한 view의 RGB-D, depth 시각화, calibration, World PLY를 폴더에 저장한다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb = capture["rgb"]
    depth_m = capture["depth_m"]

    rgb_path = output_dir / "rgb.png"
    depth_npy_path = output_dir / "depth_m.npy"
    colored_depth_path = output_dir / "depth_colored.png"
    cloud_path = output_dir / "pointcloud_world.ply"
    metadata_path = output_dir / "metadata.yaml"

    # 선택 출력: depth_m.npy와 같은 depth를 uint16 mm 단위로 중복 저장한다.
    # 필요할 때 아래 경로와 저장 블록을 함께 주석 해제한다.
    # depth_mm_path = output_dir / "depth_mm.png"

    if not cv2.imwrite(
        os.fspath(rgb_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ):
        raise OSError(f"Failed to save RGB image: {rgb_path}")
    np.save(depth_npy_path, depth_m)

    # depth_mm = np.zeros(depth_m.shape, dtype=np.uint16)
    # finite_positive = np.isfinite(depth_m) & (depth_m > 0.0)
    # depth_mm[finite_positive] = np.clip(
    #     depth_m[finite_positive] * 1000.0, 0.0, 65535.0
    # ).astype(np.uint16)
    # if not cv2.imwrite(os.fspath(depth_mm_path), depth_mm):
    #     raise OSError(f"Failed to save millimetre depth: {depth_mm_path}")
    if not cv2.imwrite(
        os.fspath(colored_depth_path),
        colorize_depth(depth_m, min_depth, max_depth),
    ):
        raise OSError(f"Failed to save colored depth: {colored_depth_path}")

    points_world, colors = backproject_to_world(
        rgb,
        depth_m,
        capture["intrinsic"],
        capture["camera_position_world"],
        capture["camera_quaternion_world_wxyz"],
        min_depth,
        max_depth,
    )
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points_world)
    point_cloud.colors = o3d.utility.Vector3dVector(colors)
    if not o3d.io.write_point_cloud(os.fspath(cloud_path), point_cloud):
        raise OSError(f"Failed to save point cloud: {cloud_path}")

    metadata = {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "intrinsic_matrix": capture["intrinsic"].tolist(),
        "camera_convention": "ros",
        "camera_position_world": capture["camera_position_world"].tolist(),
        "camera_quaternion_world_wxyz": (
            capture["camera_quaternion_world_wxyz"].tolist()
        ),
        "target_object_position_world": target_position_world.tolist(),
        "depth_type": "distance_to_image_plane",
        "pointcloud_frame": "World",
        "pointcloud_points": int(len(points_world)),
        "depth_visualization_range_m": [min_depth, max_depth],
    }
    with metadata_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(metadata, file, sort_keys=False)
    return metadata


def main() -> None:
    """로봇 없는 scene을 진행한 뒤 카메라 4대를 같은 frame에서 촬영하고 저장한다."""
    output_root = args_cli.output_dir.expanduser().resolve()
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 60.0, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view(eye=(3.0, 3.0, 2.5), target=(0.0, 0.0, 1.0))

    scene_cfg = StaticMultiCameraSceneCfg(num_envs=1, env_spacing=4.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    sim_dt = sim.get_physics_dt()
    for _ in range(args_cli.settle_steps):
        # 제어 명령이나 외력을 쓰지 않으므로 이 호출은 필요하지 않다.
        # scene.write_data_to_sim()
        sim.step(render=True)  # GUI에서 물체가 떨어지는 과정을 표시한다.
    scene.update(sim_dt)

    cameras = [scene[f"camera_{index}"] for index in range(4)]

    # No physics step occurs between these updates: all four outputs correspond
    # to the same settled scene state and render frame.
    sim.render()
    sim.render()
    for camera in cameras:
        camera.update(dt=0.0, force_recompute=True)
    captures = [read_camera(camera) for camera in cameras]
    target_position_world = (
        scene["object"].data.root_pos_w[0].detach().cpu().numpy()
    )

    # 선택 출력: 각 view의 metadata.yaml과 내용이 중복되는 실행 요약이다.
    # summary: dict[str, Any] = {
    #     "camera_pose_source": "exact myenv.py target views; no IK residuals",
    #     "camera_convention": "ros",
    #     "synchronized_scene_state": True,
    #     "robot_present": False,
    #     "views": {},
    # }
    for index, capture in enumerate(captures):
        view_name = f"view_{index:03d}"
        metadata = save_capture(
            output_root / view_name,
            capture,
            target_position_world,
            args_cli.min_depth,
            args_cli.max_depth,
        )
        # summary["views"][view_name] = {
        #     "directory": os.fspath(output_root / view_name),
        #     "pointcloud_points": metadata["pointcloud_points"],
        # }
        print(
            f"[SAVE] {view_name}: {metadata['pointcloud_points']:,} points -> "
            f"{output_root / view_name}"
        )

    # save_capture()가 view 폴더를 생성하므로 별도 mkdir도 필요하지 않다.
    # output_root.mkdir(parents=True, exist_ok=True)
    # with (output_root / "capture_summary.yaml").open(
    #     "w", encoding="utf-8"
    # ) as file:
    #     yaml.safe_dump(summary, file, sort_keys=False)
    print(f"[DONE] synchronized four-camera capture: {output_root}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
