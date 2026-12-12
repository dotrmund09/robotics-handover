"""관절 목표를 왕복 추종하며 말단장치 위치를 읽는 예제."""

# ============================================================
# 1. Isaac Sim 시작
# 다른 Isaac Lab 모듈보다 먼저 시뮬레이션 애플리케이션을 시작
# ============================================================
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=False)
simulation_app = app_launcher.app

from pathlib import Path
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import (
    Articulation,
    ArticulationCfg,
    AssetBaseCfg,
    RigidObjectCfg,
)
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR


@configclass
# ============================================================
# 2. 테이블 위 로봇 장면 구성
# 커스텀 로봇, 테이블, 물체, 지면, 조명을 장면에 배치
# ============================================================
class CustomManipulatorOnTableCfg(InteractiveSceneCfg):
    """테이블 위 3-DOF 매니퓰레이터 장면 설정."""

    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(1.0, 1.0, 1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5),
        ),
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            intensity=4000.0,
            color=(1.0, 1.0, 1.0),
        ),
    )

    object_0 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=(
                f"{ISAAC_NUCLEUS_DIR}/Props/YCB/"
                "Axis_Aligned_Physics/003_cracker_box.usd"
            ),
            scale=(0.9, 0.9, 0.9),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.3, 0.0, 1.2),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    my_robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(
                Path(__file__).resolve().parents[1]
                / "model/3dof_custom_manipulator/custom_3dof_manipulator.usd"
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(-0.35, 0.0, 1.0),
            joint_pos={
                "joint_0": 0.0,
                "joint_1": 0.0,
                "joint_2": 0.0,
            },
        ),
        actuators={
            "arm_actuators": ImplicitActuatorCfg(
                joint_names_expr=[
                    "joint_0",
                    "joint_1",
                    "joint_2",
                ],
                stiffness=400.0,
                damping=40.0,
            ),
        },
    )

    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        update_period=0.0,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/link_3",
                name="ee_link",
                offset=OffsetCfg(
                    pos=(0.0, 0.0, 0.3),
                    rot=(1.0, 0.0, 0.0, 0.0),
                ),
            ),
        ],
    )


# ============================================================
# 3. 시뮬레이션 제어 실행
# 로봇 상태를 읽고 목표를 적용하면서 물리 시뮬레이션을 반복
# ============================================================
def run_simulator(
    sim: sim_utils.SimulationContext,
    scene: InteractiveScene,
):
    """관절을 왕복 제어하고 목표 도달 시 가상 EE의 월드 자세를 출력한다."""

    robot: Articulation = scene["my_robot"]
    ee_frame = scene["ee_frame"]
    sim_dt = sim.get_physics_dt()

    controlled_joint_ids, controlled_joint_names = robot.find_joints(
        r"^joint_[0-2]$"
    )

    print("[Info] Robot body names:", robot.body_names)
    print("[Info] Controlled joints:", controlled_joint_names)

    joint_position_target = robot.data.default_joint_pos.clone()

    joint_target_a = torch.tensor(
        [0.5, 0.35, 0.25],
        dtype=torch.float32,
        device=robot.device,
    )

    joint_target_b = torch.tensor(
        [-0.5, -0.35, -0.25],
        dtype=torch.float32,
        device=robot.device,
    )

    current_target = joint_target_a.clone()
    target_mode = "A"  # 현재 이동 중인 목표 ("A" 또는 "B")
    threshold = 0.025

    print("\n[Start] Moving towards Target A...")

    while simulation_app.is_running():
        current_joint_pos = robot.data.joint_pos[:, controlled_joint_ids]
        ee_pos_w = ee_frame.data.target_pos_w[:, 0, :]
        ee_quat_w = ee_frame.data.target_quat_w[:, 0, :]

        error_to_a = torch.linalg.vector_norm(
            current_joint_pos - joint_target_a,
            dim=-1,
        )
        error_to_b = torch.linalg.vector_norm(
            current_joint_pos - joint_target_b,
            dim=-1,
        )

        if target_mode == "A" and torch.all(error_to_a < threshold):
            print("\n" + "=" * 65)
            print("[Event] Target A Reached!")
            print(
                f"[Env 0] EE Pos  (x, y, z) : "
                f"[{ee_pos_w[0, 0]:.4f}, {ee_pos_w[0, 1]:.4f}, {ee_pos_w[0, 2]:.4f}] m"
            )
            print(
                f"[Env 0] EE Quat (w, x, y, z): "
                f"[{ee_quat_w[0, 0]:.4f}, {ee_quat_w[0, 1]:.4f}, {ee_quat_w[0, 2]:.4f}, {ee_quat_w[0, 3]:.4f}]"
            )
            print("=" * 65)
            current_target = joint_target_b
            target_mode = "B"
            print(">>> Moving towards Target B...")

        elif target_mode == "B" and torch.all(error_to_b < threshold):
            print("\n" + "=" * 65)
            print("[Event] Target B Reached!")
            print(
                f"[Env 0] EE Pos  (x, y, z) : "
                f"[{ee_pos_w[0, 0]:.4f}, {ee_pos_w[0, 1]:.4f}, {ee_pos_w[0, 2]:.4f}] m"
            )
            print(
                f"[Env 0] EE Quat (w, x, y, z): "
                f"[{ee_quat_w[0, 0]:.4f}, {ee_quat_w[0, 1]:.4f}, {ee_quat_w[0, 2]:.4f}, {ee_quat_w[0, 3]:.4f}]"
            )
            print("=" * 65)
            current_target = joint_target_a
            target_mode = "A"
            print(">>> Moving towards Target A...")

        joint_position_target[:, controlled_joint_ids] = current_target

        robot.set_joint_position_target(
            joint_position_target[:, controlled_joint_ids],
            joint_ids=controlled_joint_ids,
        )

        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)


# ============================================================
# 4. 시뮬레이션 초기화와 실행
# 시뮬레이션 문맥과 장면을 만든 뒤 실행 함수를 호출
# ============================================================
def main():
    """시뮬레이터와 장면을 생성하고 제어 루프를 실행한다."""

    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 75.0,
    )
    sim = sim_utils.SimulationContext(sim_cfg)

    scene_cfg = CustomManipulatorOnTableCfg(
        num_envs=1,
        env_spacing=2.0,
    )
    scene = InteractiveScene(scene_cfg)

    sim.reset()

    run_simulator(
        sim,
        scene,
    )


# ============================================================
# 5. 프로그램 종료 처리
# 직접 실행된 경우 진입 함수를 호출하고 시뮬레이션을 종료
# ============================================================
if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
