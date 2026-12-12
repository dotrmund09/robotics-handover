"""DH 순기구학과 PhysX 말단장치 위치를 비교하는 Isaac Lab 예제."""

# ============================================================
# 1. Isaac Sim 시작
# 다른 Isaac Lab 모듈보다 먼저 시뮬레이션 애플리케이션을 시작
# ============================================================
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=False)
simulation_app = app_launcher.app


import math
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
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR


# ============================================================
# 2. 쿼터니언 회전 변환
# Isaac Lab quaternion 순서:를 담당
# ============================================================
def quaternion_to_rotation_matrix(quat):
    """
    Isaac Lab quaternion 순서:
        quat = [w, x, y, z]

    출력:
        R_wb : Base 좌표계의 방향을 World에서 표현한 회전행렬
    """

    w = quat[0]
    x = quat[1]
    y = quat[2]
    z = quat[3]

    R = torch.zeros(
        (3, 3),
        dtype=torch.float32,
        device=quat.device,
    )

    R[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[0, 1] = 2.0 * (x * y - z * w)
    R[0, 2] = 2.0 * (x * z + y * w)

    R[1, 0] = 2.0 * (x * y + z * w)
    R[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[1, 2] = 2.0 * (y * z - x * w)

    R[2, 0] = 2.0 * (x * z - y * w)
    R[2, 1] = 2.0 * (y * z + x * w)
    R[2, 2] = 1.0 - 2.0 * (x * x + y * y)

    return R


# ============================================================
# 3. 월드·베이스 좌표 변환
# 로봇의 월드 자세에서 베이스 기준 변환과 역변환을 계산
# ============================================================
def make_world_base_transforms(base_pos_w, base_quat_w):
    """
    ^W T_b
        Base 좌표의 점을 World 좌표로 변환

        ^W p = ^W T_b ^b p

    ^b T_W
        World 좌표의 점을 Base 좌표로 변환

        ^b p = ^b T_W ^W p
    """

    R_wb = quaternion_to_rotation_matrix(base_quat_w)

    T_wb = torch.eye(
        4,
        dtype=torch.float32,
        device=base_pos_w.device,
    )

    T_wb[:3, :3] = R_wb
    T_wb[:3, 3] = base_pos_w

    T_bw = torch.eye(
        4,
        dtype=torch.float32,
        device=base_pos_w.device,
    )

    R_bw = R_wb.T
    p_bw = -(R_bw @ base_pos_w)

    T_bw[:3, :3] = R_bw
    T_bw[:3, 3] = p_bw

    return T_wb, T_bw


# ============================================================
# 4. DH 링크 변환
# 하나의 관절에 대한 DH 동차 변환 행렬을 생성
# ============================================================
def dh_transform(a, alpha, d, theta, device):
    """
    표준 DH 변환

    ^(i-1)T_i
        =
        Rz(theta_i)
        Tz(d_i)
        Tx(a_i)
        Rx(alpha_i)
    """

    ct = torch.cos(theta)
    st = torch.sin(theta)

    ca = math.cos(alpha)
    sa = math.sin(alpha)

    T = torch.zeros(
        (4, 4),
        dtype=torch.float32,
        device=device,
    )

    T[0, 0] = ct
    T[0, 1] = -st * ca
    T[0, 2] = st * sa
    T[0, 3] = a * ct

    T[1, 0] = st
    T[1, 1] = ct * ca
    T[1, 2] = -ct * sa
    T[1, 3] = a * st

    T[2, 0] = 0.0
    T[2, 1] = sa
    T[2, 2] = ca
    T[2, 3] = d

    T[3, 0] = 0.0
    T[3, 1] = 0.0
    T[3, 2] = 0.0
    T[3, 3] = 1.0

    return T


# ============================================================
# 5. 순기구학 계산
# 관절각과 링크 파라미터로 말단장치의 위치 또는 자세를 계산
# ============================================================
def forward_kinematics(
    q1,
    q2,
    q3,
    base_pos_w,
    base_quat_w,
    device,
):
    """
    ==========================================================
    Standard DH Table
    ==========================================================

    i      a_i      alpha_i      d_i       theta_i
    ----------------------------------------------------------
    1      0.0       +90 deg      0.2        q1
    2      0.4         0 deg      0.0        90 deg + q2
    3      0.3         0 deg      0.0        q3


    Base {b} -> Frame {0}

        z 방향으로 +0.1 m


    전체 순기구학

    ^W T_3
        =
    ^W T_b
    ^b T_0
    ^0 T_1
    ^1 T_2
    ^2 T_3
    ==========================================================
    """

    T_wb, T_bw = make_world_base_transforms(
        base_pos_w,
        base_quat_w,
    )

    T_b0 = torch.eye(
        4,
        dtype=torch.float32,
        device=device,
    )

    T_b0[2, 3] = 0.1

    T_01 = dh_transform(
        a=0.0,
        alpha=math.radians(90.0),
        d=0.2,
        theta=q1,
        device=device,
    )

    T_12 = dh_transform(
        a=0.4,
        alpha=0.0,
        d=0.0,
        theta=q2 + math.pi / 2.0,
        device=device,
    )

    T_23 = dh_transform(
        a=0.3,
        alpha=0.0,
        d=0.0,
        theta=q3,
        device=device,
    )

    T_b3 = (
        T_b0
        @ T_01
        @ T_12
        @ T_23
    )

    ee_pos_b = T_b3[:3, 3]

    T_w3 = T_wb @ T_b3

    ee_pos_w = T_w3[:3, 3]

    return (
        T_wb,
        T_bw,
        T_b0,
        T_01,
        T_12,
        T_23,
        T_b3,
        T_w3,
        ee_pos_b,
        ee_pos_w,
    )


@configclass
# ============================================================
# 6. 매니퓰레이터 장면 구성
# 커스텀 로봇, 작업대, 물체, 지면, 조명을 장면에 배치
# ============================================================
class ManipulatorSceneCfg(InteractiveSceneCfg):
    """DH 순기구학 확인용 3-DOF Manipulator Scene."""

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

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",

        spawn=sim_utils.UsdFileCfg(
            usd_path=str(
                Path(__file__).resolve().parents[1]
                / "model/3dof_custom_manipulator/custom_3dof_manipulator.usd"
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            articulation_props=(
                sim_utils.ArticulationRootPropertiesCfg()
            ),
        ),

        init_state=ArticulationCfg.InitialStateCfg(

            pos=(-0.35, 0.0, 1.0),

            rot=(1.0, 0.0, 0.0, 0.0),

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


# ============================================================
# 7. 순기구학 결과 출력
# 관절별 변환 행렬과 계산된 말단장치 좌표를 출력
# ============================================================
def print_fk_result(
    target_name,
    q,
    base_pos_w,
    base_quat_w,
    T_wb,
    T_bw,
    T_b0,
    T_01,
    T_12,
    T_23,
    T_b3,
    T_w3,
    ee_pos_b,
    ee_pos_w,
):

    print("\n" + "=" * 78)
    print(f"Target {target_name} Reached")
    print("=" * 78)

    print("\n[Joint Angles]")

    print(
        f"q1 = {q[0].item(): .4f} rad "
        f"({math.degrees(q[0].item()): .2f} deg)"
    )

    print(
        f"q2 = {q[1].item(): .4f} rad "
        f"({math.degrees(q[1].item()): .2f} deg)"
    )

    print(
        f"q3 = {q[2].item(): .4f} rad "
        f"({math.degrees(q[2].item()): .2f} deg)"
    )

    print(
        f"theta2 = 90 deg + q2 = "
        f"{90.0 + math.degrees(q[1].item()): .2f} deg"
    )

    print("\n[Robot Base Pose in World]")

    print(
        f"Position = "
        f"[{base_pos_w[0].item():.4f}, "
        f"{base_pos_w[1].item():.4f}, "
        f"{base_pos_w[2].item():.4f}] m"
    )

    print(
        f"Quaternion (w,x,y,z) = "
        f"[{base_quat_w[0].item():.4f}, "
        f"{base_quat_w[1].item():.4f}, "
        f"{base_quat_w[2].item():.4f}, "
        f"{base_quat_w[3].item():.4f}]"
    )

    print("\n^W T_b   [Base -> World]")
    print(T_wb.detach().cpu())

    print("\n^b T_W   [World -> Base]")
    print(T_bw.detach().cpu())

    print("\n^b T_0")
    print(T_b0.detach().cpu())

    print("\n^0 T_1")
    print(T_01.detach().cpu())

    print("\n^1 T_2")
    print(T_12.detach().cpu())

    print("\n^2 T_3")
    print(T_23.detach().cpu())

    print("\n^b T_3   [EE in Base]")
    print(T_b3.detach().cpu())

    print("\n^W T_3   [EE in World]")
    print(T_w3.detach().cpu())

    print("\n[EE Position in Base Frame]")

    print(
        f"x_b = {ee_pos_b[0].item(): .4f} m"
    )

    print(
        f"y_b = {ee_pos_b[1].item(): .4f} m"
    )

    print(
        f"z_b = {ee_pos_b[2].item(): .4f} m"
    )

    print("\n[EE Position in World Frame]")

    print(
        f"x_w = {ee_pos_w[0].item(): .4f} m"
    )

    print(
        f"y_w = {ee_pos_w[1].item(): .4f} m"
    )

    print(
        f"z_w = {ee_pos_w[2].item(): .4f} m"
    )

    print("=" * 78)


# ============================================================
# 8. 시뮬레이션 제어 실행
# 로봇 상태를 읽고 목표를 적용하면서 물리 시뮬레이션을 반복
# ============================================================
def run_simulator(
    sim: sim_utils.SimulationContext,
    scene: InteractiveScene,
):

    robot: Articulation = scene["robot"]

    sim_dt = sim.get_physics_dt()

    joint_ids, joint_names = robot.find_joints(
        r"^joint_[0-2]$"
    )

    print("\nControlled joints:")
    print(joint_names)

    joint_target_a = torch.tensor(
        [
            0.5,
            0.35,
            0.25,
        ],
        dtype=torch.float32,
        device=robot.device,
    )

    joint_target_b = torch.tensor(
        [
            -0.5,
            -0.35,
            -0.25,
        ],
        dtype=torch.float32,
        device=robot.device,
    )

    print("\nTarget A")
    print(joint_target_a)

    print("\nTarget B")
    print(joint_target_b)

    joint_position_target = (
        robot.data.default_joint_pos.clone()
    )

    current_target = joint_target_a.clone()
    target_mode = "A"

    threshold = 0.025

    print("\n>>> Moving towards Target A...")

    while simulation_app.is_running():

        q = robot.data.joint_pos[
            0,
            joint_ids,
        ]

        q1 = q[0]
        q2 = q[1]
        q3 = q[2]

        base_pos_w = robot.data.root_pos_w[0]
        base_quat_w = robot.data.root_quat_w[0]

        (
            T_wb,
            T_bw,
            T_b0,
            T_01,
            T_12,
            T_23,
            T_b3,
            T_w3,
            ee_pos_b,
            ee_pos_w,
        ) = forward_kinematics(
            q1=q1,
            q2=q2,
            q3=q3,
            base_pos_w=base_pos_w,
            base_quat_w=base_quat_w,
            device=robot.device,
        )

        error = torch.linalg.vector_norm(
            q - current_target
        )

        if error.item() < threshold:

            print_fk_result(
                target_name=target_mode,
                q=q,
                base_pos_w=base_pos_w,
                base_quat_w=base_quat_w,
                T_wb=T_wb,
                T_bw=T_bw,
                T_b0=T_b0,
                T_01=T_01,
                T_12=T_12,
                T_23=T_23,
                T_b3=T_b3,
                T_w3=T_w3,
                ee_pos_b=ee_pos_b,
                ee_pos_w=ee_pos_w,
            )

            if target_mode == "A":

                current_target = joint_target_b.clone()
                target_mode = "B"

                print(
                    "\n>>> Moving towards Target B..."
                )

            else:

                current_target = joint_target_a.clone()
                target_mode = "A"

                print(
                    "\n>>> Moving towards Target A..."
                )

        joint_position_target[
            :,
            joint_ids,
        ] = current_target

        robot.set_joint_position_target(
            joint_position_target[
                :,
                joint_ids,
            ],
            joint_ids=joint_ids,
        )

        scene.write_data_to_sim()

        sim.step()

        scene.update(sim_dt)


# ============================================================
# 9. 시뮬레이션 초기화와 실행
# 시뮬레이션 문맥과 장면을 만든 뒤 실행 함수를 호출
# ============================================================
def main():

    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 75.0,
    )

    sim = sim_utils.SimulationContext(
        sim_cfg
    )

    scene_cfg = ManipulatorSceneCfg(
        num_envs=1,
        env_spacing=2.0,
    )

    scene = InteractiveScene(
        scene_cfg
    )

    sim.reset()
    scene.reset()

    print("\nSimulation initialized.")

    run_simulator(
        sim,
        scene,
    )


# ============================================================
# 10. 프로그램 종료 처리
# 직접 실행된 경우 진입 함수를 호출하고 시뮬레이션을 종료
# ============================================================
if __name__ == "__main__":

    try:
        main()

    finally:
        simulation_app.close()
