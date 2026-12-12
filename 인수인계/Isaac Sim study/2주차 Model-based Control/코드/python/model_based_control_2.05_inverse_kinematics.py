"""3자유도 매니퓰레이터의 해석적 역기구학을 검증하는 Isaac Lab 예제."""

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
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass



# ============================================================
# 2. 로봇 기구학 파라미터
# 베이스 오프셋과 링크 길이 등 해석 기구학 상수를 정의
# ============================================================
BASE_OFFSET = 0.1

D1 = 0.2

L2 = 0.4

L3 = 0.3

H = BASE_OFFSET + D1       # 0.3 m


# ============================================================
# 3. DH 링크 변환
# 하나의 관절에 대한 DH 동차 변환 행렬을 생성
# ============================================================
def dh_transform(a, alpha, d, theta, device):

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
# 4. 순기구학 계산
# 관절각과 링크 파라미터로 말단장치의 위치 또는 자세를 계산
# ============================================================
def forward_kinematics(q1, q2, q3, device):
    """
    최종 DH Table

    i   a_i   alpha_i   d_i   theta_i
    --------------------------------------------
    1   0     +90 deg   0.2   q1
    2   0.4    0 deg    0     90 deg - q2
    3   0.3    0 deg    0     -q3

    실제 관절의 + 방향:
        q2 > 0 : 전방으로 굽힘
        q3 > 0 : 전방으로 굽힘
    """

    T_b0 = torch.eye(
        4,
        dtype=torch.float32,
        device=device,
    )

    T_b0[2, 3] = BASE_OFFSET


    T_01 = dh_transform(
        a=0.0,
        alpha=math.pi / 2.0,
        d=D1,
        theta=q1,
        device=device,
    )


    T_12 = dh_transform(
        a=L2,
        alpha=0.0,
        d=0.0,
        theta=math.pi / 2.0 - q2,
        device=device,
    )


    T_23 = dh_transform(
        a=L3,
        alpha=0.0,
        d=0.0,
        theta=-q3,
        device=device,
    )


    T_b3 = (
        T_b0
        @ T_01
        @ T_12
        @ T_23
    )

    ee_pos = T_b3[:3, 3]

    return T_b3, ee_pos


# ============================================================
# 5. 관절각 정규화
# 각도 차이를 -π부터 π 범위로 정규화
# ============================================================
def wrap_to_pi(angle):
    """Angle을 [-pi, pi)로 변환."""

    return (
        (angle + math.pi)
        % (2.0 * math.pi)
        - math.pi
    )


# ============================================================
# 6. 관절 제한 내 각도 선택
# 동일한 revolute angle 중 실제 joint limit 안에 들어오는 값을 선택를 담당
# ============================================================
def fit_angle_to_joint_limit(
    angle,
    lower,
    upper,
    current_angle,
):
    """
    동일한 revolute angle 중 실제 joint limit 안에 들어오는 값을 선택.

    예:
        -170 deg == 190 deg

    가능한 값 중 현재 관절각과 가장 가까운 것을 반환.
    """

    base_angle = wrap_to_pi(angle)

    candidates = []

    for k in range(-2, 3):

        candidate = (
            base_angle
            + 2.0 * math.pi * k
        )

        if (
            candidate >= lower - 1.0e-6
            and candidate <= upper + 1.0e-6
        ):
            candidates.append(candidate)


    if len(candidates) == 0:
        return None


    best = min(
        candidates,
        key=lambda q: abs(q - current_angle),
    )

    return best


# ============================================================
# 7. 역기구학 계산
# 목표 위치의 관절각 후보를 계산하고 기준 자세에 가까운 유효 해를 선택
# ============================================================
def inverse_kinematics(
    x,
    y,
    z,
    joint_limits,
    current_q,
):
    """
    Yaw-Pitch-Pitch 3-DOF analytical IK.

    Returns
    -------
    solutions : list
        관절 제한까지 만족하는 IK solution 목록.

    status : str
        도달 가능 / 불가능 이유.
    """

    radial = math.sqrt(
        x * x + y * y
    )

    z_local = z - H


    D = math.sqrt(
        radial * radial
        + z_local * z_local
    )



    min_reach = abs(L2 - L3)
    max_reach = L2 + L3

    tolerance = 1.0e-7


    if D > max_reach + tolerance:

        return [], (
            f"목표가 너무 멉니다. "
            f"D={D:.4f} m > "
            f"L2+L3={max_reach:.4f} m"
        )


    if D < min_reach - tolerance:

        return [], (
            f"목표가 너무 가깝습니다. "
            f"D={D:.4f} m < "
            f"|L2-L3|={min_reach:.4f} m"
        )



    C3 = (
        D * D
        - L2 * L2
        - L3 * L3
    ) / (
        2.0 * L2 * L3
    )


    if C3 > 1.0 + tolerance or C3 < -1.0 - tolerance:

        return [], (
            f"|C3| > 1 : C3={C3:.6f}"
        )


    C3 = max(
        -1.0,
        min(1.0, C3),
    )


    S3_abs = math.sqrt(
        max(
            0.0,
            1.0 - C3 * C3,
        )
    )



    if radial < 1.0e-8:

        yaw_branches = [
            (
                float(current_q[0]),
                0.0,
            )
        ]

    else:

        q1_primary = math.atan2(
            y,
            x,
        )

        yaw_branches = [
            (
                q1_primary,
                radial,
            ),

            (
                q1_primary + math.pi,
                -radial,
            ),
        ]


    solutions = []



    for q1_raw, signed_radial in yaw_branches:

        for elbow_sign in (+1.0, -1.0):

            S3 = (
                elbow_sign
                * S3_abs
            )


            q3_raw = math.atan2(
                S3,
                C3,
            )


            beta = math.atan2(
                signed_radial,
                z_local,
            )


            gamma = math.atan2(
                L3 * math.sin(q3_raw),
                L2 + L3 * math.cos(q3_raw),
            )


            q2_raw = (
                beta
                - gamma
            )


            raw_solution = [
                q1_raw,
                q2_raw,
                q3_raw,
            ]



            fitted_solution = []

            valid = True


            for joint_index in range(3):

                lower = float(
                    joint_limits[
                        joint_index,
                        0,
                    ]
                )

                upper = float(
                    joint_limits[
                        joint_index,
                        1,
                    ]
                )

                current_angle = float(
                    current_q[
                        joint_index
                    ]
                )


                q_fitted = (
                    fit_angle_to_joint_limit(
                        raw_solution[
                            joint_index
                        ],
                        lower,
                        upper,
                        current_angle,
                    )
                )


                if q_fitted is None:

                    valid = False
                    break


                fitted_solution.append(
                    q_fitted
                )


            if valid:

                is_duplicate = False

                for existing in solutions:

                    diff = sum(
                        (
                            existing[i]
                            - fitted_solution[i]
                        ) ** 2
                        for i in range(3)
                    )

                    if diff < 1.0e-10:
                        is_duplicate = True
                        break


                if not is_duplicate:

                    solutions.append(
                        fitted_solution
                    )



    if len(solutions) == 0:

        return [], (
            "기하학적으로는 도달 가능하지만 "
            "모든 IK 해가 Joint Limit을 벗어납니다."
        )



    def solution_distance(solution):

        return math.sqrt(
            sum(
                (
                    solution[i]
                    - float(current_q[i])
                ) ** 2
                for i in range(3)
            )
        )


    solutions.sort(
        key=solution_distance
    )


    return solutions, "reachable"


@configclass
# ============================================================
# 8. 매니퓰레이터 장면 구성
# 커스텀 로봇, 작업대, 물체, 지면, 조명을 장면에 배치
# ============================================================
class ManipulatorSceneCfg(InteractiveSceneCfg):

    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )


    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            intensity=3000.0,
            color=(1.0, 1.0, 1.0),
        ),
    )


    robot = ArticulationCfg(

        prim_path="{ENV_REGEX_NS}/Robot",

        spawn=sim_utils.UsdFileCfg(

            usd_path=str(
                Path(__file__).resolve().parents[1]
                / "model/3dof_custom_manipulator/custom_3dof_manipulator.usd"
            ),

            rigid_props=(
                sim_utils.RigidBodyPropertiesCfg()
            ),

            articulation_props=(
                sim_utils.ArticulationRootPropertiesCfg()
            ),
        ),


        init_state=ArticulationCfg.InitialStateCfg(

            pos=(0.0, 0.0, 1.0),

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
# 9. 관절 제한 출력
# 시뮬레이터가 읽은 관절별 위치 제한을 각도 단위로 출력
# ============================================================
def print_joint_limits(
    joint_names,
    joint_limits,
):

    print("\n" + "=" * 65)
    print("Joint Limits")
    print("=" * 65)

    for i, name in enumerate(
        joint_names
    ):

        lower = float(
            joint_limits[i, 0]
        )

        upper = float(
            joint_limits[i, 1]
        )

        print(
            f"{name:8s}: "
            f"{lower: .4f} ~ {upper: .4f} rad "
            f"("
            f"{math.degrees(lower): .2f} ~ "
            f"{math.degrees(upper): .2f} deg"
            f")"
        )

    print("=" * 65)


# ============================================================
# 10. 목표 위치 입력과 검증
# 사용자가 reachable target을 입력할 때까지 반복를 담당
# ============================================================
def get_target_from_user(
    joint_limits,
    current_q,
    device,
):
    """
    사용자가 reachable target을 입력할 때까지 반복.

    입력:
        x y z

    예:
        0.2 0.1 0.8

    종료:
        q
    """

    while True:

        print("\n" + "=" * 65)
        print("Target position 입력")
        print("Base 좌표계 {b} 기준 [m]")
        print("예:  0.20  0.10  0.80")
        print("종료: q")
        print("=" * 65)


        try:

            user_input = input(
                "x y z > "
            ).strip()

        except (
            KeyboardInterrupt,
            EOFError,
        ):

            return None


        if user_input.lower() in [
            "q",
            "quit",
            "exit",
        ]:
            return None


        user_input = (
            user_input
            .replace(",", " ")
        )


        values = user_input.split()


        if len(values) != 3:

            print(
                "[Error] x y z 세 값을 입력하세요."
            )

            continue


        try:

            x = float(values[0])
            y = float(values[1])
            z = float(values[2])

        except ValueError:

            print(
                "[Error] 숫자로 입력하세요."
            )

            continue


        solutions, status = inverse_kinematics(
            x=x,
            y=y,
            z=z,
            joint_limits=joint_limits,
            current_q=current_q,
        )


        if len(solutions) == 0:

            print("\n[Unreachable]")
            print(status)

            continue


        best_solution = solutions[0]


        q_target = torch.tensor(
            best_solution,
            dtype=torch.float32,
            device=device,
        )


        print("\n[Reachable]")
        print(
            f"Target Position = "
            f"({x:.4f}, {y:.4f}, {z:.4f}) m"
        )


        print(
            f"Valid IK solutions: "
            f"{len(solutions)}"
        )


        for i, solution in enumerate(
            solutions
        ):

            print(
                f"  Solution {i + 1}: "
                f"q1={math.degrees(solution[0]): .2f} deg, "
                f"q2={math.degrees(solution[1]): .2f} deg, "
                f"q3={math.degrees(solution[2]): .2f} deg"
            )


        print("\nSelected IK solution:")

        print(
            f"q1 = "
            f"{math.degrees(best_solution[0]):.2f} deg"
        )

        print(
            f"q2 = "
            f"{math.degrees(best_solution[1]):.2f} deg"
        )

        print(
            f"q3 = "
            f"{math.degrees(best_solution[2]):.2f} deg"
        )


        target_position = torch.tensor(
            [x, y, z],
            dtype=torch.float32,
            device=device,
        )


        return (
            q_target,
            target_position,
        )


# ============================================================
# 11. 시뮬레이션 제어 실행
# 로봇 상태를 읽고 목표를 적용하면서 물리 시뮬레이션을 반복
# ============================================================
def run_simulator(
    sim,
    scene,
):

    robot: Articulation = scene["robot"]

    sim_dt = sim.get_physics_dt()


    joint_ids, joint_names = (
        robot.find_joints(
            r"^joint_[0-2]$"
        )
    )


    print(
        "\nControlled joints:",
        joint_names,
    )


    joint_limits = (
        robot.data
        .soft_joint_pos_limits[
            0,
            joint_ids,
            :
        ]
        .detach()
        .cpu()
    )


    print_joint_limits(
        joint_names,
        joint_limits,
    )


    joint_position_target = (
        robot.data
        .default_joint_pos
        .clone()
    )


    zero_target = torch.zeros(
        3,
        dtype=torch.float32,
        device=robot.device,
    )


    joint_position_target[
        :,
        joint_ids,
    ] = zero_target


    for _ in range(20):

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


    print("\nInitial joint state: (0, 0, 0)")


    current_q = (
        robot.data.joint_pos[
            0,
            joint_ids,
        ]
        .detach()
        .clone()
    )


    result = get_target_from_user(
        joint_limits=joint_limits,
        current_q=current_q.cpu(),
        device=robot.device,
    )


    if result is None:
        return


    q_target, target_position = result


    print("\n>>> Moving to target...")


    joint_threshold = 0.025


    while simulation_app.is_running():

        current_q = robot.data.joint_pos[
            0,
            joint_ids,
        ]


        joint_position_target[
            :,
            joint_ids,
        ] = q_target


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


        joint_error = (
            torch.linalg.vector_norm(
                current_q
                - q_target
            )
        )


        if joint_error.item() < joint_threshold:

            _, actual_ee_position = (
                forward_kinematics(
                    current_q[0],
                    current_q[1],
                    current_q[2],
                    robot.device,
                )
            )


            position_error = (
                torch.linalg.vector_norm(
                    actual_ee_position
                    - target_position
                )
            )


            print("\n" + "=" * 65)
            print("Target Reached")
            print("=" * 65)


            print("\nActual joint angles")

            print(
                f"q1 = "
                f"{current_q[0].item():.4f} rad "
                f"("
                f"{math.degrees(current_q[0].item()):.2f} deg"
                f")"
            )

            print(
                f"q2 = "
                f"{current_q[1].item():.4f} rad "
                f"("
                f"{math.degrees(current_q[1].item()):.2f} deg"
                f")"
            )

            print(
                f"q3 = "
                f"{current_q[2].item():.4f} rad "
                f"("
                f"{math.degrees(current_q[2].item()):.2f} deg"
                f")"
            )


            print("\nRequested position")

            print(
                f"x = {target_position[0].item():.4f} m"
            )

            print(
                f"y = {target_position[1].item():.4f} m"
            )

            print(
                f"z = {target_position[2].item():.4f} m"
            )


            print("\nDH-FK actual position")

            print(
                f"x = {actual_ee_position[0].item():.4f} m"
            )

            print(
                f"y = {actual_ee_position[1].item():.4f} m"
            )

            print(
                f"z = {actual_ee_position[2].item():.4f} m"
            )


            print(
                f"\nPosition Error = "
                f"{position_error.item():.6f} m"
            )

            print("=" * 65)


            result = get_target_from_user(
                joint_limits=joint_limits,
                current_q=current_q.detach().cpu(),
                device=robot.device,
            )


            if result is None:

                print("\nSimulation 종료")
                return


            q_target, target_position = result


            print("\n>>> Moving to new target...")


# ============================================================
# 12. 시뮬레이션 초기화와 실행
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
# 13. 프로그램 종료 처리
# 직접 실행된 경우 진입 함수를 호출하고 시뮬레이션을 종료
# ============================================================
if __name__ == "__main__":

    try:

        main()

    finally:

        simulation_app.close()
