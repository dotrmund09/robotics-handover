"""중력 보상을 포함한 관절 공간 PD 궤적 추종 결과를 저장한다."""

# ============================================================
# 1. Isaac Sim 시작
# 다른 Isaac Lab 모듈보다 먼저 시뮬레이션 애플리케이션을 시작
# ============================================================
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=False)
simulation_app = app_launcher.app

import os
import math
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg



# ============================================================
# 2. 프로젝트 경로
# 모델·설정·결과 파일의 기준이 되는 프로젝트 루트를 지정
# ============================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(PROJECT_ROOT, "model", "3dof_custom_manipulator")

USD_PATH = os.path.join(
    MODEL_DIR,
    "custom_3dof_manipulator.usd"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "결과",
    "model_based_control_2.11_trajectory_gravity",
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

if not os.path.isfile(USD_PATH):
    raise FileNotFoundError(
        f"USD file not found:\n{USD_PATH}"
    )

print("\n========================================")
print("MODEL")
print("========================================")
print("USD :", USD_PATH)
print("Output :", OUTPUT_DIR)



# ============================================================
# 3. 제어 관절 이름
# 제어할 관절을 원하는 순서대로 지정
# ============================================================
JOINT_NAMES = [
    "joint_0",
    "joint_1",
    "joint_2",
]



# ============================================================
# 4. 로봇 기구학 파라미터
# 기준 높이와 링크 길이 등 해석 기구학 상수를 정의
# ============================================================
h = 0.30
L2 = 0.40
L3 = 0.30



# ============================================================
# 5. 관절 위치 제한
# 역기구학 해를 검사할 관절별 최소·최대 각도를 정의
# ============================================================
q1_min = -math.pi / 2.0
q1_max = math.pi / 2.0

q2_min = -1.8
q2_max = 1.8

q3_min = -2.0
q3_max = 2.0

JOINT_MIN = np.array([
    q1_min,
    q2_min,
    q3_min,
], dtype=np.float64)

JOINT_MAX = np.array([
    q1_max,
    q2_max,
    q3_max,
], dtype=np.float64)



# ============================================================
# 6. 제어기 설정
# PD 이득과 중력 보상 여부 등 제어 조건을 지정
# ============================================================
KP = 400.0
KD = 40.0



# ============================================================
# 7. 궤적 속도·가속도 제한
# 사다리꼴 궤적을 만들 때 사용할 관절별 속도와 가속도 한계를 지정
# ============================================================
QDOT_MAX = np.deg2rad(np.array([
    60.0,
    60.0,
    60.0,
], dtype=np.float64))

QDDOT_MAX = np.deg2rad(np.array([
    120.0,
    120.0,
    120.0,
], dtype=np.float64))

BETA = 0.25

# ============================================================
# 8. 시간과 단계 입력 설정
# 물리 시간 간격과 목표 유지 시간 또는 궤적 시간을 설정
# ============================================================
SIM_DT = 0.002
T_MIN = 1.0

FINAL_HOLD_TIME = 1.0



# ============================================================
# 9. 말단장치 목표 위치
# 제어 또는 궤적 추종에 사용할 말단장치 목표 좌표를 정의
# ============================================================
P1 = np.array([
    0.20,
    -0.30,
    0.86,
], dtype=np.float64)

P5 = np.array([
    0.20,
    0.52,
    0.62,
], dtype=np.float64)



# ============================================================
# 10. 초기 관절 상태
# 시뮬레이션 시작 시의 관절 위치와 속도를 지정
# ============================================================
Q_INITIAL = np.array([
    0.0,
    0.0,
    0.0,
], dtype=np.float64)

DQ_INITIAL = np.array([
    0.0,
    0.0,
    0.0,
], dtype=np.float64)



# ============================================================
# 11. 관절각 정규화
# 각도 차이를 -π부터 π 범위로 정규화
# ============================================================
def wrap_to_pi(angle):
    return np.arctan2(
        np.sin(angle),
        np.cos(angle)
    )



# ============================================================
# 12. 역기구학 계산
# 목표 위치의 관절각 후보를 계산하고 기준 자세에 가까운 유효 해를 선택
# ============================================================
def solve_ik(target, q_reference):
    x = float(target[0])
    y = float(target[1])
    z = float(target[2])

    q1 = math.atan2(y, x)

    rho = math.hypot(x, y)
    z_local = z - h

    C3 = (
        rho**2
        + z_local**2
        - L2**2
        - L3**2
    ) / (2.0 * L2 * L3)

    if abs(C3) > 1.0 + 1.0e-9:
        raise RuntimeError(
            f"Unreachable target: "
            f"({x:.3f}, {y:.3f}, {z:.3f})"
        )

    C3 = np.clip(
        C3,
        -1.0,
        1.0
    )

    S3 = math.sqrt(
        max(
            0.0,
            1.0 - C3**2
        )
    )

    q3_candidates = [
        math.atan2(S3, C3),
        math.atan2(-S3, C3),
    ]

    candidates = []

    for q3 in q3_candidates:
        angle1 = math.atan2(
            rho,
            z_local
        )

        angle2 = math.atan2(
            L3 * math.sin(q3),
            L2 + L3 * math.cos(q3)
        )

        q2 = angle1 - angle2

        q2 = math.atan2(
            math.sin(q2),
            math.cos(q2)
        )

        q_candidate = np.array([
            q1,
            q2,
            q3,
        ], dtype=np.float64)

        valid = (
            np.all(q_candidate >= JOINT_MIN)
            and
            np.all(q_candidate <= JOINT_MAX)
        )

        if valid:
            candidates.append(q_candidate)

    if len(candidates) == 0:
        raise RuntimeError(
            "IK solutions exist, "
            "but none satisfy joint limits."
        )

    best_q = None
    best_cost = float("inf")

    for q_candidate in candidates:
        dq = wrap_to_pi(
            q_candidate - q_reference
        )

        cost = np.linalg.norm(dq)

        if cost < best_cost:
            best_cost = cost
            best_q = q_candidate

    return best_q.copy()



# ============================================================
# 13. 사다리꼴 관절 궤적 생성
# 두 관절 자세 사이의 위치·속도·가속도 궤적을 시간별로 생성
# ============================================================
def make_trapezoidal_joint_trajectory(q_start, q_end):
    delta_q = wrap_to_pi(
        q_end - q_start
    )

    T_velocity = (
        np.abs(delta_q)
        / ((1.0 - BETA) * QDOT_MAX)
    )

    T_acceleration = np.sqrt(
        np.abs(delta_q)
        / (
            BETA
            * (1.0 - BETA)
            * QDDOT_MAX
        )
    )

    T_raw = max(
        T_MIN,
        float(np.max(T_velocity)),
        float(np.max(T_acceleration)),
    )

    num_steps = int(
        math.ceil(T_raw / SIM_DT)
    )

    T = num_steps * SIM_DT

    t_acc = BETA * T
    t_decel_start = T - t_acc

    a_u = 1.0 / (
        t_acc * (T - t_acc)
    )

    v_u = a_u * t_acc

    time = (
        np.arange(
            num_steps + 1,
            dtype=np.float64
        )
        * SIM_DT
    )

    N = len(time)

    u = np.zeros(N)
    du = np.zeros(N)
    ddu = np.zeros(N)

    for k, t in enumerate(time):

        if t <= t_acc:
            u[k] = 0.5 * a_u * t**2
            du[k] = a_u * t
            ddu[k] = a_u

        elif t <= t_decel_start:
            tau = t - t_acc

            u_acc_end = (
                0.5
                * a_u
                * t_acc**2
            )

            u[k] = (
                u_acc_end
                + v_u * tau
            )

            du[k] = v_u
            ddu[k] = 0.0

        else:
            remaining = T - t

            u[k] = (
                1.0
                - 0.5
                * a_u
                * remaining**2
            )

            du[k] = (
                a_u
                * remaining
            )

            ddu[k] = -a_u

    u[0] = 0.0
    u[-1] = 1.0

    du[0] = 0.0
    du[-1] = 0.0

    q = (
        q_start[None, :]
        + u[:, None]
        * delta_q[None, :]
    )

    dq = (
        du[:, None]
        * delta_q[None, :]
    )

    ddq = (
        ddu[:, None]
        * delta_q[None, :]
    )

    return time, q, dq, ddq



# ============================================================
# 14. 순기구학 계산
# 관절각과 링크 파라미터로 말단장치의 위치 또는 자세를 계산
# ============================================================
def forward_kinematics(q):
    q1 = q[..., 0]
    q2 = q[..., 1]
    q3 = q[..., 2]

    r = (
        L2 * np.sin(q2)
        + L3 * np.sin(q2 + q3)
    )

    x = r * np.cos(q1)
    y = r * np.sin(q1)

    z = (
        h
        + L2 * np.cos(q2)
        + L3 * np.cos(q2 + q3)
    )

    return np.stack(
        [x, y, z],
        axis=-1
    )



# ============================================================
# 15. 목표 관절각 계산
# 역기구학으로 각 말단장치 목표에 대응하는 관절각을 계산
# ============================================================
Q_P1 = solve_ik(
    P1,
    Q_INITIAL
)

Q_P5 = solve_ik(
    P5,
    Q_P1
)

print("\n========================================")
print("IK RESULTS")
print("========================================")

print(
    "Initial [deg] :",
    np.round(
        np.rad2deg(Q_INITIAL),
        4
    )
)

print(
    "P1      [deg] :",
    np.round(
        np.rad2deg(Q_P1),
        4
    )
)

print(
    "P5      [deg] :",
    np.round(
        np.rad2deg(Q_P5),
        4
    )
)



# ============================================================
# 16. 구간별 궤적 생성
# 초기점과 목표점 사이의 사다리꼴 궤적 구간을 생성
# ============================================================
time_1, q_des_1, dq_des_1, ddq_des_1 = (
    make_trapezoidal_joint_trajectory(
        Q_INITIAL,
        Q_P1
    )
)

T1 = time_1[-1]



time_2_local, q_des_2, dq_des_2, ddq_des_2 = (
    make_trapezoidal_joint_trajectory(
        Q_P1,
        Q_P5
    )
)

time_2 = (
    T1
    + time_2_local
)



time_des = np.concatenate([
    time_1,
    time_2[1:]
])

q_des = np.vstack([
    q_des_1,
    q_des_2[1:, :]
])

dq_des = np.vstack([
    dq_des_1,
    dq_des_2[1:, :]
])

ddq_des = np.vstack([
    ddq_des_1,
    ddq_des_2[1:, :]
])

P1_TIME = T1



num_hold_steps = int(
    round(
        FINAL_HOLD_TIME
        / SIM_DT
    )
)

if num_hold_steps > 0:
    hold_time = (
        time_des[-1]
        + np.arange(
            1,
            num_hold_steps + 1,
            dtype=np.float64
        ) * SIM_DT
    )

    hold_q = np.repeat(
        Q_P5[None, :],
        num_hold_steps,
        axis=0
    )

    hold_dq = np.zeros(
        (num_hold_steps, 3),
        dtype=np.float64
    )

    hold_ddq = np.zeros_like(
        hold_dq
    )

    time_des = np.concatenate([
        time_des,
        hold_time
    ])

    q_des = np.vstack([
        q_des,
        hold_q
    ])

    dq_des = np.vstack([
        dq_des,
        hold_dq
    ])

    ddq_des = np.vstack([
        ddq_des,
        hold_ddq
    ])

# ============================================================
# 17. 전체 궤적 길이 확인
# 연결한 궤적의 샘플 수와 전체 실행 시간을 확정
# ============================================================
NUM_TRAJ_STEPS = len(time_des)


print("\n========================================")
print("TRAJECTORY")
print("========================================")

print(
    f"Initial -> P1 : "
    f"{T1:.3f} s"
)

print(
    f"P1 -> P5      : "
    f"{time_2_local[-1]:.3f} s"
)

print(
    f"Final Hold     : "
    f"{FINAL_HOLD_TIME:.3f} s"
)

print(
    f"Total Time     : "
    f"{time_des[-1]:.3f} s"
)



# ============================================================
# 18. 시뮬레이션 문맥 생성
# 물리 시간 간격, 렌더링 주기, 카메라 시점을 설정
# ============================================================
sim_cfg = sim_utils.SimulationCfg(
    dt=SIM_DT,
    render_interval=1,
    device="cuda:0"
)

sim = sim_utils.SimulationContext(
    sim_cfg
)

sim.set_camera_view(
    eye=(1.6, 1.6, 1.3),
    target=(0.0, 0.0, 0.5)
)



# ============================================================
# 19. 지면 생성
# 로봇 아래에 충돌 가능한 기본 지면을 생성
# ============================================================
ground_cfg = sim_utils.GroundPlaneCfg()

ground_cfg.func(
    "/World/defaultGroundPlane",
    ground_cfg
)



# ============================================================
# 20. 조명 생성
# 시뮬레이션 장면을 확인할 수 있도록 돔 조명을 생성
# ============================================================
light_cfg = sim_utils.DomeLightCfg(
    intensity=3000.0,
    color=(0.75, 0.75, 0.75)
)

light_cfg.func(
    "/World/Light",
    light_cfg
)



# ============================================================
# 21. 로봇과 액추에이터 설정
# USD 로봇의 초기 상태와 관절 구동기 조건을 구성
# ============================================================
robot_cfg = ArticulationCfg(
    prim_path="/World/Robot",

    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,

        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=True,
            enabled_self_collisions=False
        )
    ),

    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),

        joint_pos={
            "joint_0": 0.0,
            "joint_1": 0.0,
            "joint_2": 0.0,
        },

        joint_vel={
            "joint_0": 0.0,
            "joint_1": 0.0,
            "joint_2": 0.0,
        }
    ),

    actuators={
        "arm_pd": ImplicitActuatorCfg(
            joint_names_expr=[
                "joint_0",
                "joint_1",
                "joint_2",
            ],

            stiffness=KP,
            damping=KD,
        )
    }
)

robot = Articulation(
    robot_cfg
)

sim.reset()



# ============================================================
# 22. 제어 관절 검색
# 관절 이름을 내부 인덱스로 변환하고 누락된 관절이 없는지 확인
# ============================================================
joint_ids, found_joint_names = robot.find_joints(
    JOINT_NAMES,
    preserve_order=True
)

print("\n========================================")
print("ROBOT JOINTS")
print("========================================")

print(
    "Joint IDs   :",
    joint_ids
)

print(
    "Joint names :",
    found_joint_names
)

if len(joint_ids) != 3:
    raise RuntimeError(
        "joint_0, joint_1, joint_2 "
        "were not all found."
    )

device = robot.device



# ============================================================
# 23. 초기 관절 상태 적용
# 초기 위치와 속도 목표를 시뮬레이터에 기록
# ============================================================
q0_tensor = torch.tensor(
    Q_INITIAL,
    dtype=torch.float32,
    device=device
).unsqueeze(0)

dq0_tensor = torch.tensor(
    DQ_INITIAL,
    dtype=torch.float32,
    device=device
).unsqueeze(0)

robot.write_joint_state_to_sim(
    q0_tensor,
    dq0_tensor,
    joint_ids=joint_ids
)

robot.set_joint_position_target(
    q0_tensor,
    joint_ids=joint_ids
)

robot.set_joint_velocity_target(
    dq0_tensor,
    joint_ids=joint_ids
)



# ============================================================
# 24. 초기 중력 보상 토크
# 현재 자세의 중력 보상 토크를 계산해 첫 제어 목표로 적용
# ============================================================
gravity_all = (
    robot.root_physx_view
    .get_gravity_compensation_forces()
)

gravity_joint = gravity_all[
    :,
    joint_ids
]

robot.set_joint_effort_target(
    gravity_joint,
    joint_ids=joint_ids
)

robot.write_data_to_sim()
robot.update(SIM_DT)



# ============================================================
# 25. 제어 기록 버퍼
# 시간, 목표, 실제 관절 상태와 토크를 저장할 목록을 준비
# ============================================================
time_log = []

q_des_log = []
dq_des_log = []

q_actual_log = []
dq_actual_log = []

tau_pd_est_log = []
tau_gravity_log = []
tau_total_est_log = []



print("\n========================================")
print("START TRAJECTORY WITH GRAVITY COMPENSATION")
print("========================================")

# ============================================================
# 26. 제어 반복 실행
# 각 물리 단계의 목표·토크·상태를 계산하고 기록
# ============================================================
for k in range(NUM_TRAJ_STEPS):

    if not simulation_app.is_running():
        break


    q_now_tensor = robot.data.joint_pos[
        0,
        joint_ids
    ].clone()

    dq_now_tensor = robot.data.joint_vel[
        0,
        joint_ids
    ].clone()

    q_now = (
        q_now_tensor
        .detach()
        .cpu()
        .numpy()
    )

    dq_now = (
        dq_now_tensor
        .detach()
        .cpu()
        .numpy()
    )


    q_target_np = q_des[k]
    dq_target_np = dq_des[k]

    q_target = torch.tensor(
        q_target_np,
        dtype=torch.float32,
        device=device
    ).unsqueeze(0)

    dq_target = torch.tensor(
        dq_target_np,
        dtype=torch.float32,
        device=device
    ).unsqueeze(0)


    tau_pd_est = (
        KP * (q_target_np - q_now)
        + KD * (dq_target_np - dq_now)
    )


    gravity_all = (
        robot.root_physx_view
        .get_gravity_compensation_forces()
    )

    gravity_joint = gravity_all[
        :,
        joint_ids
    ]

    tau_gravity_np = (
        gravity_joint[0]
        .detach()
        .cpu()
        .numpy()
        .copy()
    )


    tau_total_est = (
        tau_pd_est
        + tau_gravity_np
    )


    robot.set_joint_position_target(
        q_target,
        joint_ids=joint_ids
    )


    robot.set_joint_velocity_target(
        dq_target,
        joint_ids=joint_ids
    )


    robot.set_joint_effort_target(
        gravity_joint,
        joint_ids=joint_ids
    )

    robot.write_data_to_sim()


    time_log.append(
        time_des[k]
    )

    q_des_log.append(
        q_target_np.copy()
    )

    dq_des_log.append(
        dq_target_np.copy()
    )

    q_actual_log.append(
        q_now.copy()
    )

    dq_actual_log.append(
        dq_now.copy()
    )

    tau_pd_est_log.append(
        tau_pd_est.copy()
    )

    tau_gravity_log.append(
        tau_gravity_np.copy()
    )

    tau_total_est_log.append(
        tau_total_est.copy()
    )


    if k % 250 == 0:
        print(
            f"[{time_des[k]:6.3f} s] "
            f"q_des = "
            f"{np.rad2deg(q_target_np).round(2)} deg | "
            f"q = "
            f"{np.rad2deg(q_now).round(2)} deg | "
            f"g = "
            f"{tau_gravity_np.round(2)} Nm"
        )

    if k == NUM_TRAJ_STEPS - 1:
        break

    sim.step()

    robot.update(
        SIM_DT
    )


print("\n========================================")
print("TRAJECTORY FINISHED")
print("========================================")



# ============================================================
# 27. 기록 배열 변환
# 수집한 목록을 오차 계산과 파일 저장에 사용할 NumPy 배열로 변환
# ============================================================
time_log = np.asarray(
    time_log
)

q_des_log = np.asarray(
    q_des_log
)

dq_des_log = np.asarray(
    dq_des_log
)

q_actual_log = np.asarray(
    q_actual_log
)

dq_actual_log = np.asarray(
    dq_actual_log
)

tau_pd_est_log = np.asarray(
    tau_pd_est_log
)

tau_gravity_log = np.asarray(
    tau_gravity_log
)

tau_total_est_log = np.asarray(
    tau_total_est_log
)



# ============================================================
# 28. 관절 추종 오차
# 목표와 실제 관절 위치·속도의 차이와 단위 변환값을 계산
# ============================================================
q_error = (
    q_des_log
    - q_actual_log
)

dq_error = (
    dq_des_log
    - dq_actual_log
)

q_des_deg = np.rad2deg(
    q_des_log
)

q_actual_deg = np.rad2deg(
    q_actual_log
)

dq_des_deg = np.rad2deg(
    dq_des_log
)

dq_actual_deg = np.rad2deg(
    dq_actual_log
)

q_error_deg = np.rad2deg(
    q_error
)

dq_error_deg = np.rad2deg(
    dq_error
)



print("\n========================================")
print("GRAVITY COMPENSATED PD RESULTS")
print("========================================")

for j in range(3):

    print(
        f"\nJoint {j}"
    )

    print(
        "Max position error = "
        f"{np.max(np.abs(q_error_deg[:, j])):.4f} deg"
    )

    print(
        "Max velocity error = "
        f"{np.max(np.abs(dq_error_deg[:, j])):.4f} deg/s"
    )

    print(
        "Final position error = "
        f"{q_error_deg[-1, j]:.6f} deg"
    )

    print(
        "Final gravity torque = "
        f"{tau_gravity_log[-1, j]:.4f} Nm"
    )


print("\nFinal Desired [deg]")
print(
    q_des_deg[-1]
)

print("\nFinal Actual [deg]")
print(
    q_actual_deg[-1]
)

print("\nFinal Error [deg]")
print(
    q_error_deg[-1]
)

print("\nFinal Gravity Compensation [Nm]")
print(
    tau_gravity_log[-1]
)



P_DES_FINAL = forward_kinematics(
    q_des_log[-1:, :]
)[0]

P_ACTUAL_FINAL = forward_kinematics(
    q_actual_log[-1:, :]
)[0]

EE_ERROR = np.linalg.norm(
    P_DES_FINAL
    - P_ACTUAL_FINAL
)

print("\n========================================")
print("END-EFFECTOR FINAL POSITION")
print("========================================")

print(
    "Desired EE :",
    np.round(
        P_DES_FINAL,
        6
    )
)

print(
    "Actual EE  :",
    np.round(
        P_ACTUAL_FINAL,
        6
    )
)

print(
    "EE error   :",
    EE_ERROR,
    "m"
)

print(
    "EE error   :",
    EE_ERROR * 1000.0,
    "mm"
)



# ============================================================
# 29. 결과 그래프 작성
# 계산된 제어 응답과 추종 결과를 그래프로 작성
# ============================================================
fig, axes = plt.subplots(
    3,
    3,
    figsize=(15, 11)
)

for j in range(3):

    axes[j, 0].plot(
        time_log,
        q_des_deg[:, j],
        "--",
        label="Desired"
    )

    axes[j, 0].plot(
        time_log,
        q_actual_deg[:, j],
        "-",
        label="Actual"
    )

    axes[j, 0].axvline(
        P1_TIME,
        linestyle=":"
    )

    axes[j, 0].set_title(
        f"Joint {j} Position"
    )

    axes[j, 0].set_ylabel(
        "deg"
    )

    axes[j, 0].grid(True)
    axes[j, 0].legend()

    axes[j, 1].plot(
        time_log,
        dq_des_deg[:, j],
        "--",
        label="Desired"
    )

    axes[j, 1].plot(
        time_log,
        dq_actual_deg[:, j],
        "-",
        label="Actual"
    )

    axes[j, 1].axvline(
        P1_TIME,
        linestyle=":"
    )

    axes[j, 1].set_title(
        f"Joint {j} Velocity"
    )

    axes[j, 1].set_ylabel(
        "deg/s"
    )

    axes[j, 1].grid(True)
    axes[j, 1].legend()

    axes[j, 2].plot(
        time_log,
        tau_pd_est_log[:, j],
        "--",
        label="PD"
    )

    axes[j, 2].plot(
        time_log,
        tau_gravity_log[:, j],
        ":",
        label="Gravity"
    )

    axes[j, 2].plot(
        time_log,
        tau_total_est_log[:, j],
        "-",
        label="PD + Gravity"
    )

    axes[j, 2].axvline(
        P1_TIME,
        linestyle=":"
    )

    axes[j, 2].set_title(
        f"Joint {j} Torque"
    )

    axes[j, 2].set_ylabel(
        "N·m"
    )

    axes[j, 2].grid(True)
    axes[j, 2].legend()

for ax in axes[-1, :]:
    ax.set_xlabel(
        "Time (s)"
    )

fig.suptitle(
    "Isaac Lab Joint Trajectory Tracking\n"
    f"Kp = {KP:.0f}, Kd = {KD:.0f}"
)

fig.tight_layout()

# ============================================================
# 30. 관절 그래프 저장
# 관절 추종 그래프의 결과 경로를 만들고 이미지로 저장
# ============================================================
TRACKING_PLOT_PATH = os.path.join(
    OUTPUT_DIR,
    "2.11_joint_pd_gravity_tracking.png"
)

fig.savefig(
    TRACKING_PLOT_PATH,
    dpi=150,
    bbox_inches="tight"
)

# ============================================================
# 31. 그래프 메모리 정리
# 저장이 끝난 Matplotlib 그래프 객체를 닫아 메모리를 정리
# ============================================================
plt.close(fig)



# ============================================================
# 32. 말단장치 추종 결과
# 목표 경로와 실제 말단장치 위치 및 추종 오차를 계산
# ============================================================
p_des = forward_kinematics(
    q_des_log
)

p_actual = forward_kinematics(
    q_actual_log
)

# ============================================================
# 33. 결과 그래프 작성
# 계산된 제어 응답과 추종 결과를 그래프로 작성
# ============================================================
fig = plt.figure(
    figsize=(9, 8)
)

ax = fig.add_subplot(
    111,
    projection="3d"
)

ax.plot(
    p_des[:, 0],
    p_des[:, 1],
    p_des[:, 2],
    "--",
    label="Desired"
)

ax.plot(
    p_actual[:, 0],
    p_actual[:, 1],
    p_actual[:, 2],
    "-",
    label="Actual"
)

ax.scatter(
    P1[0],
    P1[1],
    P1[2],
    s=60,
    label="P1"
)

ax.scatter(
    P5[0],
    P5[1],
    P5[2],
    s=60,
    label="P5"
)

ax.set_xlabel(
    "x (m)"
)

ax.set_ylabel(
    "y (m)"
)

ax.set_zlabel(
    "z (m)"
)

ax.set_title(
    "End-Effector Path - Gravity Compensation"
)

ax.legend()

EE_PLOT_PATH = os.path.join(
    OUTPUT_DIR,
    "2.11_ee_path_gravity_compensation.png"
)

fig.savefig(
    EE_PLOT_PATH,
    dpi=150,
    bbox_inches="tight"
)

# ============================================================
# 34. 그래프 메모리 정리
# 저장이 끝난 Matplotlib 그래프 객체를 닫아 메모리를 정리
# ============================================================
plt.close(fig)



# ============================================================
# 35. 수치 로그 저장
# 제어 기록과 오차 데이터를 results 폴더의 파일로 저장
# ============================================================
LOG_PATH = os.path.join(
    OUTPUT_DIR,
    "2.11_gravity_compensation_log.npz"
)

np.savez(
    LOG_PATH,

    time=time_log,

    q_des=q_des_log,
    q_actual=q_actual_log,

    dq_des=dq_des_log,
    dq_actual=dq_actual_log,

    tau_pd=tau_pd_est_log,
    tau_gravity=tau_gravity_log,
    tau_total=tau_total_est_log,

    P1=P1,
    P5=P5,

    Q_P1=Q_P1,
    Q_P5=Q_P5
)



print("\n========================================")
print("SAVED RESULTS")
print("========================================")

print(TRACKING_PLOT_PATH)
print(
    "Exists:",
    os.path.isfile(
        TRACKING_PLOT_PATH
    )
)

print()

print(EE_PLOT_PATH)
print(
    "Exists:",
    os.path.isfile(
        EE_PLOT_PATH
    )
)

print()

print(LOG_PATH)
print(
    "Exists:",
    os.path.isfile(
        LOG_PATH
    )
)



# ============================================================
# 36. 시뮬레이션 종료
# 모든 결과 처리가 끝난 뒤 시뮬레이션 애플리케이션을 종료
# ============================================================
simulation_app.close()
