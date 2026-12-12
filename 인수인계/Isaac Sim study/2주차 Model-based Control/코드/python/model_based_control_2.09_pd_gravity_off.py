"""중력 보상 없이 관절 계단 입력과 말단장치 3차원 응답을 기록한다."""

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
    "model_based_control_2.09_pd_gravity_off",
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
KP = 100.0
KD = 5.0

ENABLE_GRAVITY_COMPENSATION = False

GAIN_TAG = f"Kp{KP:g}_Kd{KD:g}".replace(".", "p")

COMPENSATION_TAG = (
    "GravityCompOn"
    if ENABLE_GRAVITY_COMPENSATION
    else "GravityCompOff"
)

COMPENSATION_TITLE = (
    "Gravity Compensation ON"
    if ENABLE_GRAVITY_COMPENSATION
    else "Gravity Compensation OFF"
)



# ============================================================
# 7. 시간과 단계 입력 설정
# 물리 시간 간격과 목표 유지 시간 또는 궤적 시간을 설정
# ============================================================
SIM_DT = 0.0005
RENDER_INTERVAL = 4

ZERO_HOLD_TIME = 0.5
P1_HOLD_TIME = 2.0
P5_HOLD_TIME = 2.0

STEP_TO_P1_TIME = ZERO_HOLD_TIME
STEP_TO_P5_TIME = (
    ZERO_HOLD_TIME
    + P1_HOLD_TIME
)
TOTAL_TIME = (
    ZERO_HOLD_TIME
    + P1_HOLD_TIME
    + P5_HOLD_TIME
)

# ============================================================
# 8. 시뮬레이션 관절 제한
# 실험 중 적용할 관절 속도와 구동 토크 상한을 지정
# ============================================================
SIM_VELOCITY_LIMITS = np.array([
    500.0,
    60.0,
    80.0,
], dtype=np.float64)

SIM_EFFORT_LIMITS = np.array([
    15000.0,
    5000.0,
    5000.0,
], dtype=np.float64)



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
# 13. 순기구학 계산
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
# 14. 목표 관절각 계산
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
# 15. 관절 단계 명령 생성
# 시간 구간별 관절 위치·속도 목표 배열을 생성
# ============================================================
NUM_CONTROL_STEPS = (
    int(round(TOTAL_TIME / SIM_DT))
    + 1
)

time_des = (
    np.arange(
        NUM_CONTROL_STEPS,
        dtype=np.float64
    )
    * SIM_DT
)

time_des[-1] = TOTAL_TIME

q_des = np.repeat(
    Q_INITIAL[None, :],
    NUM_CONTROL_STEPS,
    axis=0
)

q_des[
    time_des >= STEP_TO_P1_TIME,
    :
] = Q_P1

q_des[
    time_des >= STEP_TO_P5_TIME,
    :
] = Q_P5

dq_des = np.zeros_like(
    q_des
)

print("\n========================================")
print("POSITION-STEP SCHEDULE")
print("========================================")

print(
    f"000 hold : 0.000 to "
    f"{STEP_TO_P1_TIME:.3f} s"
)

print(
    f"P1 hold  : {STEP_TO_P1_TIME:.3f} to "
    f"{STEP_TO_P5_TIME:.3f} s"
)

print(
    f"P5 hold  : {STEP_TO_P5_TIME:.3f} to "
    f"{TOTAL_TIME:.3f} s"
)

print(
    "Desired joint velocity: 0 rad/s "
    "(no trapezoidal profile)"
)



# ============================================================
# 16. 시뮬레이션 문맥 생성
# 물리 시간 간격, 렌더링 주기, 카메라 시점을 설정
# ============================================================
sim_cfg = sim_utils.SimulationCfg(
    dt=SIM_DT,
    render_interval=RENDER_INTERVAL,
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
# 17. 지면 생성
# 로봇 아래에 충돌 가능한 기본 지면을 생성
# ============================================================
ground_cfg = sim_utils.GroundPlaneCfg()

ground_cfg.func(
    "/World/defaultGroundPlane",
    ground_cfg
)



# ============================================================
# 18. 조명 생성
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
# 19. 로봇과 액추에이터 설정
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

            velocity_limit_sim={
                "joint_0": float(SIM_VELOCITY_LIMITS[0]),
                "joint_1": float(SIM_VELOCITY_LIMITS[1]),
                "joint_2": float(SIM_VELOCITY_LIMITS[2]),
            },

            effort_limit_sim={
                "joint_0": float(SIM_EFFORT_LIMITS[0]),
                "joint_1": float(SIM_EFFORT_LIMITS[1]),
                "joint_2": float(SIM_EFFORT_LIMITS[2]),
            },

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
# 20. 제어 관절 검색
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
# 21. 초기 관절 상태 적용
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



if ENABLE_GRAVITY_COMPENSATION:

    gravity_all = (
        robot.root_physx_view
        .get_gravity_compensation_forces()
    )

    gravity_joint = gravity_all[
        :,
        joint_ids
    ]

else:

    gravity_joint = torch.zeros_like(
        q0_tensor
    )

robot.set_joint_effort_target(
    gravity_joint,
    joint_ids=joint_ids
)

robot.write_data_to_sim()
robot.update(SIM_DT)



# ============================================================
# 22. 제어 기록 버퍼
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
print(f"START POSITION-STEP TEST: {COMPENSATION_TITLE}")
print("========================================")

# ============================================================
# 23. 제어 반복 실행
# 각 물리 단계의 목표·토크·상태를 계산하고 기록
# ============================================================
for k in range(NUM_CONTROL_STEPS):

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


    if ENABLE_GRAVITY_COMPENSATION:

        gravity_all = (
            robot.root_physx_view
            .get_gravity_compensation_forces()
        )

        gravity_joint = gravity_all[
            :,
            joint_ids
        ]

    else:

        gravity_joint = torch.zeros_like(
            q_target
        )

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
            f"tau_ff = "
            f"{tau_gravity_np.round(2)} Nm"
        )

    if k == NUM_CONTROL_STEPS - 1:
        break

    sim.step()

    robot.update(
        SIM_DT
    )


print("\n========================================")
print("POSITION-STEP TEST FINISHED")
print("========================================")



# ============================================================
# 24. 기록 배열 변환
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
# 25. 관절 추종 오차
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
print(f"PD RESULTS: {COMPENSATION_TITLE}")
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
        "Final gravity feed-forward torque = "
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

print("\nFinal Gravity Feed-forward Torque [Nm]")
print(
    tau_gravity_log[-1]
)



# ============================================================
# 26. 말단장치 추종 결과
# 목표 경로와 실제 말단장치 위치 및 추종 오차를 계산
# ============================================================
p_des = forward_kinematics(
    q_des_log
)

p_actual = forward_kinematics(
    q_actual_log
)

p_error = (
    p_des
    - p_actual
)

ee_error_norm = np.linalg.norm(
    p_error,
    axis=1
)

P_DES_FINAL = p_des[-1]
P_ACTUAL_FINAL = p_actual[-1]

EE_ERROR = ee_error_norm[-1]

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

print(
    "Max EE error:",
    np.max(ee_error_norm) * 1000.0,
    "mm"
)

print(
    "RMS EE error:",
    np.sqrt(np.mean(ee_error_norm ** 2)) * 1000.0,
    "mm"
)



# ============================================================
# 27. 결과 그래프 작성
# 계산된 제어 응답과 추종 결과를 그래프로 작성
# ============================================================
fig, axes = plt.subplots(
    3,
    1,
    figsize=(11, 10),
    sharex=True
)

for j in range(3):

    axes[j].plot(
        time_log,
        q_des_deg[:, j],
        "--",
        linewidth=2.0,
        label="Desired step"
    )

    axes[j].plot(
        time_log,
        q_actual_deg[:, j],
        "-",
        linewidth=1.5,
        label="Current"
    )

    axes[j].axvline(
        STEP_TO_P1_TIME,
        linestyle=":",
        color="tab:purple",
        label="Step to P1" if j == 0 else None
    )

    axes[j].axvline(
        STEP_TO_P5_TIME,
        linestyle=":",
        color="tab:orange",
        label="Step to P5" if j == 0 else None
    )

    axes[j].set_title(
        f"Joint {j} Desired vs Current Position"
    )

    axes[j].set_ylabel(
        "Position (deg)"
    )

    axes[j].grid(True)
    axes[j].legend()

axes[-1].set_xlabel(
    "Time (s)"
)

fig.suptitle(
    "Isaac Lab Joint Position-Step Response: 000 -> P1 -> P5\n"
    f"Kp = {KP:.0f}, Kd = {KD:.0f}, {COMPENSATION_TITLE}"
)

fig.tight_layout()

# ============================================================
# 28. 관절 그래프 저장
# 관절 추종 그래프의 결과 경로를 만들고 이미지로 저장
# ============================================================
TRACKING_PLOT_PATH = os.path.join(
    OUTPUT_DIR,
    f"2.09_joint_step_tracking_{GAIN_TAG}_{COMPENSATION_TAG}.png"
)

fig.savefig(
    TRACKING_PLOT_PATH,
    dpi=150,
    bbox_inches="tight"
)

# ============================================================
# 29. 그래프 메모리 정리
# 저장이 끝난 Matplotlib 그래프 객체를 닫아 메모리를 정리
# ============================================================
plt.close(fig)


# ============================================================
# 30. 말단장치 경로 목표점
# 초기점과 목표점을 묶어 3차원 경로 그래프의 기준점으로 사용
# ============================================================
P0 = forward_kinematics(
    Q_INITIAL
)


mask_p1 = (
    (time_log >= STEP_TO_P1_TIME)
    & (time_log < STEP_TO_P5_TIME)
)

mask_p5 = (
    time_log >= STEP_TO_P5_TIME
)



# ============================================================
# 31. 결과 그래프 작성
# 계산된 제어 응답과 추종 결과를 그래프로 작성
# ============================================================
fig = plt.figure(
    figsize=(10, 9)
)

ax = fig.add_subplot(
    111,
    projection="3d"
)



ax.plot(
    p_actual[mask_p1, 0],
    p_actual[mask_p1, 1],
    p_actual[mask_p1, 2],
    color="tab:orange",
    linewidth=2.0,
    label="Actual EE: 000 -> P1"
)



ax.plot(
    p_actual[mask_p5, 0],
    p_actual[mask_p5, 1],
    p_actual[mask_p5, 2],
    color="tab:green",
    linewidth=2.0,
    label="Actual EE: P1 -> P5"
)



ax.scatter(
    P0[0],
    P0[1],
    P0[2],
    color="tab:blue",
    marker="o",
    s=100,
    label="000 target",
    zorder=5
)

ax.scatter(
    P1[0],
    P1[1],
    P1[2],
    color="tab:orange",
    marker="o",
    s=100,
    label="P1 target",
    zorder=5
)

ax.scatter(
    P5[0],
    P5[1],
    P5[2],
    color="tab:green",
    marker="o",
    s=100,
    label="P5 target",
    zorder=5
)



ax.scatter(
    p_actual[-1, 0],
    p_actual[-1, 1],
    p_actual[-1, 2],
    color="tab:red",
    marker="x",
    s=120,
    linewidth=3.0,
    label="Final actual EE",
    zorder=6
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
    "End-Effector Actual Path under Joint Position-Step Inputs\n"
    f"Kp = {KP:.0f}, Kd = {KD:.0f}, "
    f"{COMPENSATION_TITLE}"
)

ax.grid(True)

ax.legend(
    loc="best"
)



plot_points = np.vstack([
    p_actual,
    P0[None, :],
    P1[None, :],
    P5[None, :]
])

plot_min = np.min(
    plot_points,
    axis=0
)

plot_max = np.max(
    plot_points,
    axis=0
)

plot_center = (
    plot_min
    + plot_max
) / 2.0

plot_radius = (
    np.max(
        plot_max
        - plot_min
    )
    / 2.0
)

plot_radius = max(
    plot_radius,
    0.05
)

ax.set_xlim(
    plot_center[0] - plot_radius,
    plot_center[0] + plot_radius
)

ax.set_ylim(
    plot_center[1] - plot_radius,
    plot_center[1] + plot_radius
)

ax.set_zlim(
    plot_center[2] - plot_radius,
    plot_center[2] + plot_radius
)

ax.set_box_aspect(
    (1.0, 1.0, 1.0)
)

ax.view_init(
    elev=25,
    azim=-60
)



EE_PLOT_PATH = os.path.join(
    OUTPUT_DIR,
    f"2.09_ee_3d_actual_step_response_"
    f"{GAIN_TAG}_{COMPENSATION_TAG}.png"
)

fig.tight_layout()

fig.savefig(
    EE_PLOT_PATH,
    dpi=150,
    bbox_inches="tight"
)

# ============================================================
# 32. 그래프 메모리 정리
# 저장이 끝난 Matplotlib 그래프 객체를 닫아 메모리를 정리
# ============================================================
plt.close(fig)


# ============================================================
# 33. 수치 로그 저장
# 제어 기록과 오차 데이터를 results 폴더의 파일로 저장
# ============================================================
LOG_PATH = os.path.join(
    OUTPUT_DIR,
    f"2.09_joint_step_ee3d_log_{GAIN_TAG}_{COMPENSATION_TAG}.npz"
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

    gravity_compensation_enabled=(
        ENABLE_GRAVITY_COMPENSATION
    ),

    step_to_p1_time=STEP_TO_P1_TIME,
    step_to_p5_time=STEP_TO_P5_TIME,

    ee_des=p_des,
    ee_actual=p_actual,
    ee_error=p_error,
    ee_error_norm=ee_error_norm,

    P0=P0,
    P1=P1,
    P5=P5,

    Q_P1=Q_P1,
    Q_P5=Q_P5
)

EE_CSV_PATH = os.path.join(
    OUTPUT_DIR,
    f"2.09_ee_3d_step_tracking_{GAIN_TAG}_{COMPENSATION_TAG}.csv"
)

ee_csv_data = np.column_stack([
    time_log,
    p_des,
    p_actual,
    p_error,
    ee_error_norm
])

np.savetxt(
    EE_CSV_PATH,
    ee_csv_data,
    delimiter=",",
    header=(
        "time_s,"
        "ee_des_x_m,ee_des_y_m,ee_des_z_m,"
        "ee_actual_x_m,ee_actual_y_m,ee_actual_z_m,"
        "ee_error_x_m,ee_error_y_m,ee_error_z_m,"
        "ee_error_norm_m"
    ),
    comments=""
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

print(EE_CSV_PATH)
print(
    "Exists:",
    os.path.isfile(
        EE_CSV_PATH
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
# 34. 시뮬레이션 종료
# 모든 결과 처리가 끝난 뒤 시뮬레이션 애플리케이션을 종료
# ============================================================
simulation_app.close()
