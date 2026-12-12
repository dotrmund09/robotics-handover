"""관절 계단 입력의 PD 응답과 말단장치 추종 성능을 기록한다."""

# ============================================================
# 1. Isaac Sim 시작
# 다른 Isaac Lab 모듈보다 먼저 시뮬레이션 애플리케이션을 시작
# ============================================================
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import os
import math
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.animation import FuncAnimation, PillowWriter

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms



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
    "model_based_control_2.06_pd_step",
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

FK_BASE_POS_IN_ROOT = (0.0, 0.0, 0.0)
FK_BASE_QUAT_IN_ROOT = (1.0, 0.0, 0.0, 0.0)  # 쿼터니언 순서: w, x, y, z

TARGET_MARKER_RADIUS = 0.012  # 시각화 전용이며 충돌과 질량은 없음

EE_BODY_NAME = None
EE_POINT_IN_BODY = (0.0, 0.0, 0.0)  # 선택한 액터 프레임 기준 말단점이며 질량중심이 아님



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

ENABLE_GRAVITY_COMPENSATION = True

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

SAVE_EE_TIME_PLOTS = False
SAVE_EE_REPLAY = True
EE_REPLAY_FPS = 20
EE_REPLAY_SPEED = 0.5  # 절반 속도로 재생해 정지·이동 시간이 두 배가 처리

ZERO_HOLD_TIME = 0.25
P1_HOLD_TIME = 1.0
P5_HOLD_TIME = 1.0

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

for target_name, q_target_check, p_target_check in (
    ("P1", Q_P1, P1),
    ("P5", Q_P5, P5),
):
    residual = np.linalg.norm(forward_kinematics(q_target_check) - p_target_check)
    print(f"FK(IK({target_name})) residual: {residual * 1000.0:.9f} mm")
    if residual > 1.0e-6:
        raise RuntimeError(f"Analytical FK/IK mismatch for {target_name}.")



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
# 22. 기구학 베이스 좌표
# 로봇 루트와 해석 기구학 기준 사이의 위치·회전 오프셋을 설정
# ============================================================
base_offset_pos = torch.tensor(
    [FK_BASE_POS_IN_ROOT], dtype=torch.float32, device=device
)
base_offset_quat = torch.tensor(
    [FK_BASE_QUAT_IN_ROOT], dtype=torch.float32, device=device
)

# ============================================================
# 23. 기구학 베이스 자세 계산
# 로봇 루트 자세에 기구학 베이스 오프셋을 결합
# ============================================================
def kinematic_base_pose_world():
    return combine_frame_transforms(
        robot.data.root_link_pos_w[0:1],
        robot.data.root_link_quat_w[0:1],
        base_offset_pos,
        base_offset_quat,
    )

# ============================================================
# 24. 베이스 목표의 월드 좌표 변환
# 베이스 기준 목표점들을 시뮬레이션 월드 좌표로 변환
# ============================================================
def base_points_to_world(points_b):
    points_b_tensor = torch.as_tensor(
        points_b, dtype=torch.float32, device=device
    ).reshape(-1, 3)
    base_pos_w, base_quat_w = kinematic_base_pose_world()
    points_w, _ = combine_frame_transforms(
        base_pos_w.expand(points_b_tensor.shape[0], -1),
        base_quat_w.expand(points_b_tensor.shape[0], -1),
        points_b_tensor,
    )
    return points_w

# ============================================================
# 25. 목표점과 시각 마커
# 초기점과 목표점을 계산하고 월드 좌표의 마커로 표시
# ============================================================
P0 = forward_kinematics(Q_INITIAL)
target_positions_b = np.stack([P0, P1, P5])
target_positions_w = base_points_to_world(target_positions_b)

target_marker_cfg = VisualizationMarkersCfg(
    prim_path="/World/Visuals/JointStepTargets",
    markers={
        "P0_blue": sim_utils.SphereCfg(
            radius=TARGET_MARKER_RADIUS,
            rigid_props=None,
            collision_props=None,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.1, 0.35, 1.0)
            ),
        ),
        "P1_orange": sim_utils.SphereCfg(
            radius=TARGET_MARKER_RADIUS,
            rigid_props=None,
            collision_props=None,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.35, 0.05)
            ),
        ),
        "P5_green": sim_utils.SphereCfg(
            radius=TARGET_MARKER_RADIUS,
            rigid_props=None,
            collision_props=None,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.1, 0.85, 0.2)
            ),
        ),
    },
)

target_markers = VisualizationMarkers(target_marker_cfg)
target_markers.visualize(
    translations=target_positions_w,
    marker_indices=[0, 1, 2],
)

print("\nCOORDINATE FRAMES / TARGET MARKERS")
base_pos_w, base_quat_w = kinematic_base_pose_world()
print("FK base position in world [m]:", base_pos_w[0].cpu().numpy())
print("FK base quaternion wxyz:", base_quat_w[0].cpu().numpy())
for name, pos_b, pos_w in zip(
    ["000 (blue)", "P1 (orange)", "P5 (green)"],
    target_positions_b,
    target_positions_w.cpu().numpy(),
):
    print(f"{name}: base={pos_b.round(6)}, world={pos_w.round(6)} m")
print("Rigid body names:", robot.body_names)

# ============================================================
# 26. 말단장치 측정 방식
# PhysX 링크 자세와 측정 관절 기반 순기구학 중 기록 방식을 선택
# ============================================================
ee_body_id = None
if EE_BODY_NAME is not None:
    if EE_BODY_NAME not in robot.body_names:
        raise ValueError(
            f"EE_BODY_NAME={EE_BODY_NAME!r} is not an articulation body. "
            f"Use one of {robot.body_names} and its confirmed tool offset."
        )
    ee_body_id = robot.body_names.index(EE_BODY_NAME)
else:
    print(
        "EE source = FK of measured joints, NOT direct PhysX EE. "
        "Set EE_BODY_NAME and EE_POINT_IN_BODY for a direct EE pose log."
    )

EE_SOURCE = (
    "physx_link_pose_plus_tool_offset"
    if ee_body_id is not None else "analytical_fk_of_measured_joints"
)
EE_SOURCE_LABEL = (
    "PhysX link + tool offset"
    if ee_body_id is not None else "FK of measured joints"
)
ee_offset_tensor = torch.tensor(
    [EE_POINT_IN_BODY], dtype=torch.float32, device=device
)

# ============================================================
# 27. 현재 말단장치 위치 측정
# 동일 시점의 말단장치 기준·월드 위치와 독립 순기구학 값을 반환
# ============================================================
def read_current_ee_position(q_now):
    """동일 시점의 말단장치 기준·월드 위치와 독립 순기구학 값을 반환한다."""
    fk_b = forward_kinematics(q_now).astype(np.float64, copy=True)
    if ee_body_id is None:
        ee_w_tensor = base_points_to_world(fk_b[None, :])
        ee_b = fk_b.copy()
    else:
        ee_w_tensor, _ = combine_frame_transforms(
            robot.data.body_link_pos_w[0:1, ee_body_id],
            robot.data.body_link_quat_w[0:1, ee_body_id],
            ee_offset_tensor,
        )
        base_pos_w, base_quat_w = kinematic_base_pose_world()
        ee_b_tensor, _ = subtract_frame_transforms(
            base_pos_w, base_quat_w, ee_w_tensor
        )
        ee_b = ee_b_tensor[0].detach().cpu().numpy().copy()
    ee_w = ee_w_tensor[0].detach().cpu().numpy().copy()
    return ee_b, ee_w, fk_b

sim.render()



# ============================================================
# 28. 제어 기록 버퍼
# 시간, 목표, 실제 관절 상태와 토크를 저장할 목록을 준비
# ============================================================
time_log = []
ee_position_b_log = []
ee_position_w_log = []
ee_fk_b_log = []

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

physics_dt = float(sim.get_physics_dt())
if not np.isclose(physics_dt, SIM_DT, rtol=1e-5, atol=1e-9):
    raise RuntimeError(f"Physics dt {physics_dt} differs from requested {SIM_DT}.")
physics_time_origin = float(sim.current_time)
print(f"EE logging: every physics step ({physics_dt:g} s); source={EE_SOURCE}")

# ============================================================
# 29. 제어 반복 실행
# 각 물리 단계의 목표·토크·상태를 계산하고 기록
# ============================================================
for k in range(NUM_CONTROL_STEPS):

    if not simulation_app.is_running():
        break

    t_now = float(sim.current_time) - physics_time_origin
    if not np.isclose(t_now, time_des[k], rtol=0.0, atol=1e-5):
        raise RuntimeError(
            f"Physics/log clock mismatch: physics={t_now:.9f}, "
            f"expected={time_des[k]:.9f}. Refusing to plot mis-timed samples."
        )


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

    ee_b_now, ee_w_now, ee_fk_b_now = read_current_ee_position(q_now)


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
        t_now
    )
    ee_position_b_log.append(ee_b_now.copy())
    ee_position_w_log.append(ee_w_now.copy())
    ee_fk_b_log.append(ee_fk_b_now.copy())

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
            f"[{t_now:6.3f} s] "
            f"q_des = "
            f"{np.rad2deg(q_target_np).round(2)} deg | "
            f"q = "
            f"{np.rad2deg(q_now).round(2)} deg | "
            f"tau_ff = "
            f"{tau_gravity_np.round(2)} Nm | "
            f"ee_b = {ee_b_now.round(6)} m"
        )

    if k == NUM_CONTROL_STEPS - 1:
        break

    sim.step(render=False)

    robot.update(
        SIM_DT
    )
    if (k + 1) % RENDER_INTERVAL == 0:
        sim.render()


print("\n========================================")
print("POSITION-STEP TEST FINISHED")
print("========================================")



# ============================================================
# 30. 기록 배열 변환
# 수집한 목록을 오차 계산과 파일 저장에 사용할 NumPy 배열로 변환
# ============================================================
time_log = np.asarray(
    time_log
)
ee_position_b_log = np.asarray(ee_position_b_log, dtype=np.float64)
ee_position_w_log = np.asarray(ee_position_w_log, dtype=np.float64)
ee_fk_b_log = np.asarray(ee_fk_b_log, dtype=np.float64)
if len(time_log) < 2:
    simulation_app.close()
    raise RuntimeError("Need at least two logged EE samples to plot a path.")
if not np.all(np.diff(time_log) > 0):
    raise RuntimeError("EE log timestamps are not strictly increasing.")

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
# 31. 관절 추종 오차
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
# 32. 말단장치 추종 결과
# 목표 경로와 실제 말단장치 위치 및 추종 오차를 계산
# ============================================================
p_des = forward_kinematics(
    q_des_log
)

p_actual = ee_position_b_log.copy()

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
    f"EE from {EE_SOURCE_LABEL} (base frame):",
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

ee_sim_final_w = np.full(3, np.nan)
fk_sim_residual_m = np.nan
if ee_body_id is not None:
    ee_offset = torch.tensor(
        [EE_POINT_IN_BODY], dtype=torch.float32, device=device
    )
    ee_sim_w, _ = combine_frame_transforms(
        robot.data.body_link_pos_w[0:1, ee_body_id],
        robot.data.body_link_quat_w[0:1, ee_body_id],
        ee_offset,
    )
    ee_fk_w = base_points_to_world(ee_fk_b_log[-1:])
    ee_sim_final_w = ee_sim_w[0].detach().cpu().numpy()
    fk_sim_residual_m = torch.linalg.vector_norm(ee_sim_w - ee_fk_w).item()
    print("\nINDEPENDENT EE FRAME CHECK (final pose)")
    print("EE from PhysX actor + tool offset [world m]:", ee_sim_final_w)
    print("EE from FK(actual q) [world m]:", ee_fk_w[0].cpu().numpy())
    print(f"FK-vs-PhysX difference: {fk_sim_residual_m * 1000.0:.6f} mm")
    print("Check several poses as well; one final pose is not a full validation.")



# ============================================================
# 33. 결과 그래프 작성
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
# 34. 관절 그래프 저장
# 관절 추종 그래프의 결과 경로를 만들고 이미지로 저장
# ============================================================
TRACKING_PLOT_PATH = os.path.join(
    OUTPUT_DIR,
    f"2.06_joint_step_tracking_{GAIN_TAG}_{COMPENSATION_TAG}.png"
)

fig.savefig(
    TRACKING_PLOT_PATH,
    dpi=150,
    bbox_inches="tight"
)

# ============================================================
# 35. 그래프 메모리 정리
# 저장이 끝난 Matplotlib 그래프 객체를 닫아 메모리를 정리
# ============================================================
plt.close(fig)



# ============================================================
# 36. 말단장치 3차원 경로 저장
# 정지 구간을 포함한 전체 기록 시간을 무지개색 경로로 표시
# ============================================================
def save_ee_3d_time_path(t, actual, targets, step_times, path, experiment_title,
                        source_label="FK of measured joints", replay_path=None,
                        replay_fps=20, replay_speed=0.5):
    """정지 구간을 포함한 전체 기록 시간을 무지개색 경로로 표시한다.

    모든 표본을 보간이나 평활화 없이 사용하며, 정지하거나 되짚는 구간에는
    인위적인 변위를 추가하지 않는다.
    """
    t = np.asarray(t, dtype=float)
    actual = np.asarray(actual, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if (t.ndim != 1 or t.size < 2 or actual.shape != (t.size, 3)
            or targets.shape != (3, 3)):
        raise ValueError("Expected t[N], actual[N,3], targets[3,3], N >= 2.")
    if (not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0)
            or not np.all(np.isfinite(actual))
            or not np.all(np.isfinite(targets))):
        raise ValueError("EE coordinates must be finite and times increasing.")
    if t[0] < 0 or t[-1] <= 0:
        raise ValueError("Expected nonnegative simulation time with a positive end.")
    if replay_path is not None and (replay_fps <= 0 or replay_speed <= 0):
        raise ValueError("Replay FPS and speed must be positive.")

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "full_time_rainbow",
        ["#e53935", "#fb8c00", "#fdd835", "#43a047",
         "#1e88e5", "#3949ab", "#8e24aa"], N=1024,
    )
    norm = matplotlib.colors.Normalize(vmin=0.0, vmax=t[-1])
    segments = np.stack((actual[:-1], actual[1:]), axis=1)
    segment_times = 0.5 * (t[:-1] + t[1:])
    trajectory = Line3DCollection(segments, cmap=cmap, norm=norm,
                                  linewidths=2.4, zorder=2)
    trajectory.set_array(segment_times)
    ax.add_collection3d(trajectory)
    sample_dots = ax.scatter(actual[:, 0], actual[:, 1], actual[:, 2], c=t,
                            cmap=cmap, norm=norm, s=3, linewidths=0,
                            depthshade=False, zorder=2.1)

    bounds = np.vstack((actual, targets))
    ax.auto_scale_xyz(bounds[:, 0], bounds[:, 1], bounds[:, 2])
    for point, name, color in zip(targets, ("000", "P1", "P5"),
                                  ("tab:blue", "tab:orange", "tab:green")):
        ax.scatter(*point, s=65, marker="o", color=color,
                   depthshade=False, label=name, zorder=4)
    final_dot = ax.scatter(*actual[-1], color="black", s=75, marker="x",
                           linewidths=1.8, depthshade=False,
                           label="Final logged EE", zorder=4)

    ax.set_xlabel("Base x (m)")
    ax.set_ylabel("Base y (m)")
    ax.set_zlabel("Base z (m)")
    ax.view_init(elev=30, azim=-60)
    ax.legend(loc="upper left", fontsize=8)
    colorbar = fig.colorbar(trajectory, ax=ax, shrink=0.65, pad=0.10,
                            fraction=0.045)
    colorbar.set_label("Time progression (including holds)")
    colorbar.set_ticks([0.0, t[-1]])
    colorbar.set_ticklabels(["Start", "End"])
    fig.suptitle("Logged EE 3D Path — Consecutive Samples\n" + experiment_title,
                 fontsize=12, y=0.97)
    fig.text(0.5, 0.035,
             f"EE source: {source_label} (base frame) | Circles: targets only\n"
             "Full elapsed time includes holds; stationary samples overlap",
             ha="center", fontsize=8)
    fig.subplots_adjust(left=0.02, right=0.90, bottom=0.11, top=0.88)
    fig.savefig(path, dpi=160)

    if replay_path is not None:
        frame_count = max(2, int(np.ceil((t[-1] - t[0]) * replay_fps
                                          / replay_speed)) + 1)
        frame_times = np.linspace(t[0], t[-1], frame_count)
        frame_indices = np.clip(np.searchsorted(t, frame_times, side="right") - 1,
                                0, len(t) - 1)
        sample_dots.set_visible(False)
        final_dot.set_visible(False)
        current_dot, = ax.plot([], [], [], marker="o", linestyle="None",
                               markersize=6, markeredgecolor="black", zorder=6,
                               label="Current logged EE")
        ax.legend(loc="upper left", fontsize=8)
        fig.suptitle(f"Logged EE 3D Replay ({replay_speed:g}x speed)\n"
                     + experiment_title, fontsize=12, y=0.97)

        def update_replay(frame):
            index = int(frame_indices[frame])
            trajectory.set_segments(segments[:index])
            trajectory.set_array(segment_times[:index])
            current_dot.set_data_3d([actual[index, 0]], [actual[index, 1]],
                                     [actual[index, 2]])
            current_dot.set_color(cmap(norm(t[index])))
            final_dot.set_visible(frame == frame_count - 1)
            return trajectory, current_dot, final_dot

        animation = FuncAnimation(fig, update_replay, frames=frame_count,
                                  interval=1000.0 / replay_fps, blit=False,
                                  repeat=False, cache_frame_data=False)
        animation.save(replay_path, writer=PillowWriter(fps=replay_fps), dpi=80)
    plt.close(fig)
    return path


# ============================================================
# 37. 말단장치 경로 목표점
# 초기점과 목표점을 묶어 3차원 경로 그래프의 기준점으로 사용
# ============================================================
P0 = forward_kinematics(Q_INITIAL)

EE_PLOT_PATH = os.path.join(
    OUTPUT_DIR,
    f"2.06_ee_3d_actual_step_response_{GAIN_TAG}_{COMPENSATION_TAG}.png"
)
EE_REPLAY_PATH = (
    os.path.join(OUTPUT_DIR, f"2.06_ee_3d_logged_replay_{GAIN_TAG}_{COMPENSATION_TAG}.gif")
    if SAVE_EE_REPLAY else None
)

save_ee_3d_time_path(
    time_log, p_actual, np.vstack((P0, P1, P5)),
    (STEP_TO_P1_TIME, STEP_TO_P5_TIME), EE_PLOT_PATH,
    f"Kp = {KP:g}, Kd = {KD:g}, {COMPENSATION_TITLE}",
    source_label=EE_SOURCE_LABEL, replay_path=EE_REPLAY_PATH,
    replay_fps=EE_REPLAY_FPS, replay_speed=EE_REPLAY_SPEED,
)



# ============================================================
# 38. 말단장치 시간 응답 저장
# 기록된 모든 순기구학 표본과 계단 목표를 시간축에 표시
# ============================================================
def save_ee_time_plots(t, actual, target, step_times, output_dir, tag,
                       experiment_title, zoom_seconds=0.6):
    """기록된 모든 순기구학 표본과 계단 목표를 시간축에 표시한다."""
    t = np.asarray(t, dtype=float)
    actual = np.asarray(actual, dtype=float)
    target = np.asarray(target, dtype=float)
    if (t.ndim != 1 or t.size < 2 or actual.shape != (t.size, 3)
            or target.shape != actual.shape):
        raise ValueError("Expected time[N] and actual/target[N, 3], N >= 2.")
    if (not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0)
            or not np.all(np.isfinite(actual))
            or not np.all(np.isfinite(target))):
        raise ValueError("EE logs must be finite and timestamps increasing.")
    if zoom_seconds <= 0:
        raise ValueError("zoom_seconds must be positive.")

    error_mm = 1000.0 * (target - actual)
    step_names = ("P1", "P5")
    step_colors = ("tab:purple", "tab:green")
    coordinates = ("x", "y", "z")

    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True)
    fig.suptitle("End-Effector Position and Error vs Time\n" + experiment_title,
                 fontsize=13, y=0.98)
    for j, coordinate in enumerate(coordinates):
        pos_ax, err_ax = axes[j]
        pos_ax.step(t, target[:, j], where="post", color="tab:blue",
                    linestyle="--", linewidth=1.5, label="Target point (step)")
        pos_ax.plot(t, actual[:, j], color="tab:orange", linewidth=1.5,
                    label=f"Logged EE ({EE_SOURCE_LABEL})")
        pos_ax.set_ylabel(f"Base {coordinate} (m)")
        err_ax.plot(t, error_mm[:, j], color="tab:red", linewidth=1.3)
        err_ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        err_ax.set_ylabel(f"e_{coordinate} = target - actual (mm)")
        err_ax.text(0.97, 0.93, f"Final: {error_mm[-1, j]:+.2f} mm",
                    transform=err_ax.transAxes, ha="right", va="top",
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        for ax in (pos_ax, err_ax):
            for step_time, name, color in zip(step_times, step_names, step_colors):
                if t[0] <= step_time <= t[-1]:
                    ax.axvline(step_time, color=color, linestyle=":", linewidth=1)
                    if j == 0:
                        ax.text(step_time, 0.98, f" {name}", color=color,
                                transform=ax.get_xaxis_transform(), va="top")
            ax.grid(True, alpha=0.3)
            ax.set_xlim(t[0], t[-1])
    axes[0, 0].legend(loc="best", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    overview_path = os.path.join(output_dir, f"ee_position_time_{tag}.png")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(overview_path, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex="col")
    fig.suptitle("End-Effector Step Transients (all samples, no smoothing)\n"
                 + experiment_title, fontsize=13, y=0.98)
    for col, (step_time, name) in enumerate(zip(step_times, step_names)):
        window_end = min(t[-1], step_time + zoom_seconds)
        if col + 1 < len(step_times):
            window_end = min(window_end, step_times[col + 1])
        mask = ((t >= max(t[0], step_time - 0.025)) & (t <= window_end))
        if step_time > t[-1] or not np.any(mask):
            for ax in axes[:, col]:
                ax.text(0.5, 0.5, f"{name}: not reached in log",
                        transform=ax.transAxes, ha="center")
            continue
        relative_time = t[mask] - step_time
        for j, coordinate in enumerate(coordinates):
            ax = axes[j, col]
            ax.step(relative_time, target[mask, j], where="post",
                    color="tab:blue", linestyle="--", linewidth=1.5,
                    label="Target point (step)")
            ax.plot(relative_time, actual[mask, j], color="tab:orange",
                    linewidth=1.5, label=f"Logged EE ({EE_SOURCE_LABEL})")
            ax.axvline(0.0, color="gray", linestyle=":", linewidth=1)
            ax.set_ylabel(f"Base {coordinate} (m)")
            ax.grid(True, alpha=0.3)
            ax.set_xlim(relative_time[0], relative_time[-1]
                        if relative_time[-1] > relative_time[0]
                        else relative_time[0] + 0.001)
        axes[0, col].set_title(f"Step to {name} at t = {step_time:g} s")
        axes[0, col].legend(loc="best", fontsize=8)
        axes[-1, col].set_xlabel(f"Time since {name} step (s)")
    zoom_path = os.path.join(output_dir, f"ee_position_step_zoom_{tag}.png")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(zoom_path, dpi=160)
    plt.close(fig)
    return overview_path, zoom_path


EE_TIME_PLOT_PATH = EE_ZOOM_PLOT_PATH = None
if SAVE_EE_TIME_PLOTS:
    EE_TIME_PLOT_PATH, EE_ZOOM_PLOT_PATH = save_ee_time_plots(
        time_log, p_actual, p_des,
        (STEP_TO_P1_TIME, STEP_TO_P5_TIME), OUTPUT_DIR,
        f"{GAIN_TAG}_{COMPENSATION_TAG}",
        f"Kp = {KP:g}, Kd = {KD:g}, {COMPENSATION_TITLE} | EE: {EE_SOURCE_LABEL}, base frame",
    )



# ============================================================
# 39. 수치 로그 저장
# 제어 기록과 오차 데이터를 results 폴더의 파일로 저장
# ============================================================
LOG_PATH = os.path.join(
    OUTPUT_DIR,
    f"2.06_joint_step_ee3d_log_{GAIN_TAG}_{COMPENSATION_TAG}.npz"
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

    ee_actual_source=EE_SOURCE,
    ee_world=ee_position_w_log,
    ee_fk_base=ee_fk_b_log,
    ee_fk_residual_m=np.linalg.norm(ee_position_b_log - ee_fk_b_log, axis=1),
    time_source="sim.current_time - physics_time_origin",
    physics_time_origin=physics_time_origin,
    physics_dt=physics_dt,
    kp=KP,
    kd=KD,
    ee_coordinate_frame="kinematic_base",
    target_positions_b=target_positions_b,
    target_positions_w=target_positions_w.cpu().numpy(),
    fk_base_pos_in_root=np.asarray(FK_BASE_POS_IN_ROOT),
    fk_base_quat_in_root=np.asarray(FK_BASE_QUAT_IN_ROOT),
    ee_sim_final_w=ee_sim_final_w,
    fk_sim_final_residual_m=fk_sim_residual_m,

    P0=P0,
    P1=P1,
    P5=P5,

    Q_P1=Q_P1,
    Q_P5=Q_P5
)

EE_CSV_PATH = os.path.join(
    OUTPUT_DIR,
    f"2.06_ee_3d_step_tracking_{GAIN_TAG}_{COMPENSATION_TAG}.csv"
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

EE_SAMPLES_CSV_PATH = os.path.join(
    OUTPUT_DIR, f"2.06_ee_logged_samples_{GAIN_TAG}_{COMPENSATION_TAG}.csv"
)
np.savetxt(
    EE_SAMPLES_CSV_PATH,
    np.column_stack((time_log, ee_position_b_log, ee_position_w_log)),
    delimiter=",",
    header="time_s,ee_base_x_m,ee_base_y_m,ee_base_z_m,ee_world_x_m,ee_world_y_m,ee_world_z_m",
    comments="", fmt="%.10f",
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

for ee_time_plot_path in (EE_TIME_PLOT_PATH, EE_ZOOM_PLOT_PATH,
                          EE_SAMPLES_CSV_PATH, EE_REPLAY_PATH):
    if ee_time_plot_path is not None:
        print(ee_time_plot_path)
        print("Exists:", os.path.isfile(ee_time_plot_path))
        print()

print(LOG_PATH)
print(
    "Exists:",
    os.path.isfile(
        LOG_PATH
    )
)



# ============================================================
# 40. 시뮬레이션 종료
# 모든 결과 처리가 끝난 뒤 시뮬레이션 애플리케이션을 종료
# ============================================================
simulation_app.close()
