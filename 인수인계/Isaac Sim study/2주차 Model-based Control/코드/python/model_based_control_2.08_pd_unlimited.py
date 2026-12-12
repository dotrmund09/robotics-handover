"""완화된 구동 제한에서 관절 계단 입력 PD 응답을 측정한다."""

# ============================================================
# 1. Isaac Sim 시작
# 다른 Isaac Lab 모듈보다 먼저 시뮬레이션 애플리케이션을 시작
# ============================================================
from isaaclab.app import AppLauncher


app_launcher = AppLauncher(headless=False)
simulation_app = app_launcher.app


import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg



# ============================================================
# 2. 프로젝트 경로
# 모델·설정·결과 파일의 기준이 되는 프로젝트 루트를 지정
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
USD_PATH = str(
    PROJECT_ROOT / "model/3dof_custom_manipulator/custom_3dof_manipulator.usd"
)

OUTPUT_DIRECTORY = PROJECT_ROOT / "결과" / "model_based_control_2.08_pd_unlimited"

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
# 4. 제어기 설정
# PD 이득과 중력 보상 여부 등 제어 조건을 지정
# ============================================================
KP = 400.0
KD = 20.0

# ============================================================
# 5. 시간과 단계 입력 설정
# 물리 시간 간격과 목표 유지 시간 또는 궤적 시간을 설정
# ============================================================
SIM_DT = 0.0005
RENDER_INTERVAL = 4  # 0.002초마다 렌더링
ZERO_HOLD_TIME = 0.5
P1_HOLD_TIME = 1.0
P5_HOLD_TIME = 1.0

STEP_TO_P1_TIME = ZERO_HOLD_TIME
STEP_TO_P5_TIME = ZERO_HOLD_TIME + P1_HOLD_TIME
TOTAL_TIME = ZERO_HOLD_TIME + P1_HOLD_TIME + P5_HOLD_TIME

# ============================================================
# 6. 원본과 실험용 관절 제한
# USD 원본 한계와 완화된 실험용 속도·토크 한계를 구분
# ============================================================
ORIGINAL_USD_VELOCITY_LIMITS = np.array(
    [2.0, 2.0, 2.5],
    dtype=np.float64,
)  # 단위: rad/s
ORIGINAL_USD_EFFORT_LIMITS = np.array(
    [150.0, 120.0, 80.0],
    dtype=np.float64,
)  # N*m

# ============================================================
# 7. 시뮬레이션 관절 제한
# 실험 중 적용할 관절 속도와 구동 토크 상한을 지정
# ============================================================
SIM_VELOCITY_LIMITS = np.array(
    [500.0, 60.0, 80.0],
    dtype=np.float64,
)  # 단위: rad/s
SIM_EFFORT_LIMITS = np.array(
    [15000.0, 5000.0, 5000.0],
    dtype=np.float64,
)  # N*m

SHOW_PLOT = False



# ============================================================
# 8. 로봇 기구학 파라미터
# 기준 높이와 링크 길이 등 해석 기구학 상수를 정의
# ============================================================
h = 0.3
L2 = 0.4
L3 = 0.3

# ============================================================
# 9. 관절 위치 제한
# 역기구학 해를 검사할 관절별 최소·최대 각도를 정의
# ============================================================
q1_min = -math.pi / 2.0
q1_max = math.pi / 2.0

q2_min = -1.8
q2_max = 1.8

q3_min = -2.0
q3_max = 2.0

JOINT_MIN = np.array(
    [q1_min, q2_min, q3_min],
    dtype=np.float64,
)

JOINT_MAX = np.array(
    [q1_max, q2_max, q3_max],
    dtype=np.float64,
)



# ============================================================
# 10. 말단장치 목표 위치
# 제어 또는 궤적 추종에 사용할 말단장치 목표 좌표를 정의
# ============================================================
P1 = np.array(
    [0.20, -0.30, 0.86],
    dtype=np.float64,
)

P5 = np.array(
    [0.20, 0.52, 0.62],
    dtype=np.float64,
)

# ============================================================
# 11. 초기 관절 상태
# 시뮬레이션 시작 시의 관절 위치와 속도를 지정
# ============================================================
Q_INITIAL = np.zeros(3, dtype=np.float64)
DQ_INITIAL = np.zeros(3, dtype=np.float64)



# ============================================================
# 12. 관절각 정규화
# 각도 차이를 -π부터 π 범위로 정규화
# ============================================================
def wrap_to_pi(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


# ============================================================
# 13. 역기구학 계산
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
            f"Unreachable target: ({x:.3f}, {y:.3f}, {z:.3f})"
        )

    C3 = np.clip(C3, -1.0, 1.0)
    S3 = math.sqrt(max(0.0, 1.0 - C3**2))

    q3_candidates = [
        math.atan2(S3, C3),
        math.atan2(-S3, C3),
    ]

    candidates = []

    for q3 in q3_candidates:
        angle1 = math.atan2(rho, z_local)
        angle2 = math.atan2(
            L3 * math.sin(q3),
            L2 + L3 * math.cos(q3),
        )

        q2 = angle1 - angle2
        q2 = math.atan2(math.sin(q2), math.cos(q2))

        q_candidate = np.array([q1, q2, q3], dtype=np.float64)

        valid = np.all(q_candidate >= JOINT_MIN) and np.all(
            q_candidate <= JOINT_MAX
        )

        if valid:
            candidates.append(q_candidate)

    if len(candidates) == 0:
        raise RuntimeError(
            "IK solutions exist, but none satisfy joint limits."
        )

    best_q = None
    best_cost = float("inf")

    for q_candidate in candidates:
        dq = wrap_to_pi(q_candidate - q_reference)
        cost = np.linalg.norm(dq)

        if cost < best_cost:
            best_cost = cost
            best_q = q_candidate

    return best_q.copy()


# ============================================================
# 14. 순기구학 계산
# 관절각과 링크 파라미터로 말단장치의 위치 또는 자세를 계산
# ============================================================
def forward_kinematics(q):
    q1 = q[..., 0]
    q2 = q[..., 1]
    q3 = q[..., 2]

    r = L2 * np.sin(q2) + L3 * np.sin(q2 + q3)

    x = r * np.cos(q1)
    y = r * np.sin(q1)
    z = h + L2 * np.cos(q2) + L3 * np.cos(q2 + q3)

    return np.stack([x, y, z], axis=-1)


# ============================================================
# 15. 목표 관절각 계산
# 역기구학으로 각 말단장치 목표에 대응하는 관절각을 계산
# ============================================================
Q_P1 = solve_ik(P1, Q_INITIAL)
Q_P5 = solve_ik(P5, Q_P1)



# ============================================================
# 16. 관절 단계 명령 생성
# 시간 구간별 관절 위치·속도 목표 배열을 생성
# ============================================================
NUM_CONTROL_STEPS = int(round(TOTAL_TIME / SIM_DT)) + 1
time_des = np.arange(NUM_CONTROL_STEPS, dtype=np.float64) * SIM_DT

time_des[-1] = TOTAL_TIME

q_des = np.repeat(Q_INITIAL[None, :], NUM_CONTROL_STEPS, axis=0)
q_des[time_des >= STEP_TO_P1_TIME, :] = Q_P1
q_des[time_des >= STEP_TO_P5_TIME, :] = Q_P5

dq_des = np.zeros_like(q_des)



# ============================================================
# 17. 결과 이름 생성
# 제어 이득을 파일명에 사용할 수 있는 짧은 문자열로 변환
# ============================================================
def gain_tag(value):
    return f"{value:g}".replace(".", "p").replace("-", "m")


# ============================================================
# 18. 벡터 결과 이름 생성
# 관절별 제한값을 파일명에 사용할 수 있는 문자열로 변환
# ============================================================
def vector_tag(values):
    return "-".join(gain_tag(float(value)) for value in values)


# ============================================================
# 19. 역기구학 결과 출력
# 목표점별 관절 해와 순기구학 검산 결과를 출력
# ============================================================
def print_ik_results():
    print("\n========================================")
    print("IK RESULTS")
    print("========================================")
    print("Initial [deg] :", np.rad2deg(Q_INITIAL))
    print("P1      [deg] :", np.rad2deg(Q_P1))
    print("P5      [deg] :", np.rad2deg(Q_P5))

    p1_fk = forward_kinematics(Q_P1)
    p5_fk = forward_kinematics(Q_P5)

    print("\nFK verification")
    print("P1 FK [m]     :", p1_fk)
    print("P1 error [m]  :", np.linalg.norm(P1 - p1_fk))
    print("P5 FK [m]     :", p5_fk)
    print("P5 error [m]  :", np.linalg.norm(P5 - p5_fk))


# ============================================================
# 20. 관절 목표 제한 확인
# 제한 적용 전후의 관절 목표를 비교해 포화된 축을 출력
# ============================================================
def print_step_saturation(name, q_before, q_after):
    delta_q = q_after - q_before

    ideal_initial_torque = KP * delta_q
    effort_ratio = np.abs(ideal_initial_torque) / SIM_EFFORT_LIMITS

    print(f"\n{name}: ideal torque at the step instant")

    for j in range(3):
        status = (
            "SATURATION EXPECTED"
            if effort_ratio[j] > 1.0
            else "within relaxed simulation effort limit"
        )

        print(
            f"joint_{j}: step={np.rad2deg(delta_q[j]):8.3f} deg, "
            f"Kp*step={ideal_initial_torque[j]:9.3f} N*m, "
            f"sim_limit={SIM_EFFORT_LIMITS[j]:8.1f} N*m, "
            f"ratio={effort_ratio[j]:7.3f} -> {status}"
        )


# ============================================================
# 21. 구간별 응답 지표 계산
# 각 단계 구간의 상승 시간, 오버슈트, 정상상태 오차를 계산
# ============================================================
def calculate_phase_metrics(
    time_log,
    q_actual_log,
    dq_actual_log,
    tau_pd_est_log,
    phase_name,
    phase_start,
    phase_end,
    q_before,
    q_target,
):
    mask = (time_log >= phase_start) & (time_log < phase_end)

    if math.isclose(phase_end, TOTAL_TIME):
        mask = (time_log >= phase_start) & (time_log <= phase_end)

    phase_time = time_log[mask]
    phase_q = q_actual_log[mask]
    phase_dq = dq_actual_log[mask]
    phase_tau = tau_pd_est_log[mask]

    if len(phase_time) == 0:
        return []

    metrics = []

    for j in range(3):
        step_amplitude = q_target[j] - q_before[j]
        error = q_target[j] - phase_q[:, j]

        rmse = float(np.sqrt(np.mean(error**2)))
        peak_error = float(np.max(np.abs(error)))

        tail_count = max(1, int(round(0.10 * len(phase_time))))
        final_error = float(np.mean(error[-tail_count:]))

        if abs(step_amplitude) > 1.0e-12:
            direction = math.copysign(1.0, step_amplitude)
            excess = direction * (phase_q[:, j] - q_target[j])
            overshoot = max(0.0, float(np.max(excess)))
            overshoot_percent = 100.0 * overshoot / abs(step_amplitude)

            normalized_response = (
                phase_q[:, j] - q_before[j]
            ) / step_amplitude
            rise_indices = np.flatnonzero(normalized_response >= 0.90)
            rise_time = (
                float(phase_time[rise_indices[0]] - phase_start)
                if len(rise_indices) > 0
                else math.nan
            )
        else:
            overshoot = 0.0
            overshoot_percent = 0.0
            rise_time = 0.0

        settling_band = max(
            0.02 * abs(step_amplitude),
            math.radians(0.25),
        )
        in_band = np.abs(error) <= settling_band
        settling_time = math.nan

        for local_index in range(len(in_band)):
            if np.all(in_band[local_index:]):
                settling_time = float(
                    phase_time[local_index] - phase_start
                )
                break

        metrics.append(
            {
                "phase": phase_name,
                "joint": f"joint_{j}",
                "step_deg": math.degrees(step_amplitude),
                "rise_time_90_s": rise_time,
                "settling_time_2pct_s": settling_time,
                "overshoot_deg": math.degrees(overshoot),
                "overshoot_percent": overshoot_percent,
                "rmse_deg": math.degrees(rmse),
                "max_abs_error_deg": math.degrees(peak_error),
                "final_error_deg": math.degrees(final_error),
                "peak_speed_deg_s": math.degrees(
                    float(np.max(np.abs(phase_dq[:, j])))
                ),
                "peak_abs_pd_estimate_nm": float(
                    np.max(np.abs(phase_tau[:, j]))
                ),
            }
        )

    return metrics


# ============================================================
# 22. 응답 지표 출력
# 계산된 관절별 단계 응답 지표를 정해진 형식으로 출력
# ============================================================
def print_metrics(metrics):
    print("\n========================================")
    print("STEP RESPONSE METRICS")
    print("========================================")

    header = (
        f"{'Phase':12s} {'Joint':8s} {'Rise90(s)':>10s} "
        f"{'Settle2%(s)':>12s} {'Overshoot(%)':>13s} "
        f"{'FinalErr(deg)':>14s} {'PeakVel(deg/s)':>15s}"
    )
    print(header)
    print("-" * len(header))

    for row in metrics:
        rise_text = (
            f"{row['rise_time_90_s']:.3f}"
            if math.isfinite(row["rise_time_90_s"])
            else "not reached"
        )
        settle_text = (
            f"{row['settling_time_2pct_s']:.3f}"
            if math.isfinite(row["settling_time_2pct_s"])
            else "not settled"
        )

        print(
            f"{row['phase']:12s} {row['joint']:8s} "
            f"{rise_text:>10s} {settle_text:>12s} "
            f"{row['overshoot_percent']:13.3f} "
            f"{row['final_error_deg']:14.4f} "
            f"{row['peak_speed_deg_s']:15.3f}"
        )


# ============================================================
# 23. 그래프와 로그 저장
# 관절 응답 그래프와 수치 지표를 results 폴더에 저장
# ============================================================
def save_results(
    time_log,
    q_des_log,
    dq_des_log,
    q_actual_log,
    dq_actual_log,
    tau_pd_est_log,
    metrics,
):
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    tag = (
        f"Kp{gain_tag(KP)}_Kd{gain_tag(KD)}_"
        f"Vlim{vector_tag(SIM_VELOCITY_LIMITS)}_"
        f"Elim{vector_tag(SIM_EFFORT_LIMITS)}"
    )
    base_name = f"isaaclab_joint_step_P1_P5_{tag}"

    data_path = OUTPUT_DIRECTORY / f"2.08_{base_name}.csv"
    metrics_path = OUTPUT_DIRECTORY / f"2.08_{base_name}_metrics.csv"
    plot_path = OUTPUT_DIRECTORY / f"2.08_{base_name}.png"

    q_error_log = q_des_log - q_actual_log

    data_matrix = np.column_stack(
        [
            time_log,
            q_des_log,
            dq_des_log,
            q_actual_log,
            dq_actual_log,
            q_error_log,
            tau_pd_est_log,
        ]
    )

    headers = ["time_s"]
    headers += [f"joint_{j}_desired_pos_rad" for j in range(3)]
    headers += [f"joint_{j}_desired_vel_rad_s" for j in range(3)]
    headers += [f"joint_{j}_actual_pos_rad" for j in range(3)]
    headers += [f"joint_{j}_actual_vel_rad_s" for j in range(3)]
    headers += [f"joint_{j}_position_error_rad" for j in range(3)]
    headers += [f"joint_{j}_unclipped_pd_estimate_nm" for j in range(3)]

    np.savetxt(
        data_path,
        data_matrix,
        delimiter=",",
        header=",".join(headers),
        comments="",
    )

    metric_fields = [
        "phase",
        "joint",
        "step_deg",
        "rise_time_90_s",
        "settling_time_2pct_s",
        "overshoot_deg",
        "overshoot_percent",
        "rmse_deg",
        "max_abs_error_deg",
        "final_error_deg",
        "peak_speed_deg_s",
        "peak_abs_pd_estimate_nm",
    ]

    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=metric_fields)
        writer.writeheader()
        writer.writerows(metrics)

    q_des_deg = np.rad2deg(q_des_log)
    q_actual_deg = np.rad2deg(q_actual_log)
    q_error_deg = np.rad2deg(q_error_log)
    dq_actual_deg = np.rad2deg(dq_actual_log)
    velocity_limits_deg = np.rad2deg(SIM_VELOCITY_LIMITS)

    fig, axes = plt.subplots(3, 4, figsize=(20, 12), sharex=True)

    for j in range(3):
        position_axis = axes[j, 0]
        error_axis = axes[j, 1]
        velocity_axis = axes[j, 2]
        torque_axis = axes[j, 3]

        position_axis.plot(
            time_log,
            q_des_deg[:, j],
            "--",
            linewidth=1.8,
            label="Desired step",
        )
        position_axis.plot(
            time_log,
            q_actual_deg[:, j],
            linewidth=1.5,
            label="Actual",
        )

        error_axis.plot(
            time_log,
            q_error_deg[:, j],
            color="tab:red",
            linewidth=1.4,
        )
        error_axis.axhline(0.0, color="black", linestyle="--", linewidth=0.8)

        velocity_axis.plot(
            time_log,
            dq_actual_deg[:, j],
            linewidth=1.4,
            label="Actual",
        )

        velocity_peak_deg = max(
            1.0,
            float(np.max(np.abs(dq_actual_deg[:, j]))),
        )

        if velocity_limits_deg[j] <= 2.0 * velocity_peak_deg:
            velocity_axis.axhline(
                velocity_limits_deg[j],
                color="tab:red",
                linestyle="--",
                linewidth=1.0,
                label="Simulation velocity limit",
            )
            velocity_axis.axhline(
                -velocity_limits_deg[j],
                color="tab:red",
                linestyle="--",
                linewidth=1.0,
            )
        else:
            velocity_axis.text(
                0.98,
                0.95,
                f"sim limit: +/-{SIM_VELOCITY_LIMITS[j]:g} rad/s",
                transform=velocity_axis.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                color="tab:red",
            )

        torque_axis.plot(
            time_log,
            tau_pd_est_log[:, j],
            color="tab:blue",
            linewidth=1.2,
            label="Unclipped PD estimate",
        )

        torque_peak = max(
            1.0,
            float(np.max(np.abs(tau_pd_est_log[:, j]))),
        )

        if SIM_EFFORT_LIMITS[j] <= 2.0 * torque_peak:
            torque_axis.axhline(
                SIM_EFFORT_LIMITS[j],
                color="tab:red",
                linestyle="--",
                linewidth=1.0,
                label="Simulation effort limit",
            )
            torque_axis.axhline(
                -SIM_EFFORT_LIMITS[j],
                color="tab:red",
                linestyle="--",
                linewidth=1.0,
            )
        else:
            torque_axis.text(
                0.98,
                0.95,
                f"sim limit: +/-{SIM_EFFORT_LIMITS[j]:g} N*m",
                transform=torque_axis.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                color="tab:red",
            )

        torque_axis.set_yscale("symlog", linthresh=1.0)

        for axis in axes[j, :]:
            axis.axvline(
                STEP_TO_P1_TIME,
                color="tab:purple",
                linestyle=":",
                linewidth=1.2,
            )
            axis.axvline(
                STEP_TO_P5_TIME,
                color="tab:orange",
                linestyle=":",
                linewidth=1.2,
            )
            axis.grid(True, alpha=0.45)

        position_axis.set_title(f"Joint {j} Position")
        error_axis.set_title(f"Joint {j} Position Error")
        velocity_axis.set_title(f"Joint {j} Velocity")
        torque_axis.set_title(f"Joint {j} PD Torque Estimate")

        position_axis.set_ylabel("deg")
        error_axis.set_ylabel("deg")
        velocity_axis.set_ylabel("deg/s")
        torque_axis.set_ylabel("N*m (symlog)")

        position_axis.legend(loc="best")
        velocity_axis.legend(loc="best")
        torque_axis.legend(loc="best")

    for axis in axes[-1, :]:
        axis.set_xlabel("Time (s)")

    fig.suptitle(
        "Isaac Lab Joint Step Response: 000 -> P1 -> P5\n"
        f"Kp = {KP:g}, Kd = {KD:g}\n"
        f"velocity limit = {SIM_VELOCITY_LIMITS.tolist()} rad/s, "
        f"effort limit = {SIM_EFFORT_LIMITS.tolist()} N*m",
        fontsize=16,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)

    print("\nSaved files")
    print("Data    :", data_path)
    print("Metrics :", metrics_path)
    print("Plot    :", plot_path)



print_ik_results()
print_step_saturation("000 -> P1", Q_INITIAL, Q_P1)
print_step_saturation("P1 -> P5", Q_P1, Q_P5)

print("\n========================================")
print("STEP SCHEDULE")
print("========================================")
print(f"000 hold : 0.000 to {STEP_TO_P1_TIME:.3f} s")
print(f"P1 hold  : {STEP_TO_P1_TIME:.3f} to {STEP_TO_P5_TIME:.3f} s")
print(f"P5 hold  : {STEP_TO_P5_TIME:.3f} to {TOTAL_TIME:.3f} s")
print(f"Kp={KP:g}, Kd={KD:g}, dt={SIM_DT:.6f} s")
print(
    "Original USD velocity limits [rad/s] :",
    ORIGINAL_USD_VELOCITY_LIMITS,
)
print(
    "Relaxed simulation velocity limits [rad/s] :",
    SIM_VELOCITY_LIMITS,
)
print(
    "Original USD effort limits [N*m] :",
    ORIGINAL_USD_EFFORT_LIMITS,
)
print(
    "Relaxed simulation effort limits [N*m] :",
    SIM_EFFORT_LIMITS,
)



# ============================================================
# 24. 시뮬레이션 문맥 생성
# 물리 시간 간격, 렌더링 주기, 카메라 시점을 설정
# ============================================================
sim_cfg = sim_utils.SimulationCfg(
    dt=SIM_DT,
    render_interval=RENDER_INTERVAL,
    device="cuda:0",
)

sim = sim_utils.SimulationContext(sim_cfg)

sim.set_camera_view(
    eye=(1.6, 1.6, 1.3),
    target=(0.0, 0.0, 0.5),
)

# ============================================================
# 25. 지면 생성
# 로봇 아래에 충돌 가능한 기본 지면을 생성
# ============================================================
ground_cfg = sim_utils.GroundPlaneCfg()
ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

# ============================================================
# 26. 조명 생성
# 시뮬레이션 장면을 확인할 수 있도록 돔 조명을 생성
# ============================================================
light_cfg = sim_utils.DomeLightCfg(
    intensity=3000.0,
    color=(0.75, 0.75, 0.75),
)
light_cfg.func("/World/Light", light_cfg)

# ============================================================
# 27. 로봇과 액추에이터 설정
# USD 로봇의 초기 상태와 관절 구동기 조건을 구성
# ============================================================
robot_cfg = ArticulationCfg(
    prim_path="/World/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=True,
            enabled_self_collisions=False,
        ),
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
        },
    ),
    actuators={
        "arm_pd": ImplicitActuatorCfg(
            joint_names_expr=JOINT_NAMES,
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
    },
)

robot = Articulation(robot_cfg)

sim.reset()



# ============================================================
# 28. 제어 관절 검색
# 관절 이름을 내부 인덱스로 변환하고 누락된 관절이 없는지 확인
# ============================================================
joint_ids, found_joint_names = robot.find_joints(
    JOINT_NAMES,
    preserve_order=True,
)

print("\n========================================")
print("ROBOT JOINTS")
print("========================================")
print("Joint IDs   :", joint_ids)
print("Joint names :", found_joint_names)

if len(joint_ids) != 3:
    raise RuntimeError(
        "joint_0, joint_1, joint_2 were not all found."
    )

device = robot.device

# ============================================================
# 29. 초기 관절 상태 적용
# 초기 위치와 속도 목표를 시뮬레이터에 기록
# ============================================================
q0_tensor = torch.tensor(
    Q_INITIAL,
    dtype=torch.float32,
    device=device,
).unsqueeze(0)

dq0_tensor = torch.tensor(
    DQ_INITIAL,
    dtype=torch.float32,
    device=device,
).unsqueeze(0)

robot.write_joint_state_to_sim(
    q0_tensor,
    dq0_tensor,
    joint_ids=joint_ids,
)
robot.set_joint_position_target(q0_tensor, joint_ids=joint_ids)
robot.set_joint_velocity_target(dq0_tensor, joint_ids=joint_ids)
robot.write_data_to_sim()
robot.update(SIM_DT)



# ============================================================
# 30. 제어 기록 버퍼
# 시간, 목표, 실제 관절 상태와 토크를 저장할 목록을 준비
# ============================================================
time_log = []
q_des_log = []
dq_des_log = []
q_actual_log = []
dq_actual_log = []
tau_pd_est_log = []

print("\n========================================")
print("START STEP RESPONSE")
print("========================================")

previous_phase = None
print_interval_steps = max(1, int(round(0.5 / SIM_DT)))

# ============================================================
# 31. 제어 반복 실행
# 각 물리 단계의 목표·토크·상태를 계산하고 기록
# ============================================================
for k in range(NUM_CONTROL_STEPS):
    if not simulation_app.is_running():
        break

    q_now_tensor = robot.data.joint_pos[0, joint_ids].clone()
    dq_now_tensor = robot.data.joint_vel[0, joint_ids].clone()

    q_now = q_now_tensor.detach().cpu().numpy()
    dq_now = dq_now_tensor.detach().cpu().numpy()

    q_target_np = q_des[k]
    dq_target_np = dq_des[k]

    if time_des[k] < STEP_TO_P1_TIME:
        phase = "000"
    elif time_des[k] < STEP_TO_P5_TIME:
        phase = "P1"
    else:
        phase = "P5"

    if phase != previous_phase:
        print(
            f"[{time_des[k]:.3f} s] target -> {phase}: "
            f"{np.rad2deg(q_target_np).round(3)} deg"
        )
        previous_phase = phase

    q_target = torch.tensor(
        q_target_np,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    dq_target = torch.tensor(
        dq_target_np,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    tau_pd_est = (
        KP * (q_target_np - q_now)
        + KD * (dq_target_np - dq_now)
    )

    robot.set_joint_position_target(q_target, joint_ids=joint_ids)
    robot.set_joint_velocity_target(dq_target, joint_ids=joint_ids)
    robot.write_data_to_sim()

    time_log.append(time_des[k])
    q_des_log.append(q_target_np.copy())
    dq_des_log.append(dq_target_np.copy())
    q_actual_log.append(q_now.copy())
    dq_actual_log.append(dq_now.copy())
    tau_pd_est_log.append(tau_pd_est.copy())

    if k % print_interval_steps == 0:
        print(
            f"[{time_des[k]:6.3f} s] "
            f"q_des={np.rad2deg(q_target_np).round(2)} deg | "
            f"q={np.rad2deg(q_now).round(2)} deg"
        )

    if k == NUM_CONTROL_STEPS - 1:
        break

    sim.step()
    robot.update(SIM_DT)


print("\n========================================")
print("STEP RESPONSE FINISHED")
print("========================================")



# ============================================================
# 32. 기록 배열 변환
# 수집한 목록을 오차 계산과 파일 저장에 사용할 NumPy 배열로 변환
# ============================================================
time_log = np.asarray(time_log)
q_des_log = np.asarray(q_des_log)
dq_des_log = np.asarray(dq_des_log)
q_actual_log = np.asarray(q_actual_log)
dq_actual_log = np.asarray(dq_actual_log)
tau_pd_est_log = np.asarray(tau_pd_est_log)

if len(time_log) > 0:
    metrics = []
    metrics.extend(
        calculate_phase_metrics(
            time_log,
            q_actual_log,
            dq_actual_log,
            tau_pd_est_log,
            "000_to_P1",
            STEP_TO_P1_TIME,
            STEP_TO_P5_TIME,
            Q_INITIAL,
            Q_P1,
        )
    )
    metrics.extend(
        calculate_phase_metrics(
            time_log,
            q_actual_log,
            dq_actual_log,
            tau_pd_est_log,
            "P1_to_P5",
            STEP_TO_P5_TIME,
            TOTAL_TIME,
            Q_P1,
            Q_P5,
        )
    )

    print_metrics(metrics)

    print("\nFinal desired [deg]:", np.rad2deg(q_des_log[-1]))
    print("Final actual  [deg]:", np.rad2deg(q_actual_log[-1]))
    print(
        "Final error   [deg]:",
        np.rad2deg(q_des_log[-1] - q_actual_log[-1]),
    )

    save_results(
        time_log,
        q_des_log,
        dq_des_log,
        q_actual_log,
        dq_actual_log,
        tau_pd_est_log,
        metrics,
    )
else:
    print("No samples were collected; no result files were written.")



# ============================================================
# 33. 시뮬레이션 종료
# 모든 결과 처리가 끝난 뒤 시뮬레이션 애플리케이션을 종료
# ============================================================
simulation_app.close()
