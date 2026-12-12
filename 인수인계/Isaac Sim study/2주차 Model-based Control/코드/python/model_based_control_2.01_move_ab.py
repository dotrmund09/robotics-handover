"""두 관절 목표 A와 B를 반복 추종하는 위치 제어 예제."""

# ============================================================
# 1. Isaac Sim 시작
# 다른 Isaac Lab 모듈보다 먼저 시뮬레이션 애플리케이션을 시작
# ============================================================
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=False)
simulation_app = app_launcher.app

import math
from pathlib import Path

import isaaclab.sim as sim_utils
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR


@configclass
# ============================================================
# 2. 테이블 위 로봇 장면 구성
# 커스텀 로봇, 테이블, 물체, 지면, 조명을 장면에 배치
# ============================================================
class CustomManipulatorOnTableCfg(InteractiveSceneCfg):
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
            joint_names_expr=["joint_0", "joint_1", "joint_2"],  # PD 제어 대상 관절
            stiffness=400.0,  # 비례 이득
            damping=40.0,     # 미분 이득
        ),
    },
)



# ============================================================
# 3. 시뮬레이션 제어 실행
# 로봇 상태를 읽고 목표를 적용하면서 물리 시뮬레이션을 반복
# ============================================================
def run_simulator(
    sim: sim_utils.SimulationContext,
    scene: InteractiveScene,
):
    """커스텀 로봇의 세 관절을 위치 제어한다."""
    robot: Articulation = scene["my_robot"]
    sim_dt = sim.get_physics_dt()


    controlled_joint_ids, _ = robot.find_joints("joint_[0-2]")  # 관절 인덱스만 사용
    joint_position_target = robot.data.default_joint_pos.clone()

    pose_A = torch.tensor([0.5, 0.35, 0.25], device=robot.device)
    pose_B = torch.tensor([-0.5, -0.35, -0.25], device=robot.device)

    current_target = pose_A.clone()

    threshold = 0.05

    while simulation_app.is_running():
        current_joint_pos = robot.data.joint_pos[:, controlled_joint_ids]  # 크기: (환경 수, 3)

        error_to_A = torch.norm(current_joint_pos - pose_A, dim=-1)

        error_to_B = torch.norm(current_joint_pos - pose_B, dim=-1)
        if torch.all(error_to_A < threshold):
            current_target = pose_B
        elif torch.all(error_to_B < threshold):
            current_target = pose_A
        joint_position_target[:, controlled_joint_ids] = current_target

        robot.set_joint_position_target(
            joint_position_target[:, controlled_joint_ids],
            joint_ids=controlled_joint_ids,
        )

        scene.write_data_to_sim()  # 파이썬 버퍼를 PhysX로 전송
        sim.step() # 물리엔진이 1/75초 동안 충돌, 모터 힘 계산 후 이동
        scene.update(sim_dt)  # 최신 로봇 상태를 robot.data로 가져오기




# ============================================================
# 4. 시뮬레이션 초기화와 실행
# 시뮬레이션 문맥과 장면을 만든 뒤 실행 함수를 호출
# ============================================================
def main():
    """시뮬레이터와 장면을 생성하고 제어 루프를 시작한다."""
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 75.0)  # 75 Hz 물리 시간 간격
    sim = sim_utils.SimulationContext(sim_cfg)  # 시뮬레이션 컨텍스트를 생성
    scene_cfg = CustomManipulatorOnTableCfg(
        num_envs=5,
        env_spacing=2.0,
    )
    scene = InteractiveScene(scene_cfg)

    sim.reset()

    run_simulator(sim, scene)


# ============================================================
# 5. 프로그램 종료 처리
# 직접 실행된 경우 진입 함수를 호출하고 시뮬레이션을 종료
# ============================================================
if __name__ == "__main__":
    main()
    simulation_app.close()
