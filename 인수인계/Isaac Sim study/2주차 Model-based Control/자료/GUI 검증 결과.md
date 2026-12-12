# 2주차 GUI 검증 결과


> 이전 파일명으로 기록한 검증 이력. 현재 인수인계는 번호가 붙은 Python 코드와 강의 이미지로 구성하며, 상세 실행 산출물은 제외.

- 날짜: 2026-12-10
- 상위: [안내사항](../00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md)
- 기존 정적·headless 검사: [파일별 검증 결과](%ED%8C%8C%EC%9D%BC%EB%B3%84%20%EA%B2%80%EC%A6%9D%20%EA%B2%B0%EA%B3%BC.md)
- 환경: study-verification / RTX 5080 / Isaac Sim 5.1.0 / Isaac Lab 2.3.2 / X11 DISPLAY=:0.
- 원본 파일 내용은 유지. 동일한 임시 복사본을 GUI 하네스로 실행.

## 확인 범위

- Isaac GUI 11회 실행: 네이티브 창·장면·머티리얼·모델 표시 및 물리 실행 확인.
- 실행 중·마지막 프레임을 저장하고 관절 상태·관측·보상의 유한 값 확인. 일부 대표 프레임은 직접 열어 비교.
- headless가 고정된 예제는 AppLauncher의 headless만 False로 오버라이드. 원본의 sim.step/render 호출은 유지.
- 2주차 반복 예제는 450 step 제한, 대화형 IK는 목표 1개와 q 입력. 3주차 학습은 2 iteration, 재생·agent는 120–180 policy step 제한.
- 검증 초기에 렌더링 플래그를 덮은 하네스 문제를 수정하고, 영향받은 PD·궤적 예제를 원래 렌더링 호출로 재실행. 아래 표는 정정 후 결과.

## 종료 확인

- 2주차 A/B 이동·3주차 Cartpole 재생을 대표로 창 닫기 요청.
- A/B 이동: 실행 루프 중지 후 네이티브 정리가 약 69초 동안 완료되지 않아 검증 프로세스 종료 필요.
- Cartpole 재생: 창 닫기 후 실행 루프 중지·Simulation App Shutting Down 로그·프로세스 종료 코드 0 확인.
- GUI 표시·동작과 정상 종료 판정을 구분. 나머지 Isaac 실행은 증거 저장 후 하네스로 종료했으므로 일반 종료 개별 미검증.

## GUI 시간 진행 주의

- unlimited PD와 Kp400_Kd20 이름의 보상 OFF PD: 요청 physics dt 0.0005s, GUI sim.step 호출당 current_time 증가 약 0.002s.
- 각각 5,000회·9,000회에서 차이 기록. 단순 반복 번호 기반 시간축을 실제 물리 시간으로 해석하면 약 4배 차이.
- 해당 두 파일은 화면·움직임·결과 저장은 확인했으나 GUI에서 제어 주기·성능 비교를 정상 판정하지 않음.
- 대표 PDcontrol.py는 원래 코드의 render=False·별도 render 및 자체 시간 검사로 계산 구간 완료.
- 후속 작업: 고속 제어와 렌더링을 분리하고 물리 clock 기준으로 로그를 재검증.

## MATLAB GUI

- MATLAB 5개 파일에서 그래프 창 15개 생성. 각 파일의 대표 네이티브 창 1개 저장.
- 그래프 창 표시·drawnow·닫기 확인, 각 batch 프로세스 정상 종료.
- pause 지연은 비활성화. 모든 그래프 내용의 독립적인 수학적 정당성 검증은 아님.

| 파일 | GUI 창 수 | 닫기·프로세스 종료 |
|---|---:|---|
| cartesian.m | 3 | 확인 |
| joint_PD_control_zero_p1_p5.m | 3 | 확인 |
| joint_trapezoidal_p1_p5.m | 2 | 확인 |
| joint_zero_p1_p5.m | 3 | 확인 |
| two_link_step_P_PD_PID_PD_gravity.m | 4 | 확인 |

## Isaac 파일별 GUI 결과

| 예제 | GUI 결과 | 물리 step | 시간·종료 제한 |
|---|---|---:|---|
| [move-AB-native](../%EC%BD%94%EB%93%9C/python/model_based_control_2.01_move_ab.py) | GUI 표시·실행 확인 | 450 | 창 닫기 후 정리 지연 |
| [week2-custom_manipulator_3dof_DH_ee](../%EC%BD%94%EB%93%9C/python/model_based_control_2.04_forward_kinematics.py) | GUI 표시·실행 확인 | 450 | 증거 저장 후 하네스 종료; 일반 종료 개별 미검증 |
| [week2-custom_manipulator_3dof_IK](../%EC%BD%94%EB%93%9C/python/model_based_control_2.05_inverse_kinematics.py) | GUI 표시·실행 확인 | 67 | 증거 저장 후 하네스 종료; 일반 종료 개별 미검증 |
| [week2-custom_manipulator_3dof_move_sin](../%EC%BD%94%EB%93%9C/python/model_based_control_2.02_move_sin.py) | GUI 표시·실행 확인 | 450 | 증거 저장 후 하네스 종료; 일반 종료 개별 미검증 |
| [week2-custom_manipulator_3dof_read_ee](../%EC%BD%94%EB%93%9C/python/model_based_control_2.03_read_ee.py) | GUI 표시·실행 확인 | 450 | 증거 저장 후 하네스 종료; 일반 종료 개별 미검증 |
| [week2-isaaclab_joint_step_PDcontrol](../%EC%BD%94%EB%93%9C/python/model_based_control_2.06_pd_step.py) | GUI 표시·실행 확인 | 4,500 | 증거 저장 후 하네스 종료; 일반 종료 개별 미검증 |
| [week2-isaaclab_joint_step_PDcontrol_limited](../%EC%BD%94%EB%93%9C/python/model_based_control_2.07_pd_limited.py) | GUI 표시·실행 확인 | 4,500 | 증거 저장 후 하네스 종료; 일반 종료 개별 미검증 |
| [week2-isaaclab_joint_step_PDcontrol_unlimited](../%EC%BD%94%EB%93%9C/python/model_based_control_2.08_pd_unlimited.py) | GUI 확인·시간 주의 | 5,000 | 요청 dt=0.0005s / 실제 증가=0.00200000009–0.00200000009s (5,000회). |
| [week2-isaaclab_joint_step_ee3d_Kp400_Kd20_GravityCompOff](../%EC%BD%94%EB%93%9C/python/model_based_control_2.09_pd_gravity_off.py) | GUI 확인·시간 주의 | 9,000 | 요청 dt=0.0005s / 실제 증가=0.00200000009–0.00200000009s (9,000회). |
| [week2-custom_manipulator_3dof_trajectory_joint_space_PD_control](../%EC%BD%94%EB%93%9C/python/model_based_control_2.10_trajectory_pd.py) | GUI 표시·실행 확인 | 2,683 | 증거 저장 후 하네스 종료; 일반 종료 개별 미검증 |
| [week2-custom_manipulator_3dof_trajectory_joint_space_PD_gravity_comp_control](../%EC%BD%94%EB%93%9C/python/model_based_control_2.11_trajectory_gravity.py) | GUI 표시·실행 확인 | 2,683 | 증거 저장 후 하네스 종료; 일반 종료 개별 미검증 |

## 증거

- 구조화된 GUI 결과 (인수인계에서 제외)
- 원본 크기 화면·프레임·실행 로그·검증 도구는 인수인계에서 제외. 강의 이미지만 현재 코드 설명에 연결.

[현재 번호의 코드·실행 이미지](../%EC%BD%94%EB%93%9C/01%20%EC%BD%94%EB%93%9C%20%EC%84%A4%EB%AA%85.md)
