# 02 Python 실습

- 상위: [01 코드 설명](01%20%EC%BD%94%EB%93%9C%20%EC%84%A4%EB%AA%85.md)
- 2.12–2.16은 **Python만으로** 궤적·제어 계산과 로봇 애니메이션을 확인하는 실습. Isaac Sim·MATLAB 설치 불필요.
- 이전 MATLAB 예제와 수치·그래프·프레임 비교를 완료한 계산 사용. [비교 기록](../%EC%9E%90%EB%A3%8C/MATLAB%20Python%20%EB%B3%80%ED%99%98%20%EA%B2%80%EC%A6%9D.md)은 참고용.

## 준비

- 터미널을 열고 아래 명령을 순서대로 실행. 자료를 다른 위치에 받았다면 첫 경로 변경.
- 환경 생성·패키지 설치는 처음 한 번만 실행.

~~~bash
cd "$HOME/Projects/robotics-handover/인수인계/Isaac Sim study/2주차 Model-based Control/코드"
ls python/model_based_control_2.12_cartesian.py
conda create -n week2-python python=3.11 -y
conda activate week2-python
python -m pip install -r python/requirements.txt
python -c "import numpy, matplotlib, PIL; print('준비 완료')"
~~~

- 새 터미널에서는 위 cd 명령과 conda activate week2-python만 실행.
- 예제는 하나씩 실행. 그래프 창을 모두 닫으면 터미널로 복귀.

## 2.12 말단이 직선으로 이동하는 궤적

~~~bash
python python/model_based_control_2.12_cartesian.py --animate
~~~

- 확인: 말단이 P1→P10 직선을 따라 이동. 관절 위치·속도·가속도와 경로의 이동 거리·속도·가속도 표시.

![2.12_01_robot](../%EC%9E%90%EB%A3%8C/%EC%9D%B4%EB%AF%B8%EC%A7%80/2.12_01_robot.png)

![2.12_02_profile](../%EC%9E%90%EB%A3%8C/%EC%9D%B4%EB%AF%B8%EC%A7%80/2.12_02_profile.png)

## 2.13 P1→P5 관절 궤적

~~~bash
python python/model_based_control_2.13_joint_trapezoidal.py --animate
~~~

- 확인: 관절 속도의 가속→등속→감속 구간. 관절각을 보간하므로 말단 경로는 직선과 다를 수 있음.

![2.13_01_joint_states](../%EC%9E%90%EB%A3%8C/%EC%9D%B4%EB%AF%B8%EC%A7%80/2.13_01_joint_states.png)

## 2.14 초기 자세→P1→P5 PD 제어

~~~bash
python python/model_based_control_2.14_joint_pd.py --animate
~~~

- 확인: 목표·실제 관절 위치·속도, 구동 토크, 위치·속도 오차.
- P5 도착 시 계산을 끝내므로 마지막 오차가 남을 수 있음.

![2.14_01_tracking_error](../%EC%9E%90%EB%A3%8C/%EC%9D%B4%EB%AF%B8%EC%A7%80/2.14_01_tracking_error.png)

## 2.15 P5에서 1초 유지하는 PD 제어

~~~bash
python python/model_based_control_2.15_joint_pd_hold.py --animate
~~~

- 확인: 2.14와 같은 이동 후 1초 유지. 최종 위치 오차가 줄어드는지 확인.
- 목표 곡선의 작은 표시 오프셋은 계산·오차 값에 적용하지 않음.

![2.15_01_joint_states](../%EC%9E%90%EB%A3%8C/%EC%9D%B4%EB%AF%B8%EC%A7%80/2.15_01_joint_states.png)

![2.15_02_tracking_error](../%EC%9E%90%EB%A3%8C/%EC%9D%B4%EB%AF%B8%EC%A7%80/2.15_02_tracking_error.png)

## 2.16 P·PD·PID·중력 보상 비교

~~~bash
python python/model_based_control_2.16_controller_comparison.py --animate
~~~

- 확인: 0.5초에 목표가 0°→15°로 바뀔 때 응답 비교. 개별 그래프 4개·모아 보는 비교 그래프 1개·로봇 애니메이션 4개 표시.
- 단순화 모델: 두 링크가 있지만 두 번째 관절은 고정하고 한 관절만 제어.
- P 제어의 마지막 샘플은 정상상태 값으로 해석하지 않음.

![2.16_01_comparison](../%EC%9E%90%EB%A3%8C/%EC%9D%B4%EB%AF%B8%EC%A7%80/2.16_01_comparison.png)

## 실행 결과

- 실행 시 코드/결과/model_based_control_2.실습번호_이름/에 저장.
- 예: 2.12 결과는 model_based_control_2.12_cartesian/ 아래 **2.12_01_results.npz**, **2.12_02_results.csv**, **2.12_03_summary.json**, **2.12_04_robot.png** 등.
- NPZ는 전체 배열, CSV는 시간별 수치, JSON은 최종 값·최대 오차, PNG는 그래프.
- 결과 폴더는 실행 시 생성하며 인수인계에는 포함하지 않음. 수업용 이미지만 자료/이미지/에 보관.
- 같은 경로에 재실행하면 기존 결과를 덮어씀.

## 추가 인자

| 인자 | 기능 |
|---|---|
| --animate | 로봇·관절 그래프 재생, GUI 필요 |
| --show | 정지 그래프 창 표시 |
| --gif | 번호가 붙은 로봇 GIF 저장, 화면 없이도 가능 |
| --output-dir 경로 | 저장 폴더 변경 |
| --seed 정수 | 작업공간 점들의 난수 시드, 기본 0 |
| --help | 옵션 확인 |

- 화면 없이 결과만 저장하려면 --animate 없이 실행.

~~~bash
python python/model_based_control_2.12_cartesian.py
~~~

## 참고사항

- 계산값·곡선·로봇 좌표는 이전 MATLAB 기준과 허용오차 안에서 일치. 글꼴·창 배치는 다름.
- 작업공간의 점들은 재현을 위해 난수 시드를 고정. 제어 계산과는 무관.
- 실제 애니메이션 속도는 PC 렌더링 성능에 따라 달라질 수 있음.
