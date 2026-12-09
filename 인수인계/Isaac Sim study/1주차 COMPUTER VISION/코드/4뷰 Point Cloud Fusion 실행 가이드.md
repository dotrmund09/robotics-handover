---
date: 2026-12-10
tags:
  - handover
  - study/isaac-lab
  - vision
verification: saved-four-view-fusion-executed
---

# 4뷰 Point Cloud Fusion 실행 가이드

상위: [1주차 안내사항](../00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md) · 자료 대응: 1주차 Vision 자료와 코드 대응（별도 Vault 참고 노트）

새 PC의 환경 설치·배포 ZIP 다운로드·샘플 실행은 [4뷰 Point Cloud Fusion 새 PC 설치 및 다운로드](4%EB%B7%B0%20Point%20Cloud%20Fusion%20%EC%83%88%20PC%20%EC%84%A4%EC%B9%98%20%EB%B0%8F%20%EB%8B%A4%EC%9A%B4%EB%A1%9C%EB%93%9C.md)를 따른다.

## 목적과 확인 범위

4대 고정 카메라의 RGB-D를 각각 3D로 역투영하고, 카메라 pose를 이용해 공통 World 좌표계로 변환한 뒤 하나의 컬러 점군으로 결합한다. [1주차 PDF](../%EC%9E%90%EB%A3%8C/isaacsim%20%EC%97%AC%EB%A6%84%EB%B0%A9%ED%95%99%20%EC%8A%A4%ED%84%B0%EB%94%94%201%EC%A3%BC%EC%B0%A8.pdf) p.16–21의 처리 흐름에 대응한다.

2026-12-10 현재 컴퓨터의 `/home/irl24/Downloads/AILAB-summer-school-2026-main/day2/`에서 아래 두 구현과 저장된 4뷰 입력을 확인했다. 두 파일은 `4view_pointcloud_fusion/`에 수정 없이 복사했다. 기능은 확인했지만, PDF 발표 당시 사용한 파일과 완전히 같은 버전인지는 확정하지 않았다. 출처·SHA-256·검증 조건은 같은 폴더의 `source_manifest.json`에 기록했다.

| 등록 코드 | 역할 |
|---|---|
| [static_multicamera_capture.py](4view_pointcloud_fusion/static_multicamera_capture.py) | 테이블·YCB cracker box·고정 카메라 4대를 구성하고 같은 장면 상태에서 RGB-D·K·pose·개별 World PLY 저장 |
| [multiview_fusion.py](4view_pointcloud_fusion/multiview_fusion.py) | 저장한 RGB-D를 역투영 → World 변환 → 결합 → voxel·통계적 이상점 제거 → 장면·물체 PLY 저장 |

촬영은 로봇 없이 고정 카메라 4대로 수행한다. 융합 코드는 입력 폴더의 `view_*`를 모두 읽으므로, 정확히 4뷰 실습을 할 때는 `view_000`–`view_003`만 있는 별도 입력 폴더를 사용한다.

## 준비

- 새 촬영: NVIDIA RTX 카메라 렌더링이 가능한 Isaac Sim·Isaac Lab 환경과 YCB USD asset 접근이 필요하다.
- 저장된 데이터 융합: Isaac Sim을 실행하지 않고 NumPy, OpenCV, Open3D, PyYAML, SciPy로 수행한다.
- 현재 PC에서 융합을 검증한 Python: `/home/irl24/anaconda3/envs/env_isaaclab/bin/python`.
- 확인한 패키지: NumPy 1.26.0, SciPy 1.15.3, Open3D 0.19.0, opencv-python 4.11.0.86, PyYAML 6.0.3.
- 현재 PC 설치 파일 기준: `/home/irl24/IsaacLab/VERSION`은 2.3.2, `/home/irl24/isaac-sim/VERSION`은 `5.1.0-rc.19+release.26219.9c81211b.gl`. 새 촬영의 호환성은 이번에 실행 검증하지 않았다.

## 실행 방법

### 1. 작업 위치와 Python 환경

현재 PC에서는 다음과 같이 시작한다. 다른 PC에서는 Vault 경로와 Isaac Lab 환경 이름을 맞춘다.

```bash
conda activate env_isaaclab
cd "/home/irl24/Documents/Obsidian Vault/Obsidian-Vault/인수인계/Isaac Sim study/1주차 COMPUTER VISION/코드/4view_pointcloud_fusion"
```

### 2. 고정 카메라 4뷰 촬영

아래는 소스의 CLI에 맞춘 재현 명령이다. 이번 등록 작업에서는 시뮬레이터를 새로 실행하지 않았다. 기존 데이터와 섞이지 않도록 비어 있는 출력 경로를 지정한다.

```bash
python static_multicamera_capture.py \
  --enable_cameras --headless \
  --output-dir captures/static_four_views \
  --settle-steps 120 \
  --min-depth 0.05 --max-depth 2.0
```

GUI를 보려면 `--headless`를 생략한다. 스크립트는 카메라 4대의 데이터를 저장한 뒤 종료한다. 기본 물체는 `003_cracker_box.usd`, 테이블 상판 높이는 1m이며 물체 초기 위치는 `(0, 0, 1.03)`이다.

### 3. 4뷰 점군 융합

```bash
python multiview_fusion.py \
  --input-dir captures/static_four_views \
  --output-dir results/static_four_views/fusion \
  --view-output-dir results/static_four_views/views \
  --voxel-size 0.003
```

물체 점군을 Open3D로 확인하려면 `--visualize`를 추가한다. 화면이 없는 환경에서는 이 옵션을 생략한다. `--view-output-dir`를 지정하지 않으면 바탕화면 `~/Desktop/multiview_views`에 개별 뷰 결과가 저장되므로 명시적으로 지정하는 것을 권한다.

### 4. 현재 PC의 기존 입력으로 융합만 재현

새 촬영 없이 검증에 사용한 4뷰 입력을 다시 읽는 명령이다. 아래 원래 PC 경로의 입력 중 RGB·depth·metadata는 이제 코드 폴더의 `sample_data/`와 배포 ZIP에도 포함되어 있다. 다른 PC에서는 [샘플 실행 절차](4%EB%B7%B0%20Point%20Cloud%20Fusion%20%EC%83%88%20PC%20%EC%84%A4%EC%B9%98%20%EB%B0%8F%20%EB%8B%A4%EC%9A%B4%EB%A1%9C%EB%93%9C.md#3-%EC%83%98%ED%94%8C-%EC%8B%A4%ED%96%89%EA%B3%BC-%EC%84%B1%EA%B3%B5-%EA%B8%B0%EC%A4%80)로 같은 입력을 사용할 수 있다.

```bash
python multiview_fusion.py \
  --input-dir /home/irl24/Downloads/AILAB-summer-school-2026-main/day2/captures/static_multicamera \
  --output-dir results/existing_four_views/fusion \
  --view-output-dir results/existing_four_views/views
```

## 입력·출력 규격

각 `view_000`–`view_003` 입력 폴더에는 다음 파일이 필요하다.

| 입력 | 의미 |
|---|---|
| `rgb.png` | depth와 픽셀 위치가 일치하는 컬러 영상 |
| `depth_m.npy` | `(480, 640)` float32, m 단위의 광학축 방향 깊이 `distance_to_image_plane` |
| `metadata.yaml` | `intrinsic_matrix`, `camera_convention: ros`, `camera_position_world`, `camera_quaternion_world_wxyz`, `target_object_position_world` |

촬영 코드는 위 파일 외에도 `depth_colored.png`, `pointcloud_world.ply`를 저장한다. 융합 코드는 기존 PLY를 이어 붙이는 대신 RGB-D와 metadata로 다시 점군을 계산한다.

융합 출력은 `merged_scene.ply`, `merged_object.ply`, `fusion_summary.yaml`이다. 별도로 각 뷰의 RGB·depth 시각화·World PLY가 `--view-output-dir` 아래에 저장된다.

## 좌표계와 주요 설정

ROS optical 기준은 $+X$ 오른쪽, $+Y$ 아래, $+Z$ 전방이다. `wxyz` quaternion을 SciPy의 `xyzw` 순서로 바꾸어 회전행렬을 얻으며, 행벡터 배열은 다음과 같이 변환한다.

```python
points_world = points_camera_ros @ rotation_world_camera.T + camera_position_world
```

- 해상도 640×480, `focal_length=8.0`, clipping range 0.02–5.0m.
- 기본 유효 depth 범위는 0.05–2.0m, voxel 크기는 0.003m.
- 저장된 4뷰의 실제 $K$는 $f_x=f_y\approx244.3331$, $c_x=320$, $c_y=240$이다. PDF p.20의 `focal_length=9`, $c_y=230$ 표기와 차이가 있으므로 실제 입력의 metadata를 기준으로 한다.
- 물체 점군은 metadata의 물체 위치를 중심으로 기본 최소 `(-0.16, -0.16, -0.145)`, 최대 `(0.16, 0.16, 0.16)`m의 상자를 잘라 얻는다. `--crop-min`, `--crop-max`로 변경한다. 의미 기반 분할 결과는 아니다.
- 기본 통계적 이상점 제거는 이웃 30개, 표준편차 비율 2.0이다.
- 이 구현은 알려진 카메라 pose로 좌표 변환·결합하며, ICP나 TSDF 최적화를 수행하지 않는다.

## 검증 결과

2026-12-10 등록한 `multiview_fusion.py`를 기존 `static_multicamera` 입력으로 실행해 종료 코드 0을 확인했다. 새 촬영·GPU 렌더링은 검증 범위에 포함하지 않았다.

| 뷰 | 유효 depth에서 복원한 점 | 뷰별 voxel 처리 후 |
|---|---:|---:|
| `view_000` | 181,066 | 104,092 |
| `view_001` | 169,887 | 89,500 |
| `view_002` | 167,485 | 91,835 |
| `view_003` | 190,325 | 58,277 |

최종 전체 장면은 **167,664점**, 물체 영역은 **12,140점**이다. 검증 산출물은 Vault의 `outputs/4view-fusion-check-20261210/`에 저장했다. 원본 입력과 바탕화면의 기존 결과는 덮어쓰지 않았다.

## 다른 후보와 구분

현재 PC의 `/home/irl24/ros2_ws/src/isaac_pointcloud_merger/`도 확인했다. `/point`, `/point1` 두 입력을 TF로 `world`에 변환·합치는 ROS 2 C++ 패키지이므로 이 4뷰 실습의 등록 코드에는 포함하지 않았다. `/home/irl24/Desktop/multiview_views/`는 4뷰의 RGB·컬러 depth·PLY 결과 폴더이며, 융합에 필요한 원본 depth·metadata 입력 폴더와 구별한다.
