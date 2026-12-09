---
date: 2026-12-10
tags:
  - handover
  - study/isaac-lab
  - vision
verification: saved-four-view-fusion-executed
---

# 4뷰 Point Cloud Fusion 실행 가이드

- 상위: [1주차 안내사항](../00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md)
- 설치·다운로드·실행 명령: [최상위 안내에 통합](../00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md#%EC%84%A4%EC%B9%98-%EB%B0%8F-%EB%8B%A4%EC%9A%B4%EB%A1%9C%EB%93%9C)
- 자료 대응: 1주차 Vision 자료와 코드 대응（별도 Vault 참고 노트）

## 목적과 확인 범위

- 처리: 4대 RGB-D → 역투영 → 공통 World 좌표 변환 → 컬러 점군 결합
- 자료: [1주차 PDF](../%EC%9E%90%EB%A3%8C/isaacsim%20%EC%97%AC%EB%A6%84%EB%B0%A9%ED%95%99%20%EC%8A%A4%ED%84%B0%EB%94%94%201%EC%A3%BC%EC%B0%A8.pdf) p.16–21
- 확인일: 2026-12-10
- 출처: `/home/irl24/Downloads/AILAB-summer-school-2026-main/day2/`
- 등록 위치: `코드/4view_pointcloud_fusion/` / 두 Python 파일 원문 복사
- 확인 수준: 기능·기존 4뷰 입력 확인 / PDF 발표 당시 동일 버전 여부 미확정
- 출처·SHA-256·검증 조건: `source_manifest.json`

## 코드 역할

| 파일 | 역할 |
|---|---|
| [static_multicamera_capture.py](4view_pointcloud_fusion/static_multicamera_capture.py) | 테이블·물체·카메라 4대 구성 → 같은 장면 상태의 RGB-D·K·pose·World PLY 저장 |
| [multiview_fusion.py](4view_pointcloud_fusion/multiview_fusion.py) | RGB-D 역투영 → World 변환 → 결합 → voxel·이상점 제거 → 장면·물체 PLY 저장 |

- 촬영 구성: 고정 카메라 4대 / 로봇 없음
- 촬영 장면: YCB `003_cracker_box.usd` / 테이블 상판 1m / 물체 초기 위치 `(0, 0, 1.03)`
- 융합 입력: `view_*` 전체 / 4뷰 실습은 `view_000`–`view_003`만 포함한 폴더 사용
- 원본 PLY: 융합 입력으로 직접 결합하지 않음 / RGB-D·metadata에서 재계산

## 준비

- 새 촬영: RTX 렌더링 지원 Isaac Sim·Isaac Lab·YCB USD 접근
- 기존 데이터 융합: NumPy·OpenCV·Open3D·PyYAML·SciPy
- 검증 Python: `/home/irl24/anaconda3/envs/env_isaaclab/bin/python`
- 검증 패키지: NumPy 1.26.0 / SciPy 1.15.3 / Open3D 0.19.0 / opencv-python 4.11.0.86 / PyYAML 6.0.3
- 로컬 설치 파일: Isaac Lab `2.3.2` / Isaac Sim `5.1.0-rc.19+release.26219.9c81211b.gl`
- 버전 출처: `/home/irl24/IsaacLab/VERSION`, `/home/irl24/isaac-sim/VERSION`
- 새 촬영 호환성: 실행 미검증

## 입력·출력 규격

| 입력 | 규격 |
|---|---|
| `rgb.png` | depth와 픽셀 정렬된 컬러 영상 / RGBA 출력은 RGB 3채널 사용 |
| `depth_m.npy` | `(480, 640)` float32 / m 단위 / 광학축 방향 `distance_to_image_plane` |
| `metadata.yaml` | `intrinsic_matrix`, `camera_convention: ros`, `camera_position_world`, `camera_quaternion_world_wxyz`, `target_object_position_world` |

- 촬영 추가 출력: `depth_colored.png`, `pointcloud_world.ply`
- 융합 출력: `merged_scene.ply`, `merged_object.ply`, `fusion_summary.yaml`
- 뷰별 출력: RGB·컬러 depth·World PLY
- 출력 경로: `--output-dir`, `--view-output-dir`로 명시
- 뷰 출력 기본값: `~/Desktop/multiview_views` / 기존 결과와 덮어쓰기 주의

## 좌표계와 주요 설정

- ROS optical: $+X$ 오른쪽 / $+Y$ 아래 / $+Z$ 전방
- quaternion: Isaac Lab `wxyz` → SciPy `xyzw`
- 회전행렬: $R_{wc}$ / 행벡터 배열에서는 전치 사용

```python
points_world = points_camera_ros @ rotation_world_camera.T + camera_position_world
```

| 항목 | 기본값·확인값 |
|---|---|
| 해상도 | 640×480 |
| focal length / clipping range | `8.0` / 0.02–5.0m |
| 유효 depth 범위 | 0.05–2.0m / `--min-depth`, `--max-depth` |
| settle steps | 120 / `--settle-steps` |
| voxel 크기 | 0.003m / `--voxel-size` |
| 통계적 이상점 제거 | 이웃 30개 / 표준편차 비율 2.0 |
| 저장된 입력의 내부행렬 | $f_x=f_y\approx244.3331$, $c_x=320$, $c_y=240$ |
| 물체 crop 최소·최대 | 물체 위치 기준 `(-0.16, -0.16, -0.145)`–`(0.16, 0.16, 0.16)`m |

- PDF p.20 표기 차이: `focal_length=9`, $c_y=230$ / 실제 입력의 metadata 우선
- crop 변경: `--crop-min`, `--crop-max`
- 물체 영역: 위치 중심의 상자 crop / 의미 기반 분할 아님
- 정합 방식: 알려진 camera pose의 좌표 변환·결합 / ICP·TSDF 최적화 미사용

## 검증 결과

- 검증일: 2026-12-10
- 실행: 등록한 `multiview_fusion.py` + 기존 `static_multicamera` 4뷰
- 결과: 종료 코드 0 / finite XYZ·RGB·crop 범위 확인
- 배포 ZIP: 별도 경로 압축 해제·파일 해시·샘플 융합 확인
- 미검증: 새 PC 전체 설치 / 새 촬영·GPU 렌더링

| 뷰 | 유효 depth 복원 | 뷰별 voxel 처리 후 |
|---|---:|---:|
| `view_000` | 181,066 | 104,092 |
| `view_001` | 169,887 | 89,500 |
| `view_002` | 167,485 | 91,835 |
| `view_003` | 190,325 | 58,277 |

- 최종 장면: 167,664점 / 물체: 12,140점
- 원본 입력: `/home/irl24/Downloads/AILAB-summer-school-2026-main/day2/captures/static_multicamera`
- 배포 입력: `sample_data/` / 원본의 RGB·depth·metadata 사본
- 검증 산출물: Vault `outputs/4view-fusion-check-20261210/`, `outputs/4view-portable-check-20261210/`
- 원본 입력·바탕화면 기존 결과: 보존

## 다른 후보와 구분

- ROS 2 후보: `/home/irl24/ros2_ws/src/isaac_pointcloud_merger/`
- ROS 2 구현: `/point`, `/point1` 2개 입력 → TF `world` 변환 → 결합 / 4뷰 등록 코드와 별개
- 바탕화면 결과: `/home/irl24/Desktop/multiview_views/` / RGB·컬러 depth·PLY
- 융합 원본 입력: depth·metadata 포함 폴더 사용
