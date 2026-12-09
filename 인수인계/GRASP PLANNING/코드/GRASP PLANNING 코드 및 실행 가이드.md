# GRASP PLANNING 코드 및 실행 가이드

상위: [안내사항](../00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md)

## 1. 코드 순서

| 단계 | 코드 | 역할 |
|---|---|---|
| 4.1 | [observation](https://github.com/gist-ailab/AILAB-summer-school-2026/blob/bc1c23860ec8db0482c285e614233705d4f04be1/day2/day2_4.1.observation_answer.py) | RGB-D 관측 |
| 4.2 | [detection](https://github.com/gist-ailab/AILAB-summer-school-2026/blob/bc1c23860ec8db0482c285e614233705d4f04be1/day2/day2_4.2.sam3_detection_answer.py) | 대상 마스크 |
| 4.3 | [grasp prediction](https://github.com/gist-ailab/AILAB-summer-school-2026/blob/bc1c23860ec8db0482c285e614233705d4f04be1/day2/day2_4.3.grasp_prediction_answer.py) | 파지 추론·시각화 |
| 4.4 | [pick](https://github.com/gist-ailab/AILAB-summer-school-2026/blob/bc1c23860ec8db0482c285e614233705d4f04be1/day2/day2_4.4.pick_answer.py) | 집기·리프트 |
| 4.5 | [pick/place](https://github.com/gist-ailab/AILAB-summer-school-2026/blob/bc1c23860ec8db0482c285e614233705d4f04be1/day2/day2_4.5.pickplace_object_statemachine_answer.py) | 놓기·반복 |

- `_answer.py`: 완성 코드 / `_practice.py`: 빈칸 실습
- [vision.py](https://github.com/gist-ailab/AILAB-summer-school-2026/blob/bc1c23860ec8db0482c285e614233705d4f04be1/day2/utils/vision.py): 점군 변환
- [inference_cgnet.py](https://github.com/gist-ailab/AILAB-summer-school-2026/blob/bc1c23860ec8db0482c285e614233705d4f04be1/cgnet/inference_cgnet.py): 후보 선택·충돌·좌표 변환
- [IK config](https://github.com/gist-ailab/AILAB-summer-school-2026/blob/bc1c23860ec8db0482c285e614233705d4f04be1/day2/task/lift/config/day2_4_ik_abs_env_cfg.py): 환경·제어
- [상태기계](https://github.com/gist-ailab/AILAB-summer-school-2026/blob/bc1c23860ec8db0482c285e614233705d4f04be1/day2/utils/day2_4_statemachine_answer.py): pick/place 전환
- PDF 90–93쪽 파일명 오기: 실제 4.3 코드 참고

## 2. 준비

- 새 PC 전체 설치: [최상위 안내사항](../00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md#%EC%84%A4%EC%B9%98-%EB%B0%8F-%EB%8B%A4%EC%9A%B4%EB%A1%9C%EB%93%9C)

- 설치 기준: [원본 README](https://github.com/gist-ailab/AILAB-summer-school-2026/blob/bc1c23860ec8db0482c285e614233705d4f04be1/README.md) / [의존성](https://github.com/gist-ailab/AILAB-summer-school-2026/blob/bc1c23860ec8db0482c285e614233705d4f04be1/requirements.txt)
- 실행 위치: `04 스터디/AILAB 2026 여름학교/code/AILAB-summer-school-2026-main/`
- 원본 폴더 구조 유지: 코드·에셋 상대 경로 사용
- 현재 복사본: `data/` 미확인, 모델·에셋 별도 준비

```bash
conda activate isaaclab
export ISAACLAB_PATH="$HOME/IsaacLab"  # 실제 설치 경로
bash setup.sh  # 최초 의존성 설치·데이터 다운로드
```

- 필수 체크포인트:
  - `data/checkpoint/sam3/sam3.1_multiplex.pt`
  - `data/checkpoint/contact_grasp_ckpt/ckpt-iter-60000_gc6d.pth`
- 필수 에셋: `data/assets/` 등 config 참조 파일

## 3. 실행

- Ubuntu Bash / 저장소 루트에서 실행
- 각 프로그램 종료 후 다음 명령 실행

```bash
# 4.1 관측
"$ISAACLAB_PATH/isaaclab.sh" -p day2/day2_4.1.observation_answer.py --enable_cameras
# 4.2 탐지
"$ISAACLAB_PATH/isaaclab.sh" -p day2/day2_4.2.sam3_detection_answer.py --enable_cameras
# 4.3 파지 추론
"$ISAACLAB_PATH/isaaclab.sh" -p day2/day2_4.3.grasp_prediction_answer.py --enable_cameras
# 4.4 집기
"$ISAACLAB_PATH/isaaclab.sh" -p day2/day2_4.4.pick_answer.py --enable_cameras
# 4.5 놓기
"$ISAACLAB_PATH/isaaclab.sh" -p day2/day2_4.5.pickplace_object_statemachine_answer.py --enable_cameras
```

- 입력: 요청 시 영어 물체 설명
- Open3D 창: 닫으면 다음 처리 진행
- 4.3 확인: `data/SAM3_result.png`, 목표 pose 마커
- 4.4 확인: 집기·LIFT 유지
- 4.5 확인: 바구니 놓기·반복

## 4. 확인사항

- 대상 필터 실패: 다른 물체 후보 사용 가능
- 충돌 검사 후 후보 없음: 인덱싱 오류 가능
- 4.3: 관측 자세에서 입력·추론 반복 가능
- 환경 변경: hand-eye offset·축 보정·z 0.5 m 보정 재확인
- 그리퍼: 예측 폭과 별개로 OPEN/CLOSE 명령 사용
- 검증: PDF·코드 대조 완료 / GPU·시뮬레이션 실행 미검증

