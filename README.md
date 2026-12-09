# Robotics 인수인계 자료

로봇 비전, 파지 계획, 매니퓰레이터 학습을 위한 인수인계 문서·코드·PDF·실습 샘플입니다.

## 다운로드

```bash
git clone https://github.com/dotrmund09/robotics-handover.git
cd robotics-handover
```

이후 업데이트는 저장소 폴더에서 `git pull`로 받습니다. Git을 사용하지 않으면 [전체 자료 ZIP 다운로드](https://github.com/dotrmund09/robotics-handover/archive/refs/heads/main.zip)를 이용하세요.

## 주제별 시작점

| 주제 | 안내 |
|---|---|
| 전체 인수인계 | [인수인계 안내](인수인계/인수인계%20안내.md) |
| 4뷰 RGB-D 촬영·Point Cloud Fusion | [새 PC 설치 및 다운로드](인수인계/Isaac%20Sim%20study/1주차%20COMPUTER%20VISION/코드/4뷰%20Point%20Cloud%20Fusion%20새%20PC%20설치%20및%20다운로드.md) · [실행 가이드](인수인계/Isaac%20Sim%20study/1주차%20COMPUTER%20VISION/코드/4뷰%20Point%20Cloud%20Fusion%20실행%20가이드.md) |
| GRASP PLANNING | [설치 및 다운로드](인수인계/GRASP%20PLANNING/코드/새%20PC%20설치%20및%20다운로드.md) · [코드 및 실행 가이드](인수인계/GRASP%20PLANNING/코드/GRASP%20PLANNING%20코드%20및%20실행%20가이드.md) |
| Model-based Control | [2주차 안내](인수인계/Isaac%20Sim%20study/2주차%20Model-based%20Control/00%20안내사항.md) |
| Learning-based Control | [3주차 안내](인수인계/Isaac%20Sim%20study/3주차%20Learning-based%20Control/00%20안내사항.md) |
| Open Manipulator | [안내](인수인계/MANIPULATOR/Open%20Manipulator/00%20안내사항.md) |
| 두산로보틱스 A0509 | [안내](인수인계/MANIPULATOR/두산로보틱스%20A0509/00%20안내사항.md) · [Hand-eye Calibration](인수인계/MANIPULATOR/두산로보틱스%20A0509/Hand-eye%20Calibration/00%20안내사항.md) |

## 4뷰 실습만 빠르게 받기

[코드·샘플 배포 ZIP 다운로드](https://raw.githubusercontent.com/dotrmund09/robotics-handover/main/%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84/Isaac%20Sim%20study/1%EC%A3%BC%EC%B0%A8%20COMPUTER%20VISION/%EC%BD%94%EB%93%9C/4view_pointcloud_fusion.zip)

ZIP에는 Python 코드, 고정된 패키지 목록, 4뷰 RGB/depth/metadata, 독립 설치 안내와 파일 해시가 있습니다. 샘플 융합은 기존 PC에서 실행 검증했습니다. 새 GPU 촬영과 새 PC의 전체 설치는 추가 실행 확인이 필요합니다.

## 수록 범위

- 원본 Vault의 `인수인계/` 아래 모든 파일을 수록했습니다. PDF, 코드, ZIP과 샘플 데이터는 원문 파일입니다.
- Markdown은 GitHub에서 읽을 수 있도록 링크를 변환하고 공통 설치 절차의 임베드를 펼쳤습니다.
- GRASP PLANNING의 폴더 밖 코드 참조는 확인된 [공개 원본 저장소](https://github.com/gist-ailab/AILAB-summer-school-2026)로 연결합니다. 원본 다운로드와 모델 준비 절차는 해당 안내를 따릅니다.
- 인수인계 폴더 밖의 두 스터디 참고 노트는 `별도 Vault 참고 노트`로 표시했습니다. 4뷰 실습의 실행·설치 설명은 이 저장소에 포함되어 있습니다.
- 일부 주차·매니퓰레이터 안내는 원본의 `작성 예정` 상태를 유지합니다.

전체 파일 목록과 출처 해시는 [PUBLISH_MANIFEST.json](PUBLISH_MANIFEST.json)에서 확인할 수 있습니다.
