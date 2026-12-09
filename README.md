# Robotics 인수인계 자료

- 대상: 로봇 비전·파지 계획·매니퓰레이터 학습 자료

## 다운로드

```bash
git clone https://github.com/dotrmund09/robotics-handover.git
cd robotics-handover
```

- 업데이트: 저장소 폴더에서 `git pull`
- 전체 ZIP: [다운로드](https://github.com/dotrmund09/robotics-handover/archive/refs/heads/main.zip)
- 4뷰 코드·샘플 ZIP: [다운로드](https://raw.githubusercontent.com/dotrmund09/robotics-handover/main/%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84/Isaac%20Sim%20study/1%EC%A3%BC%EC%B0%A8%20COMPUTER%20VISION/%EC%BD%94%EB%93%9C/4view_pointcloud_fusion.zip)

## 프로젝트별 시작점

- 기본 위치: 각 프로젝트 최상위 `00 안내사항.md`
- 통합 항목: 목적 → 준비 → 읽을 자료 → 설치 및 다운로드 → 실행 방법 → 확인 사항

| 프로젝트 | 시작점 | 상태 |
|---|---|---|
| GRASP PLANNING | [안내·설치·다운로드](%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84/GRASP%20PLANNING/00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md) | 안내 등록 / 검증 상태는 본문 확인 |
| Isaac Sim study / 1주차 COMPUTER VISION | [안내·설치·다운로드](%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84/Isaac%20Sim%20study/1%EC%A3%BC%EC%B0%A8%20COMPUTER%20VISION/00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md) | 안내 등록 / 검증 상태는 본문 확인 |
| Isaac Sim study / 2주차 Model-based Control | [안내·설치·다운로드](%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84/Isaac%20Sim%20study/2%EC%A3%BC%EC%B0%A8%20Model-based%20Control/00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md) | 작성 예정 |
| Isaac Sim study / 3주차 Learning-based Control | [안내·설치·다운로드](%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84/Isaac%20Sim%20study/3%EC%A3%BC%EC%B0%A8%20Learning-based%20Control/00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md) | 작성 예정 |
| MANIPULATOR / Open Manipulator | [안내·설치·다운로드](%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84/MANIPULATOR/Open%20Manipulator/00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md) | 작성 예정 |
| MANIPULATOR / 두산로보틱스 A0509 | [안내·설치·다운로드](%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84/MANIPULATOR/%EB%91%90%EC%82%B0%EB%A1%9C%EB%B3%B4%ED%8B%B1%EC%8A%A4%20A0509/00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md) | 작성 예정 |
| MANIPULATOR / 두산로보틱스 A0509 / Hand-eye Calibration | [안내·설치·다운로드](%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84/MANIPULATOR/%EB%91%90%EC%82%B0%EB%A1%9C%EB%B3%B4%ED%8B%B1%EC%8A%A4%20A0509/Hand-eye%20Calibration/00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md) | 작성 예정 |

## 새 프로젝트 인수인계

1. [작성 기준·등록 절차](%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84/%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84%20%EC%95%88%EB%82%B4.md) 확인
2. [프로젝트 안내사항 템플릿](%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84/%EA%B3%B5%ED%86%B5/%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD%20%ED%85%9C%ED%94%8C%EB%A6%BF.md) 복사 → 프로젝트 최상위 `00 안내사항.md` 작성
3. `코드/`, `자료/`에 원본·패키지 목록·작은 샘플 추가
4. 설치·다운로드·실행·검증 상태 기록
5. 공개용 사본 갱신 → commit·push / 이 목록에 프로젝트 자동 추가

- 공통 환경: [Isaac Sim 및 Isaac Lab 설치](%EC%9D%B8%EC%88%98%EC%9D%B8%EA%B3%84/%EA%B3%B5%ED%86%B5/Isaac%20Sim%20%EB%B0%8F%20Isaac%20Lab%20%EC%84%A4%EC%B9%98.md)

## 수록 범위

- 원본 Vault의 `인수인계/` 전체 / PDF·코드·샘플·배포 ZIP 포함
- Markdown: GitHub 링크 변환·공통 설치 임베드 펼침
- GRASP PLANNING 외부 코드: 확인된 공개 원본 저장소의 파일로 연결
- 폴더 밖 스터디 참고 노트: `별도 Vault 참고 노트` 표시
- 미작성 프로젝트: `작성 예정` 유지 / 확인하지 않은 실행 결과는 추가하지 않음
- 전체 파일·출처 해시: [PUBLISH_MANIFEST.json](PUBLISH_MANIFEST.json)
