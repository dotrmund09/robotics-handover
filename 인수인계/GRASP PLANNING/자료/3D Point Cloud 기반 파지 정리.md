# 3D Point Cloud 기반 파지 정리

상위: [안내사항](../00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md)

## 처리 흐름

- RGB-D 취득 → SAM3 대상 마스크
- Depth → 3D 점군
- Contact-GraspNet → 파지 후보
- 대상 필터·충돌 검사 → 로봇 좌표 변환
- Pregrasp → Grasp → Close → Lift → Place

## PDF 읽는 순서

| 페이지 | 핵심 | 코드 |
|---|---|---|
| 79–84 | 모델·데이터셋·파지 개념 | — |
| 85–93 | 점군·파지 추론·후처리 | 4.3 |
| 94–103 | 접근·집기·리프트 | 4.4 |
| 104–116 | 놓기·반복·리셋 | 4.5 |

- [PDF 바로가기](2026%EC%97%AC%EB%A6%84%ED%95%99%EA%B5%90_Day2_3%2C%204%EA%B5%90%EC%8B%9C%20%28watermark%29.pdf#page=79)

## 핵심 확인

- 모델 입력: 관측 점군 — 사전 CAD 정합 방식과 구분
- RGB·depth·마스크: 해상도·픽셀 정렬 일치
- 점군·마스크: 동일한 `depth > 0` 조건 적용
- 좌표: Camera → World → Robot base
- 쿼터니언: SciPy `xyzw` → Isaac Lab `wxyz`
- 실습 offset: 접근 방향 +0.03 m / pregrasp −0.10 m
- 충돌 검사: 그리퍼 주변 점군 기준, 팔 전체 경로 계획은 별도
- 구현·실행: [GRASP PLANNING 코드 및 실행 가이드](../%EC%BD%94%EB%93%9C/GRASP%20PLANNING%20%EC%BD%94%EB%93%9C%20%EB%B0%8F%20%EC%8B%A4%ED%96%89%20%EA%B0%80%EC%9D%B4%EB%93%9C.md)

