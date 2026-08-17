# 협업 워크플로우

## 역할 분담

| 역할 | 담당 | 주요 산출물 |
|---|---|---|
| 피처 엔지니어링 | (이름) | `features/build_features.py` |
| 검증(Validation) 전략 | (이름) | `validation/cv_split.py`, `validation/metrics.py` |
| 모델링 | (이름) | `models/train_*.py`, 학습된 모델(pkl) |
| 파이프라인/제출 관리 | (이름) | `submission/script.py`, 제출 zip 패키징 |

역할은 독립적/병렬로 진행 가능. 최종 제출 시점에만 서로의 결과물을 소비하는 의존이 생김
(모델링은 피처 담당의 최신 `build_features()`를, 파이프라인은 모델링 담당의 최신 pkl을 사용).

## 브랜치 전략

- `main`: 항상 "현재 제출 가능한 최고 버전" 상태 유지
- 작업은 `feature-`, `model-`, `cv-` prefix 브랜치에서 진행 후 매일 저녁 병합
- 예: `feature-momentum`, `model-lgbm-v2`, `cv-groupkfold`

## 하루 사이클 (예시)

1. **아침 스탠드업 (15분)**: 어제 진행 상황 공유, 오늘 각자 할 일 확인, 오늘 제출 슬롯(하루 5회) 우선순위 합의
2. **낮 (각자 작업)**: 브랜치 분리해서 병렬 작업. 피처 담당이 push하면 모델링 담당은 바로 최신 `build_features()` import해서 실험
3. **저녁 (병합 + 제출 결정)**: 검증 담당이 오늘 나온 후보들을 동일 기준으로 재검증 → 로컬 CV 기준 최고 조합만 파이프라인 담당이 통합 → zip 패키징 → 제출

## 제출 전 체크리스트

- [ ] 로컬 CV 점수가 이전 최고 기록보다 개선되었는가
- [ ] `test.csv` 다른 행을 참조하는 코드가 없는가 (행 단위 독립 예측 확인)
- [ ] 로컬에서 245,789행 규모로 추론 시간 측정 → 10분 이내인가
- [ ] `requirements.txt`에 명시된 패키지만 사용했는가
- [ ] `experiment_log.csv`에 기록했는가

## 실험 로그 규칙

`experiment_log.csv` 컬럼: `date, author, description, features_version, model, local_cv_score, lb_score, submitted(Y/N)`

제출하지 않은 실험도 전부 기록 (나중에 "이거 해봤었나?" 방지 목적).
