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

## 로컬 개발 환경 (venv)

anaconda base 환경은 numpy/pandas 버전 충돌로 깨져 있을 수 있으므로,
**base를 직접 고치지 말고 프로젝트 전용 venv를 사용**한다.

```bash
# 최초 1회
python3.10 -m venv .venv          # 시스템에 python3.11이 없으면 3.10 사용
source .venv/bin/activate
pip install --upgrade pip
pip install pandas==2.3.3 joblib==1.5.3 scikit-learn==1.6.1
# scikit-learn은 submission/requirements.txt 기준 1.8.0이 정식이지만
# 1.8.0은 python 3.11+ 에서만 설치 가능. 로컬 3.10 환경에서는 1.6.1로 개발하고,
# 최종 제출 전에는 반드시 평가 서버와 동일한 버전(1.8.0, python 3.11)에서 재검증할 것.

# 이후 작업할 때마다
source .venv/bin/activate
python -m validation.run_cv --group-check
```

- `.venv/`는 git에 커밋하지 않는다 (`.gitignore`에 추가되어 있어야 함).
- 팀원마다 시스템에 설치된 python 버전이 다를 수 있으니, 가능하면 python 3.11로 맞추는 것을 권장 (`pyenv install 3.11` 등). 3.11이 없으면 3.10으로 대체 가능하나 scikit-learn 버전 차이를 감안할 것.

## 제출 전 체크리스트

- [ ] 로컬 CV 점수가 이전 최고 기록보다 개선되었는가
- [ ] `test.csv` 다른 행을 참조하는 코드가 없는가 (행 단위 독립 예측 확인)
- [ ] 로컬에서 245,789행 규모로 추론 시간 측정 → 10분 이내인가
- [ ] `requirements.txt`에 명시된 패키지만 사용했는가
- [ ] `experiment_log.csv`에 기록했는가

## 실험 로그 규칙

`experiment_log.csv` 컬럼: `date, author, description, features_version, model, local_cv_score, lb_score, submitted(Y/N)`

제출하지 않은 실험도 전부 기록 (나중에 "이거 해봤었나?" 방지 목적).
