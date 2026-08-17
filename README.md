# LG Aimers 9기 — 투구 제구 성공 확률 예측

KBO 투구 데이터를 활용해 투구 직전 시점 정보만으로 제구 성공 확률(`control_success`)을 예측하는 프로젝트입니다.
평가지표는 **Brier Skill Score**이며, 코드 제출(zip) 방식 대회입니다.

- 대회: Aimers 9기 온라인 해커톤 (Phase 2)
- 마감: 2026-09-05
- 팀원: (이름 4명 기입)

---

## 1. 문제 정의

- 각 행 = 투구 1개. 투구 **직전** 시점까지 알 수 있는 정보만으로 제구 성공 확률(0~1)을 예측
- `control_success`: 1=제구 성공, 0=제구 실패 (학습 데이터에만 존재)
- 제구 실패 조건 3가지: ① 존 가운데 부근 ② 존에서 크게 벗어남 ③ 포수 요구 방향과 반대
- 평가: Brier Skill Score = `max(0, 100000 * (1 - brier / (r*(1-r))))`

## 2. 데이터 설명

원본 데이터는 `data/` 폴더에 위치 (용량 문제로 git 미포함, 별도 공유).

| 파일 | 크기 | 설명 |
|---|---|---|
| `train.csv` | 1,475,092행 × 49컬럼 | 2019~2024 학습 데이터. `control_success`(정답) 포함 |
| `test.csv` | 245,789행 × 48컬럼 | 2025 평가 데이터. 배포본에는 형식 확인용 5행 샘플만 포함, 실제 데이터는 평가 서버에서 동일 경로로 교체됨 |
| `sample_submission.csv` | 2컬럼 (`row_id`, `control_success`) | 제출 양식. 배포본은 5행 샘플 |
| `trackman_history.csv` | 1,793,078행 × 30컬럼 | 2019~2024 Trackman 과거 로그(투구 구속/무브먼트 등). train/test와 1:1 매칭 불가 — 익명화 ID 체계가 다름(`pitcher_id` ≠ `pitcher_trackman_id`), 팀 코드도 문자열(`KIW_HER` 등 26종)로 다름. 팀/시즌 단위 집계 피처 용도 |
| `data_description.md` | - | 전체 컬럼별 상세 설명서 (필독) |
| `baseline_submit.zip` | - | 베이스라인 코드 참고용 (`model/rf.pkl`, `script.py`, `requirements.txt`) |

### train.csv 컬럼 그룹 (자세한 건 `data_description.md` 참고)
- 기본 식별자/경기 정보: `row_id`, `season`, `game_month`, `game_dayofweek`, `inning`, `top_bottom`, `game_type`
- 카운트/점수 상황: `balls_before`, `strikes_before`, `outs_before`, `run_*_before`, `score_diff_*`
- 주자/상황 중요도: `runner_on_*`, `base_state`, `home_win_expectancy`, `away_win_expectancy`, `li`
- 선수/팀 정보: `pitcher_id`, `batter_id`, `pitcher_hand`, `batter_hand`, `pitcher_team_id`, `batter_team_id`
- 투구 직전 기준 과거 이력(`asof_*`): 투수/타자의 누적·최근 경기 성공률, 구종 비율 등 — 운영진이 사전 계산해 제공하는 공식 피처

### 확인된 주요 특징
- 시즌별 제구 성공률이 꾸준히 하락: 2019 0.565 → 2024 0.486
- `asof_pitcher_n == 0`(투수 첫 투구) 행이 792개 = 전체 투수 수와 일치 → cold-start는 투수당 1회만 발생
- 개별 피처의 target 선형 상관은 전반적으로 약함 → 조합/비선형 신호가 중요할 가능성

## 3. 레포 구조

```
.
├── data/                        # (git 제외) 원본 csv — 별도 공유
│   └── data_description.md      # 컬럼 설명서 (버전관리 O)
├── features/
│   ├── build_features.py        # 입력: raw df → 출력: row_id 유지 + 피처 추가된 df
│   └── feature_registry.md      # 피처별 정의/의도 기록
├── validation/
│   ├── cv_split.py              # 시즌 기준 / group 기준 split 함수
│   └── metrics.py               # Brier Skill Score 계산 함수
├── models/
│   ├── train_baseline_rf.py     # baseline 재현용
│   ├── train_lgbm.py
│   └── saved/                   # 학습된 pkl (git 제외)
├── submission/
│   ├── script.py                 # 최종 추론 스크립트 (평가 서버 실행 코드)
│   ├── requirements.txt
│   └── build_submit_zip.sh
├── notebooks/                    # EDA, 실험용
├── docs/
│   └── workflow.md               # 협업 워크플로우 문서
├── experiment_log.csv            # 날짜 / 변경사항 / 담당자 / 로컬CV / LB점수
├── .gitignore
└── README.md
```

## 4. 시작하기

```bash
git clone <repo-url>
cd <repo>
pip install -r submission/requirements.txt

# data/ 폴더에 대회 배포 데이터를 별도로 복사 (git 미포함)
# train.csv, test.csv, trackman_history.csv, sample_submission.csv, data_description.md
```

## 5. 기본 규칙 (최소한, 상세 규칙은 추후 추가 예정)

- `test.csv`의 각 행은 독립적으로 예측 (다른 행 참조해서 피처 만들지 않기)
- 현재 투구 이후 확정되는 정보(실제 위치/결과/구종 등)는 입력 피처로 사용 금지
- 추론 시간 245,789건 기준 10분 이내 (오프라인 환경 실행)

> 상세 규칙(대회 공식 금지 사항, 제출 zip 구성 규격 등)은 추후 `docs/rules.md`로 별도 정리 예정.

## 6. 팀 역할 분담

| 역할 | 담당 | 주요 산출물 |
|---|---|---|
| 피처 엔지니어링 | (이름) | `features/build_features.py` |
| 검증(Validation) 전략 | (이름) | `validation/cv_split.py`, `validation/metrics.py` |
| 모델링 | (이름) | `models/train_*.py`, 학습된 모델(pkl) |
| 파이프라인/제출 관리 | (이름) | `submission/script.py`, 제출 zip 패키징 |

## 7. 브랜치 전략

- `main`: 항상 "현재 제출 가능한 최고 버전" 상태 유지
- 작업은 `feature/`, `model/`, `cv/` prefix 브랜치에서 진행 후 매일 저녁 병합
- 예: `feature-momentum`, `model-lgbm-v2`, `cv-groupkfold`

## 8. 실험 로그

`experiment_log.csv` 컬럼: `date, author, description, features_version, model, local_cv_score, lb_score, submitted(Y/N)`

제출하지 않은 실험도 전부 기록.
