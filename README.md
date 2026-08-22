# LG Aimers 9기 — 투구 제구 성공 확률 예측

KBO 투구 데이터를 활용해 투구 직전 시점 정보만으로 제구 성공 확률(`control_success`)을 예측하는 프로젝트입니다.
평가지표는 **Brier Skill Score**이며, 코드 제출(zip) 방식 대회입니다.

- 대회: Aimers 9기 온라인 해커톤 (Phase 2)
- 마감: 2026-09-05
- 목표: Private LB 상위권(대략 1100점대) 진입, 오프라인 해커톤(Phase 3) 진출

---

## 1. 문제 정의

- 각 행 = 투구 1개. 투구 **직전** 시점까지 알 수 있는 정보만으로 제구 성공 확률(0~1)을 예측
- `control_success`: 1=제구 성공, 0=제구 실패 (학습 데이터에만 존재)
- 평가: Brier Skill Score = `max(0, 100000 * (1 - brier / (r*(1-r))))`
- train: 2019~2024 시즌, test: 2025 시즌 → **시간 기반(rolling-origin) CV** 사용, 랜덤 K-fold 아님

## 2. 데이터 설명

원본 데이터는 `data/` 폴더에 위치 (용량 문제로 git 미포함, 별도 공유).

| 파일 | 설명 |
|---|---|
| `train.csv` | 2019~2024 학습 데이터. `control_success`(정답) 포함 |
| `test.csv` | 2025 평가 데이터. 배포본에는 형식 확인용 샘플만 포함, 실제 데이터는 평가 서버에서 교체됨 |
| `sample_submission.csv` | 제출 양식 |
| `trackman_history.csv` | 2019~2024 Trackman 로그. train/test와 1:1 매칭 불가(익명화 ID 체계 다름) — 팀/시즌 단위 집계로만 활용 가능. 현재 미사용 |
| `data_description.md` | 전체 컬럼별 상세 설명서 |

### 확인된 주요 특징 (자세한 근거는 `docs/decision_log.md` 참고)
- 시즌별 제구 성공률이 꾸준히 하락 (2019 0.565 → 2024 0.486)
- `game_type=F`(특별경기, 전체의 약 11%)의 `control_success`와의 관계가 2019~2022(강한 양의 상관)와 2023~2024(약한 음의 상관) 사이에서 부호가 뒤집힘 — regime shift. `game_type=R`(일반경기)만 따로 보면 전 시즌에서 안정적으로 예측 가능
- 개별 피처의 target 선형 상관은 전반적으로 약함(AUC 0.52~0.55 수준) — 조합/조건부 신호가 중요

## 3. 검증(CV) 방법론 — 가장 중요한 부분

이 대회는 **로컬 CV와 실제 LB(리더보드) 점수가 크게 어긋난 경험이 반복**됐습니다. 로컬에서 좋아 보인
변경이 실전에서 전혀 반영 안 되거나(RF: local 876→LB 548), 순위가 완전히 뒤집힌 사례(RF>LGBM 로컬 vs
LGBM>RF 실전)가 있었습니다. 그래서 검증 방식 자체를 여러 번 개선했습니다.

**현재 판단 기준**:
1. `game_type=='R'`(일반경기)과 `'F'`(특별경기)를 분리해서 BSS 계산 — F는 표본이 적고 규칙이 계속
   바뀌어서(regime shift) 예측이 거의 불가능(BSS≈0)한 반면, 이게 전체 평균에 섞이면 R 성능까지
   가려버림(2023 폴드가 항상 0점으로 보였던 이유)
2. 주 지표는 **R 기준, 2022→23·2023→24 같은 1-step transfer(직전 시즌까지 학습→다음 시즌 예측)** —
   "6개 시즌 뭉쳐서 2024 예측" 방식보다 실제 2025 제출 상황과 구조적으로 더 유사하고, 실제로 이 지표가
   RF/LGBM 실전 순위를 정확히 맞힘(반면 옛 지표는 순위가 반대로 나왔음)
3. **로컬 검증에서 쓴 방법론이 실제 제출 스크립트의 정보 제약과 반드시 같아야 함** — 예를 들어
   test.csv는 행끼리 서로 참조 불가라서 "직전 시즌 말 시점에 고정된 값"만 쓸 수 있는데, 로컬 CV에서
   검증 시즌 자신의 이전 행까지 누적해서 계산하면 실전보다 낙관적인 착시가 생김(conditional EB 피처가
   로컬 +80점 → 실전 -109점으로 완전히 반전된 사례, `docs/decision_log.md` 참고)

## 4. 현재 상태 (수시 갱신)

| 항목 | 값 |
|---|---|
| 현재 최고 실전 LB | **772.24** (CatBoost, recency_v2 피처, conditional EB 미포함) |
| 시도했지만 실전에서 역효과였던 것 | conditional EB 피처(로컬은 개선, 실전은 악화 — 원인: 검증 방법론 결함) |
| 미해결 이슈 | `game_type` 포함/제거 딜레마(폴드마다 유불리 갈림, 결론 안 남) |
| 다음 작업 | conditional EB를 "시즌 경계 고정 lookup" 방식으로 재설계 후 재검증 |

세부 실험 히스토리와 결정 근거는 전부 `docs/decision_log.md`에, 수치 요약은 `experiment_log.csv`에
있습니다. **새 실험을 시작하기 전에 두 파일을 먼저 확인하세요** — 이미 시도했다가 기각된 방법들이
많습니다 (예: recency weighting, team_id 범주형화, trend 외삽 보정, 5종 배치 피처, 3-way 조건부 조합 등).

## 5. 레포 구조

```
.
├── data/                        # (git 제외) 원본 csv — 별도 공유
│   └── data_description.md      # 컬럼 설명서 (버전관리 O)
├── features/
│   ├── build_features.py        # 입력: raw df → 출력: row_id 유지 + 피처 추가된 df
│   └── feature_registry.md      # 피처별 정의/의도/채택-기각 기록
├── validation/
│   ├── cv_split.py              # 시즌 기준 rolling-origin / group 기준 split 함수
│   ├── metrics.py               # Brier Skill Score 계산 함수
│   └── run_cv.py                # 표준 CV 실행기 (모델/피처 비교는 항상 이걸로)
├── models/
│   └── train_*.py               # 학습 스크립트들
├── submission/
│   ├── script.py, requirements.txt, build_submit_zip.sh
│   └── build_a/, build_b/       # 최근 A/B 비교 제출용 (모델 파일은 git 제외)
├── notebooks/                    # EDA, 실험용
├── docs/
│   └── decision_log.md          # 모든 실험/결정의 상세 근거 (제일 중요한 문서)
├── experiment_log.csv            # 날짜 / 변경사항 / 로컬CV / LB점수 / 제출여부
├── strategy.md                   # 초기 전략 문서
├── .gitignore
└── README.md
```

## 6. 시작하기

```bash
git clone https://github.com/junhyeokle/LG_Aimers-9
cd LG_Aimers-9
python3 -m venv .venv && source .venv/bin/activate
pip install -r submission/requirements.txt

# data/ 폴더에 대회 배포 데이터를 별도로 복사 (git 미포함)
# train.csv, test.csv, trackman_history.csv, sample_submission.csv, data_description.md
```

모델/피처 비교 실험은 항상 아래처럼 표준 CV 실행기로:

```bash
python -m validation.run_cv --model lgbm
```

## 7. 기본 규칙

- `test.csv`의 각 행은 독립적으로 예측 (다른 행 참조해서 피처 만들지 않기)
- 현재 투구 이후 확정되는 정보(실제 위치/결과/구종 등)는 입력 피처로 사용 금지
- 실제 2025 시즌 관련 외부 정보(뉴스, 결과 등)는 어떤 형태로도 모델링에 사용하지 않음
- 새 피처를 추가/변경하면 `features/feature_registry.md`에도 같이 기록
- 로컬 검증에서 큰 개선이 나와도, 실제 제출 스크립트가 접근 가능한 정보 범위와 다르게 검증한 건 아닌지
  항상 재확인 (섹션 3 참고)

## 8. 실험 로그

`experiment_log.csv` 컬럼: `date, author, description, features_version, model, local_cv_score, lb_score, submitted(Y/N)`

제출하지 않은 실험도 전부 기록. 상세 서술은 `docs/decision_log.md`에 날짜별로 추가(과거 항목은
수정하지 않고 새 섹션을 append).
