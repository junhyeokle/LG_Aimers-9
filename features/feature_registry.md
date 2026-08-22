# Feature Registry

`build_features.py`에서 새 피처를 추가/변경할 때마다 여기 기록합니다.
목적: 팀원 4명이 서로 만든 피처의 의도와 leakage 여부를 빠르게 확인하기 위함.

## 기록 형식

| 피처명 | 정의 | 사용 원본 컬럼 | leakage 검토 | 작성자 | 날짜 |
|---|---|---|---|---|---|
| (예시) `count_pressure` | balls_before - strikes_before 기반 압박 지수 | `balls_before`, `strikes_before` | O (투구 직전 정보만 사용) | (이름) | 2026-08-XX |

## 운영 제공 기본 피처 (참고, data_description.md 원문)

이미 제공되는 `asof_*` 피처는 투구 직전 시점까지의 과거 기록으로 사전 계산된
공식 입력 피처입니다. 새로 만들 필요 없이 그대로 사용 가능합니다.

- `asof_pitcher_n`, `asof_pitcher_success_rate`, `asof_pitcher_reverse_rate`,
  `asof_pitcher_middle_rate`, `asof_pitcher_ball_rate`, `asof_pitcher_strike_rate`
- `asof_pitcher_prev{1,3,5}_game_success_rate`, `asof_pitcher_prev{1,3,5}_game_middle_rate`
- `asof_batter_n`, `asof_batter_success_rate`, `asof_batter_middle_rate`
- `asof_pitcher_pitchmix_n`, `asof_pitcher_fastball_rate`,
  `asof_pitcher_breaking_rate`, `asof_pitcher_offspeed_rate`

## 새로 추가한 피처

| 피처명 | 정의 | 사용 원본 컬럼 | leakage 검토 | 작성자 | 날짜 |
|---|---|---|---|---|---|
| `pitcher_recent1_minus_career_success` | 최근 1경기 성공률 - 커리어 통산 성공률 | `asof_pitcher_prev1_game_success_rate`, `asof_pitcher_success_rate` | O (둘 다 공식 asof_* 피처, 같은 행 내 계산, test.csv 다른 행 참조 없음) | claude | 2026-08-22 |
| `pitcher_recent3_minus_career_success` | 최근 3경기 성공률 - 커리어 통산 성공률 | 상동 | O | claude | 2026-08-22 |
| `pitcher_recent5_minus_career_success` | 최근 5경기 성공률 - 커리어 통산 성공률 | 상동 | O | claude | 2026-08-22 |
| `pitcher_recent1_minus_career_middle` | 최근 1경기 가운데/위험코스 비율 - 커리어 통산 비율 | `asof_pitcher_prev1_game_middle_rate`, `asof_pitcher_middle_rate` | O | claude | 2026-08-22 |
| `pitcher_recent3_minus_career_middle` | 최근 3경기 - 커리어 통산 (middle_rate) | 상동 | O | claude | 2026-08-22 |
| `pitcher_recent5_minus_career_middle` | 최근 5경기 - 커리어 통산 (middle_rate) | 상동 | O | claude | 2026-08-22 |
| `pitcher_form_trend_success` | 최근 1경기 성공률 - 최근 5경기 성공률 (최근 폼 추세 방향) | `asof_pitcher_prev1_game_success_rate`, `asof_pitcher_prev5_game_success_rate` | O | claude | 2026-08-22 |
| `pitcher_form_trend_middle` | 최근 1경기 - 최근 5경기 (middle_rate 추세) | 상동 | O | claude | 2026-08-22 |
| `count_pressure` | strikes_before - balls_before | `balls_before`, `strikes_before` | O | claude | 2026-08-22 |
| ~~`is_two_strike`~~ | ~~strikes_before == 2 여부~~ | — | **제거됨(2026-08-22)**: feature importance 하위권(RF/LGBM 둘 다 50위+), balls_before/strikes_before 원본과 정보 중복 확인 | claude | 2026-08-22 |
| ~~`is_full_count`~~ | ~~풀카운트(3B2S) 여부~~ | — | **제거됨(2026-08-22)**: 사유 상동 | claude | 2026-08-22 |
| `same_hand_matchup` | 투수-타자 손 방향 일치 여부 | `pitcher_hand`, `batter_hand` | O | claude | 2026-08-22 |
| `matchup_x_recent_form` | same_hand_matchup × pitcher_recent5_minus_career_success (교호작용) | `pitcher_hand`, `batter_hand`, `asof_pitcher_prev5_game_success_rate`, `asof_pitcher_success_rate` | O (전부 같은 행 내 공식 피처 조합) | claude | 2026-08-22 |
| `pressure_x_recent_form` | count_pressure × pitcher_recent5_minus_career_success (교호작용) | `balls_before`, `strikes_before`, `asof_pitcher_prev5_game_success_rate`, `asof_pitcher_success_rate` | O | claude | 2026-08-22 |

**배경**: recency-vs-career delta 피처는 2023 검증 폴드 진단(`docs/decision_log.md`
"GPT 2차 피드백 검증 완료" 절 참고)에서 확인된 핵심 원인 — `asof_*` 커리어 누적
피처가 리그 하락 추세를 lag 없이 못 따라가는 문제 — 를 직접 겨냥해 추가함. GPT가
제안한 "최근 20/50/100/200구" 커스텀 rolling 피처는 test.csv 다른 행 참조가 필요해
규칙 위반 소지가 있어 배제하고, 이미 공식 제공된 prev1/3/5 피처의 조합으로 대체.

## 시도했으나 build_features.py에 미반영 — Pitcher conditional EB (2026-08-22)

`pitcher_id × {batter_hand, count_pressure 부호, risp(득점권주자), li_bucket}` 조건별
Empirical Bayes 축소 성공률(조건마다 `_rate/_n/_delta/_reliability/_rel_x_delta` 5개씩,
총 20개, `models/train_catboost_final.py`의 변형B에 구현 남아있음).

- 로컬 검증(시즌 자기 자신 내 순차 누적 허용 방식): R 기준 2023+2024 평균 +80.60점 —
  지금까지 로컬 최대 개선
- **실제 LB 제출 검증: -109.28점 (완전히 반전)** — 원인은 로컬 검증 방법론이 실제
  제출 제약(test.csv 행끼리 참조 불가)보다 낙관적인 정보량을 가정했기 때문. 상세
  진단은 `docs/decision_log.md` "실전 제출 검증: CatBoost 제출(EB 유무 A/B)" 절.
- **현재 상태: 미채택.** `build_features.py`에는 반영 안 함. 재시도하려면 "검증 시즌
  이전 데이터로만 만든 lookup을 검증 시즌 전체에 고정 적용"하는 방식으로 로컬 CV를
  다시 설계해서 재검증 필요 — 아직 안 함.
- 3-way 조합(pitcher×batter_hand×count_pressure)도 로컬에서 시도했으나 2-way 대비
  효과 없음(-1.25, 노이즈 수준)으로 기각.
