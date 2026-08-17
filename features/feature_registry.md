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

(여기에 계속 추가)
