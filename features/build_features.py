"""피처 엔지니어링 모듈.

담당: (이름)

규칙 (data_description.md 기준):
- test.csv 의 다른 행을 참조해서 피처를 만들면 안 됨 (row 단위 독립 처리)
- 현재 투구 이후 확정되는 정보(실제 위치/결과/구종 등)는 사용 금지
- trackman_history.csv 는 train/test 와 1:1 join 불가. 팀/시즌 단위 집계만 가능
- 새 피처를 추가/변경하면 feature_registry.md 에도 같이 기록할 것
"""

import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """원본 df에 파생 피처를 추가해서 반환한다.

    Args:
        df: row_id 컬럼을 포함한 원본 데이터프레임.
            train.csv 기준이면 control_success 도 포함될 수 있음.
            test.csv 기준이면 control_success 없음.

    Returns:
        row_id는 그대로 유지하고, 새 피처 컬럼이 추가된 데이터프레임.
        컬럼 순서/개수가 train/test 양쪽에서 항상 동일해야 함
        (평가 서버 추론 시 컬럼 불일치로 실패하지 않도록).

    주의:
        - 이 함수 안에서 df 전체를 groupby 하거나 통계를 낼 때,
          그 통계가 "행 자기 자신 이전 시점"만 반영하는지 반드시 확인할 것.
        - test.csv에 대해 호출할 때 다른 행의 정보를 참조하면 실격 사유.
    """
    out = df.copy()

    # --- Recency vs career delta ---------------------------------------
    # 2023 검증 폴드 진단(decision_log.md 참고)에서 확인된 핵심 원인: asof_* 커리어
    # 누적 피처가 리그 전체 하락 추세(regime shift)를 항상 늦게 따라감. 이미 공식
    # 제공된 prev1/3/5 게임 피처(최근 폼)와 커리어 통산 피처의 "차이"를 만들면,
    # test.csv 다른 행을 참조하지 않고도(같은 행 안의 컬럼 조합) 모델에게 "이 투수가
    # 최근에 평소보다 잘/못 하고 있다"는 정보를 안전하게 줄 수 있다.
    out["pitcher_recent1_minus_career_success"] = (
        out["asof_pitcher_prev1_game_success_rate"] - out["asof_pitcher_success_rate"]
    )
    out["pitcher_recent3_minus_career_success"] = (
        out["asof_pitcher_prev3_game_success_rate"] - out["asof_pitcher_success_rate"]
    )
    out["pitcher_recent5_minus_career_success"] = (
        out["asof_pitcher_prev5_game_success_rate"] - out["asof_pitcher_success_rate"]
    )
    out["pitcher_recent1_minus_career_middle"] = (
        out["asof_pitcher_prev1_game_middle_rate"] - out["asof_pitcher_middle_rate"]
    )
    out["pitcher_recent3_minus_career_middle"] = (
        out["asof_pitcher_prev3_game_middle_rate"] - out["asof_pitcher_middle_rate"]
    )
    out["pitcher_recent5_minus_career_middle"] = (
        out["asof_pitcher_prev5_game_middle_rate"] - out["asof_pitcher_middle_rate"]
    )
    # 최근 폼 자체의 추세 방향 (더 최근일수록 좋아지는지/나빠지는지)
    out["pitcher_form_trend_success"] = (
        out["asof_pitcher_prev1_game_success_rate"] - out["asof_pitcher_prev5_game_success_rate"]
    )
    out["pitcher_form_trend_middle"] = (
        out["asof_pitcher_prev1_game_middle_rate"] - out["asof_pitcher_prev5_game_middle_rate"]
    )

    # --- 카운트 압박 지수 -------------------------------------------------
    # is_two_strike/is_full_count는 feature importance 체크 결과 balls_before/
    # strikes_before 원본과 정보가 중복되어(두 모델 다 하위권) 제거함 (feature_registry.md
    # 참고). count_pressure는 LightGBM 기준 어느 정도 쓰이고 있어 유지.
    out["count_pressure"] = out["strikes_before"] - out["balls_before"]

    # --- 투타 손 매치업 ---------------------------------------------------
    out["same_hand_matchup"] = (out["pitcher_hand"] == out["batter_hand"]).astype(int)

    # --- 교호작용: 매치업 x 최근 폼 ----------------------------------------
    # feature importance 체크 결과 same_hand_matchup(LightGBM 9.5위)과
    # pitcher_recent5_minus_career_success(RF 13위)가 둘 다 개별적으로 잘 쓰이고
    # 있어서, 두 신호를 조합하면("불리한 매치업에서 최근 폼이 나쁜 투수는 특히 위험") 더
    # 강한 신호가 될 수 있는지 확인.
    out["matchup_x_recent_form"] = out["same_hand_matchup"] * out["pitcher_recent5_minus_career_success"]

    # --- 교호작용: 카운트 압박 x 최근 폼 -----------------------------------
    # "최근 폼이 나쁜 투수가 압박 상황(2스트라이크 등)에서 더 흔들리는지" 확인.
    out["pressure_x_recent_form"] = out["count_pressure"] * out["pitcher_recent5_minus_career_success"]

    return out


def get_feature_columns(df: pd.DataFrame, exclude=("row_id", "control_success")) -> list:
    """모델 입력으로 쓸 컬럼 목록 반환 (id/target 제외)."""
    return [c for c in df.columns if c not in exclude]
