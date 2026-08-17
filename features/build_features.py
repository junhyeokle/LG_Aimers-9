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

    # TODO: 파생 피처 추가
    # 예시 후보:
    # - 카운트 압박 지수 (balls_before, strikes_before 조합)
    # - 투타 손 매치업 (pitcher_hand, batter_hand 교차 피처)
    # - asof_pitcher_prev1/3/5_game_success_rate 간 momentum(변화량)
    # - trackman_history 기반 팀/시즌 단위 집계 피처 (join key 없음 주의)

    return out


def get_feature_columns(df: pd.DataFrame, exclude=("row_id", "control_success")) -> list:
    """모델 입력으로 쓸 컬럼 목록 반환 (id/target 제외)."""
    return [c for c in df.columns if c not in exclude]
