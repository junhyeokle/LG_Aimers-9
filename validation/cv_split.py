"""검증(Validation) split 전략 모듈.

담당: (이름)

train.csv는 2019~2024, 실제 평가는 2025 시즌. row_id가 시간순으로 정렬되어
있으므로(TRAIN_0000001부터 순차) 랜덤 K-fold보다 시즌 단위 / 그룹 단위
split을 우선 고려한다.
"""

import pandas as pd


def season_holdout_split(train: pd.DataFrame, val_season: int = 2024):
    """특정 시즌을 validation으로 떼어내는 가장 기본적인 time-split.

    baseline이 사용한 방식과 동일 (2024를 val로).

    Returns:
        (X_train, y_train, X_val, y_val) 대신, 편의상 인덱스 마스크로 반환.
        실제 사용 시 build_features 결과 df에 이 마스크를 적용해서 나눈다.
    """
    is_val = train["season"] == val_season
    return ~is_val, is_val


def group_kfold_split(train: pd.DataFrame, group_col: str = "pitcher_id", n_splits: int = 5):
    """투수/타자 단위로 겹치지 않게 나누는 group split.

    특정 선수가 train/val 양쪽에 다 등장하면, 모델이 일반화된 패턴이 아니라
    선수 개인 특성을 외운 것인지 구분하기 어려워진다. 이를 확인하기 위한
    보조 검증 방법.

    TODO: sklearn.model_selection.GroupKFold 사용해서 구현
    """
    raise NotImplementedError


def rolling_season_split(train: pd.DataFrame):
    """여러 시즌 경계를 순차적으로 validation으로 돌려가며 확인하는 방법.

    예: [2019-2022 학습 -> 2023 검증], [2019-2023 학습 -> 2024 검증]
    시즌 트렌드(제구 성공률 하락)가 안정적으로 반영되는지 확인할 때 유용.

    TODO: 필요하면 구현
    """
    raise NotImplementedError
