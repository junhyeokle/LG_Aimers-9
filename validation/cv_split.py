"""검증(Validation) split 전략 모듈.

담당: (이름)

train.csv는 2019~2024, 실제 평가는 2025 시즌. row_id가 시간순으로 정렬되어
있으므로(TRAIN_0000001부터 순차) 랜덤 K-fold보다 시즌 단위 / 그룹 단위
split을 우선 고려한다.

핵심 원칙: 2025(test)는 "미래" 데이터이므로, 로컬 검증도 항상
"과거로 미래를 예측"하는 형태여야 한다. 무작위 K-fold는 미래 정보가
학습에 섞여 들어가 LB보다 낙관적인 점수를 만든다.
"""

from typing import Iterator, Optional, Sequence

import numpy as np
import pandas as pd


def season_holdout_split(train: pd.DataFrame, val_season: int = 2024):
    """특정 시즌을 validation으로 떼어내는 가장 기본적인 time-split.

    baseline이 사용한 방식과 동일 (2024를 val로).

    Returns:
        (train_mask, val_mask) — 둘 다 bool Series. train.loc[train_mask] 처럼 사용.
    """
    is_val = train["season"] == val_season
    return ~is_val, is_val


def rolling_season_split(
    train: pd.DataFrame,
    val_seasons: Optional[Sequence[int]] = None,
    season_col: str = "season",
) -> Iterator[dict]:
    """여러 시즌 경계를 순차적으로 validation으로 돌려가며 확인하는 rolling-origin split.

    예: val_seasons=[2022, 2023, 2024] 이면
        - fold 1: train = season < 2022, val = season == 2022
        - fold 2: train = season < 2023, val = season == 2023
        - fold 3: train = season < 2024, val = season == 2024

    시즌 트렌드(제구 성공률 하락)가 안정적으로 반영되는지, 그리고 특정 시즌
    분할 하나만 우연히 잘/안 맞는 것은 아닌지 확인할 때 사용한다.
    실제 test는 2025(=train의 마지막 시즌 다음 해)이므로, 이 방식이
    2019~2024 안에서 "다음 시즌 예측" 상황을 여러 번 재현해 준다.

    Args:
        train: season 컬럼을 포함한 학습 데이터프레임.
        val_seasons: validation으로 사용할 시즌 목록. None이면 데이터에 존재하는
            시즌 중 가장 이른 시즌을 제외한 나머지 전부를 사용
            (즉 최소 1개 시즌은 항상 학습에 남겨둠).
        season_col: 시즌 컬럼명.

    Yields:
        dict(label=str, train_mask=pd.Series[bool], val_mask=pd.Series[bool])
    """
    seasons = sorted(train[season_col].unique())
    if val_seasons is None:
        val_seasons = seasons[1:]

    for val_season in val_seasons:
        train_mask = train[season_col] < val_season
        val_mask = train[season_col] == val_season
        if train_mask.sum() == 0 or val_mask.sum() == 0:
            continue
        yield {
            "label": f"train<{val_season} -> val=={val_season}",
            "train_mask": train_mask,
            "val_mask": val_mask,
        }


def group_kfold_split(
    train: pd.DataFrame, group_col: str = "pitcher_id", n_splits: int = 5, random_state: int = 42
) -> Iterator[dict]:
    """투수/타자 단위로 겹치지 않게 나누는 group split.

    특정 선수가 train/val 양쪽에 다 등장하면, asof_* 누적 피처가 이미 그
    선수의 미래 성적 일부를 반영하고 있어 CV 점수가 낙관적으로 나올 수 있다.
    (온라인 대회 규칙 위반은 아니지만, "선수 개인 특성을 외운 것"과
    "일반화된 패턴"을 구분하기 위한 보조 검증 방법.)

    시간 기반 split(rolling_season_split)의 보완용이며 대체가 아니다.
    시즌 정보를 무시하므로 이 방법 단독으로는 사용하지 말 것.

    Yields:
        dict(label=str, train_mask=np.ndarray[bool], val_mask=np.ndarray[bool])
    """
    from sklearn.model_selection import GroupKFold

    groups = train[group_col].to_numpy()
    n = len(train)
    gkf = GroupKFold(n_splits=n_splits)
    # GroupKFold(<=1.0)는 random_state를 받지 않으므로 shuffle 없이 그룹 순서 기반으로 나눈다.
    for i, (train_idx, val_idx) in enumerate(gkf.split(np.zeros(n), groups=groups)):
        train_mask = np.zeros(n, dtype=bool)
        val_mask = np.zeros(n, dtype=bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        yield {
            "label": f"group_fold_{i}",
            "train_mask": train_mask,
            "val_mask": val_mask,
        }
