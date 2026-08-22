"""평가지표 계산 모듈.

담당: (이름)

대회 공식 평가지표: Brier Skill Score.
baseline 노트북의 계산 로직을 그대로 함수화. 모든 팀원이 동일한 함수로
검증 점수를 계산해야 서로 비교 가능하다.
"""

import numpy as np
import pandas as pd


def brier_score(y_true, y_pred) -> float:
    """예측 확률과 실제값(0/1) 차이의 제곱 평균."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(((y_pred - y_true) ** 2).mean())


def brier_skill_score(y_true, y_pred) -> dict:
    """Brier Skill Score 계산.

    baseline_brier = r(1-r) : 상수(base rate) 예측의 Brier 점수.
    score = max(0, 100000 * (1 - brier / baseline_brier))

    Args:
        y_true: 실제 control_success (0/1) 배열 또는 Series
        y_pred: 예측 확률 배열

    Returns:
        dict(brier, baseline_brier, score)
    """
    y_true = pd.Series(y_true)
    r = y_true.mean()
    brier = brier_score(y_true, y_pred)
    baseline_brier = r * (1 - r)
    score = max(0.0, 100000 * (1 - brier / baseline_brier))
    return {
        "brier": brier,
        "baseline_brier": baseline_brier,
        "score": score,
    }
