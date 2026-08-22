"""[제출1] CatBoost 변형A — recency_v2 피처만 (conditional EB 없음), 추론 스크립트.

submit1.zip
├── model/
│   ├── model_a.cbm
│   └── meta.json
├── script.py
└── requirements.txt
"""
import json
import os

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

ID_COL = "row_id"
TARGET_COL = "control_success"


def load_test(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    if ID_COL not in df.columns:
        raise ValueError(f"test 데이터에 {ID_COL} 컬럼이 없음: {list(df.columns)[:5]}")
    return df


def load_sample_submission(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    if list(df.columns[:2]) != [ID_COL, TARGET_COL]:
        raise ValueError(
            f"sample_submission 컬럼이 ({ID_COL}, {TARGET_COL})이 아님: {list(df.columns)}")
    return df


# =======================
# 학습 때 사용한 피처 엔지니어링 (features/build_features.py 와 동일해야 함)
# =======================

def build_features(df):
    out = df.copy()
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
    out["pitcher_form_trend_success"] = (
        out["asof_pitcher_prev1_game_success_rate"] - out["asof_pitcher_prev5_game_success_rate"]
    )
    out["pitcher_form_trend_middle"] = (
        out["asof_pitcher_prev1_game_middle_rate"] - out["asof_pitcher_prev5_game_middle_rate"]
    )
    out["count_pressure"] = out["strikes_before"] - out["balls_before"]
    out["same_hand_matchup"] = (out["pitcher_hand"] == out["batter_hand"]).astype(int)
    out["matchup_x_recent_form"] = out["same_hand_matchup"] * out["pitcher_recent5_minus_career_success"]
    out["pressure_x_recent_form"] = out["count_pressure"] * out["pitcher_recent5_minus_career_success"]
    return out


def apply_preprocess(df, feature_order, cat_cols):
    """CatBoost는 결측치를 자체 처리하므로 별도 대치 없이, 범주형만 문자열로 캐스팅."""
    out = df.copy()
    for c in cat_cols:
        out[c] = out[c].astype(str)
    return out[feature_order]


def merge_predictions(sub, ids, preds):
    pred_map = dict(zip(ids, preds))
    values, n_missing = [], 0
    for rid, cur in zip(sub[ID_COL], sub[TARGET_COL]):
        p = pred_map.get(rid)
        if p is None:
            n_missing += 1
            values.append(cur)
        else:
            values.append(p)
    if n_missing:
        print(f" 경고: 예측이 없어 placeholder를 유지한 row_id {n_missing}건")
    sub[TARGET_COL] = values
    return sub


def save_submission(path, sub):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sub.to_csv(path, index=False, encoding="utf-8")


def main():
    TEST_DIR = "./data"
    MODEL_DIR = "./model"
    OUT_DIR = "./output"
    TEST_PATH = os.path.join(TEST_DIR, "test.csv")
    SAMPLE_SUB_PATH = os.path.join(TEST_DIR, "sample_submission.csv")
    OUT_PATH = os.path.join(OUT_DIR, "submission.csv")

    print("Load model...")
    with open(os.path.join(MODEL_DIR, "meta.json")) as f:
        meta = json.load(f)
    model = CatBoostClassifier()
    model.load_model(os.path.join(MODEL_DIR, "model_a.cbm"))
    print(f" OK. n_features={len(meta['feature_order_a'])}")

    print("Load test data...")
    test = load_test(TEST_PATH)
    sub = load_sample_submission(SAMPLE_SUB_PATH)
    print(f" test={len(test)}  submission={len(sub)}")

    print("Build features...")
    ids = test[ID_COL].tolist()
    feats = build_features(test)
    X = apply_preprocess(feats, meta["feature_order_a"], meta["cat_cols"])
    print(f" features={X.shape[1]}")

    print("Inference model...")
    preds = model.predict_proba(X)[:, 1] if len(X) else []
    print(f" preds={len(preds)}")

    print("Build submission...")
    sub = merge_predictions(sub, ids, preds)
    save_submission(OUT_PATH, sub)
    print(f"Saved: {OUT_PATH} (rows={len(sub)})")


if __name__ == "__main__":
    main()
