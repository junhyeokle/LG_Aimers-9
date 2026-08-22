"""[제출2] CatBoost 변형B — recency_v2 + 2-way conditional EB(4단계), 추론 스크립트.

submit2.zip
├── model/
│   ├── model_b.cbm
│   ├── lookup_pb_hand.csv
│   ├── lookup_pb_pressure.csv
│   ├── lookup_pb_risp.csv
│   ├── lookup_pb_li.csv
│   └── meta.json
├── script.py
└── requirements.txt

conditional EB는 train.csv 전체 기준으로 미리 만든 lookup 테이블(투수×조건값 -> n, rate)을
test.csv 각 행의 pitcher_id/조건값으로 병합해서 계산한다. test.csv 행끼리는 서로 참조하지
않음 (lookup은 train.csv에서만 만들어짐, 각 test 행은 자기 pitcher_id/조건값으로만 조회).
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


def add_conditional_eb_test(df, cond_col, name, lookup, k):
    """lookup(train 전체 기준 n/rate)을 pitcher_id+조건값으로 병합해 EB 피처 계산.

    lookup에 없는(train에서 못 본) 조합은 n=0 -> reliability=0 -> overall로 수렴.
    """
    left = df[["pitcher_id", cond_col, "asof_pitcher_success_rate"]].copy()
    right = lookup.copy()
    left[cond_col] = left[cond_col].astype(str)
    right[cond_col] = right[cond_col].astype(str)
    merged = left.merge(right, on=["pitcher_id", cond_col], how="left")
    n = merged["n"].fillna(0.0).to_numpy()
    rate = merged["rate"].fillna(0.0).to_numpy()
    overall = merged["asof_pitcher_success_rate"].to_numpy()
    w = n / (n + k)
    shrunk = w * rate + (1 - w) * overall
    delta = shrunk - overall
    reliability = w
    df[f"{name}_rate"] = shrunk
    df[f"{name}_n"] = n
    df[f"{name}_delta"] = delta
    df[f"{name}_reliability"] = reliability
    df[f"{name}_rel_x_delta"] = reliability * delta
    return df


def apply_preprocess(df, feature_order, cat_cols):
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

    print("Load model & meta & lookup tables...")
    with open(os.path.join(MODEL_DIR, "meta.json")) as f:
        meta = json.load(f)
    model = CatBoostClassifier()
    model.load_model(os.path.join(MODEL_DIR, "model_b.cbm"))

    cond_defs = meta["cond_defs"]  # [[cond_col, name], ...]
    lookups = {}
    for cond_col, name in cond_defs:
        lookups[name] = pd.read_csv(os.path.join(MODEL_DIR, f"lookup_{name}.csv"))
    print(f" OK. n_features={len(meta['feature_order_b'])}")

    print("Load test data...")
    test = load_test(TEST_PATH)
    sub = load_sample_submission(SAMPLE_SUB_PATH)
    print(f" test={len(test)}  submission={len(sub)}")

    print("Build features...")
    ids = test[ID_COL].tolist()
    feats = build_features(test)

    feats["count_pressure_bucket"] = np.sign(feats["count_pressure"]).astype(str)
    feats["risp"] = ((feats["runner_on_2b"] == 1) | (feats["runner_on_3b"] == 1)).astype(int)
    feats["li_bucket"] = (feats["li"] > meta["li_median"]).astype(int)

    for cond_col, name in cond_defs:
        feats = add_conditional_eb_test(feats, cond_col, name, lookups[name], meta["K"])

    X = apply_preprocess(feats, meta["feature_order_b"], meta["cat_cols"])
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
