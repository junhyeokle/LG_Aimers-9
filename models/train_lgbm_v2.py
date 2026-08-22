"""[v2] LightGBM — recency_v2 피처셋으로 학습.

`models/train_rf_v2.py`와 동일한 전처리(dict 기반 수동 인코딩/결측 대치, sklearn 복합
객체 pickle 안 함 — 2026-08-22 제출 실패 사례 참고)를 재사용하고, 모델만 LightGBM으로
교체. 범주형을 pandas category dtype으로 넘기지 않고 RF와 동일하게 ordinal 인코딩된
숫자로 넣는다 — LightGBM 고유의 categorical split 이점은 포기하지만, 버전 간 pickle
안정성과 두 모델 간 비교 공정성을 우선함.

로컬 rolling CV 기준 평균 774.06점 (RF의 876.38보다 낮았음 — 그럼에도 실전 LB에서
RF와 다르게 반응하는지 확인하기 위해 별도로 제출해본다, 2026-08-22 decision_log 참고).

이 스크립트는 2019~2024 전체로 학습하여 ./model/lgbm.pkl 로 저장한다
(RF와 동일한 번들 형식: {"model","cat_maps","medians","feature_order","num_cols","cat_cols"}
— submission/script.py 는 모델 종류와 무관하게 이 번들 형식만 보고 동작하므로 수정 불필요,
MODEL_PATH만 model/lgbm.pkl로 바꿔서 별도 zip으로 패키징).
"""

import os
import sys
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features.build_features import build_features, get_feature_columns  # noqa: E402

DATA_DIR = "./data"
ID = "row_id"
TARGET = "control_success"
CAT_COLS = ["top_bottom", "game_type", "base_state"]


def load_train_data():
    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"),
                             encoding="utf-8-sig", nrows=0).columns
    base_features = [c for c in test_cols if c != ID]

    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"),
                         encoding="utf-8-sig", usecols=base_features + [TARGET])
    train = build_features(train)
    features = get_feature_columns(train)
    num_cols = [c for c in features if c not in CAT_COLS]
    print("train:", train.shape, "| 피처:", len(features))
    print("시즌:", train["season"].min(), "~", train["season"].max())
    return train, features, num_cols


def fit_preprocess(df, features, num_cols):
    cat_maps = {c: {v: i for i, v in enumerate(sorted(df[c].dropna().unique()))}
                for c in CAT_COLS}
    medians = {c: float(df[c].median()) for c in num_cols}
    X = transform(df, features, num_cols, cat_maps, medians)
    return X, cat_maps, medians


def transform(df, features, num_cols, cat_maps, medians):
    out = pd.DataFrame(index=df.index)
    for c in CAT_COLS:
        out[c] = df[c].map(cat_maps[c]).fillna(-1).astype(float)
    for c in num_cols:
        out[c] = df[c].fillna(medians[c]).astype(float)
    return out[features].to_numpy(dtype=np.float64)


def build_lgbm():
    return lgb.LGBMClassifier(
        objective="binary", n_estimators=2000, learning_rate=0.03, num_leaves=31,
        min_child_samples=200, reg_alpha=0.1, reg_lambda=0.1, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, n_jobs=-1, random_state=42, verbosity=-1,
    )


def brier_skill_score(y_true, y_pred):
    r = y_true.mean()
    brier = ((y_pred - y_true) ** 2).mean()
    baseline_brier = r * (1 - r)
    score = max(0, 100000 * (1 - brier / baseline_brier))
    return brier, baseline_brier, score


def main():
    train, features, num_cols = load_train_data()

    is_val = train["season"] == 2024
    tr_df, va_df = train.loc[~is_val], train.loc[is_val]
    X_tr, cat_maps, medians = fit_preprocess(tr_df, features, num_cols)
    y_tr = tr_df[TARGET].to_numpy()
    X_va = transform(va_df, features, num_cols, cat_maps, medians)
    y_va = va_df[TARGET].to_numpy()

    n_holdout = int(len(X_tr) * 0.1)
    clf = build_lgbm()
    t = time.time()
    clf.fit(X_tr[:-n_holdout], y_tr[:-n_holdout],
            eval_set=[(X_tr[-n_holdout:], y_tr[-n_holdout:])],
            eval_metric="binary_logloss", callbacks=[lgb.early_stopping(50, verbose=False)])
    print(f"학습 완료 :: {time.time() - t:.1f}s (best_iteration={clf.best_iteration_})")

    val_pred = clf.predict_proba(X_va)[:, 1]
    brier, baseline_brier, score = brier_skill_score(y_va, val_pred)
    print(f"Validation Score(2024 holdout): {score:.2f}")

    # 전체 데이터로 재학습 & 저장
    X_full, cat_maps, medians = fit_preprocess(train, features, num_cols)
    y_full = train[TARGET].to_numpy()
    n_holdout_full = int(len(X_full) * 0.1)
    clf_full = build_lgbm()
    t = time.time()
    clf_full.fit(X_full[:-n_holdout_full], y_full[:-n_holdout_full],
                 eval_set=[(X_full[-n_holdout_full:], y_full[-n_holdout_full:])],
                 eval_metric="binary_logloss", callbacks=[lgb.early_stopping(50, verbose=False)])
    print(f"전체 재학습 완료 :: {time.time() - t:.1f}s (best_iteration={clf_full.best_iteration_})")

    bundle = {
        "model": clf_full, "cat_maps": cat_maps, "medians": medians,
        "feature_order": features, "num_cols": num_cols, "cat_cols": CAT_COLS,
    }
    os.makedirs("./model", exist_ok=True)
    joblib.dump(bundle, "./model/lgbm.pkl", compress=3)
    print("저장 완료: ./model/lgbm.pkl")


if __name__ == "__main__":
    main()
