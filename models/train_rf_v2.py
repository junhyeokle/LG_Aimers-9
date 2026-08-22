"""[v2] RandomForest — recency_v2 피처셋으로 학습.

베이스라인(RandomForest, depth=10) 그대로에 `features/build_features.py`의
recency_v2 피처(투수 최근폼-통산 delta, 카운트 압박, 매치업, 교호작용)를 추가해서
학습한다. 로컬 rolling CV 기준 평균 876.38점.

주의(중요): sklearn.compose.ColumnTransformer / Pipeline은 내부 구현이 sklearn
버전마다 바뀌어서 pickle 호환성이 약하다. 로컬(1.6.1)에서 학습한 ColumnTransformer를
평가 서버(1.8.0)에서 로드하려다 `_RemainderColsList` AttributeError로 실제 제출이
실패한 적이 있음(2026-08-22, decision_log.md 참고). 그래서 이 스크립트는
ColumnTransformer/Pipeline을 전혀 쓰지 않고, **순수 RandomForestClassifier + 파이썬
기본 자료구조(dict)로 직접 전처리**한다 — dict는 버전에 상관없이 항상 안전하게
pickle된다.

이 스크립트는 2019~2024 전체로 학습하여 ./model/rf.pkl 로 저장한다 (모델 자체가 아니라
{"model":.., "cat_maps":.., "medians":.., "feature_order":..} 형태의 번들). 저장한
번들은 submission/script.py 와 함께 submit.zip 으로 묶어 제출한다.

주의: submission/script.py 는 zip 구조상 features/ 폴더를 따로 넣을 수 없어
build_features() 로직을 script.py 안에 그대로 복사해뒀다. 이 파일의 피처
엔지니어링 로직을 바꾸면 submission/script.py 도 반드시 함께 수정할 것.
"""

import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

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

    print("train:", train.shape, "| 피처:", len(features),
          f"(범주형 {len(CAT_COLS)}, 수치형 {len(num_cols)})")
    print("시즌:", train["season"].min(), "~", train["season"].max())
    print(f"제구 성공률: {train[TARGET].mean():.4f}")
    return train, features, num_cols


def fit_preprocess(df, features, num_cols):
    """OrdinalEncoder(unknown=-1) + median imputation을 dict 기반으로 직접 구현.

    Returns:
        X: 전처리된 numpy 배열 (float64, features 순서 그대로)
        cat_maps: {컬럼명: {원본값: 정수코드}} — 학습 데이터에서만 만듦
        medians: {컬럼명: 중앙값} — 수치형 결측치 대치용
    """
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


def brier_skill_score(y_true, y_pred):
    r = y_true.mean()
    brier = ((y_pred - y_true) ** 2).mean()
    baseline_brier = r * (1 - r)
    score = max(0, 100000 * (1 - brier / baseline_brier))
    return brier, baseline_brier, score


def main():
    train, features, num_cols = load_train_data()

    # 2024 시즌을 검증용으로 떼어 두고 2019~2023 으로 학습 (참고용 확인).
    is_val = train["season"] == 2024
    tr_df, va_df = train.loc[~is_val], train.loc[is_val]

    X_tr, cat_maps, medians = fit_preprocess(tr_df, features, num_cols)
    y_tr = tr_df[TARGET].to_numpy()
    X_va = transform(va_df, features, num_cols, cat_maps, medians)
    y_va = va_df[TARGET].to_numpy()
    print("train:", len(X_tr), "| val:", len(X_va))

    clf = RandomForestClassifier(n_estimators=100, max_depth=10,
                                  min_samples_leaf=200, n_jobs=-1, random_state=42)
    t = time.time()
    clf.fit(X_tr, y_tr)
    print(f"학습 완료 :: {time.time() - t:.1f}s")

    val_pred = clf.predict_proba(X_va)[:, 1]
    brier, baseline_brier, score = brier_skill_score(y_va, val_pred)
    print(f"Brier: {brier:.6f} | 기준선 r(1-r): {baseline_brier:.6f}")
    print(f"Validation Score(2024 holdout): {score:.2f}")

    # 전체 데이터로 재학습 & 저장 (실제 제출용)
    X_full, cat_maps, medians = fit_preprocess(train, features, num_cols)
    y_full = train[TARGET].to_numpy()
    clf_full = RandomForestClassifier(n_estimators=100, max_depth=10,
                                       min_samples_leaf=200, n_jobs=-1, random_state=42)
    t = time.time()
    clf_full.fit(X_full, y_full)
    print(f"전체 재학습 완료 :: {time.time() - t:.1f}s")

    bundle = {
        "model": clf_full,
        "cat_maps": cat_maps,
        "medians": medians,
        "feature_order": features,
        "num_cols": num_cols,
        "cat_cols": CAT_COLS,
    }
    os.makedirs("./model", exist_ok=True)
    joblib.dump(bundle, "./model/rf.pkl", compress=3)
    print("저장 완료: ./model/rf.pkl (번들: model/cat_maps/medians/feature_order)")


if __name__ == "__main__":
    main()
