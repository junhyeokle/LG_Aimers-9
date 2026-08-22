"""임시 실험 스크립트: isotonic calibration 보정 구간(K, 직전 몇 시즌을 쓸지)을
바꿔가며 효과를 비교.

방식: 각 검증 시즌(val_season)마다,
  - calib_set   = val_season 바로 이전 K개 시즌 (K=1이면 직전 1시즌, K=2면 직전 2시즌)
  - model_train = calib_set보다도 더 이전 시즌 전부
  으로 나눠서, model_train으로 학습한 뒤 calib_set에서 나온 예측 확률과 실제값으로
  isotonic regression을 학습(=보정 함수를 만듦). 이 보정 함수를 val_season 예측에 적용.

K가 클수록 "최근 흐름의 평균"으로 보정하므로 특정 한 시즌의 튐(노이즈)에 덜 흔들리지만,
그만큼 model_train에 쓸 수 있는 데이터가 줄어드는 trade-off가 있다.
"""

import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from validation.metrics import brier_skill_score

ID = "row_id"
TARGET = "control_success"
CAT = ["top_bottom", "game_type", "base_state"]

test_cols = pd.read_csv("data/test.csv", encoding="utf-8-sig", nrows=0).columns
FEATURES = [c for c in test_cols if c != ID]
NUM = [c for c in FEATURES if c not in CAT]

train = pd.read_csv("data/train.csv", encoding="utf-8-sig", usecols=FEATURES + [TARGET])
ALL_SEASONS = sorted(train["season"].unique())


def build_pipeline():
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
        ("num", SimpleImputer(strategy="median"), NUM),
    ])
    return Pipeline([
        ("pre", pre),
        ("clf", RandomForestClassifier(n_estimators=100, max_depth=10,
                                        min_samples_leaf=200, n_jobs=-1, random_state=42)),
    ])


def run(val_season, k):
    """K개 시즌짜리 보정 윈도우로 val_season을 검증. 데이터 부족하면 None 반환."""
    idx = ALL_SEASONS.index(val_season)
    if idx - k < 1:  # model_train이 최소 1시즌은 있어야 함
        return None
    calib_seasons = ALL_SEASONS[idx - k:idx]
    model_train_seasons = ALL_SEASONS[:idx - k]

    model_train = train[train.season.isin(model_train_seasons)]
    calib_set = train[train.season.isin(calib_seasons)]
    val_set = train[train.season == val_season]

    model = build_pipeline()
    model.fit(model_train[FEATURES], model_train[TARGET])

    raw_calib_pred = model.predict_proba(calib_set[FEATURES])[:, 1]
    raw_val_pred = model.predict_proba(val_set[FEATURES])[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(raw_calib_pred, calib_set[TARGET])
    cal_val_pred = iso.predict(raw_val_pred)

    raw_score = brier_skill_score(val_set[TARGET], raw_val_pred)
    cal_score = brier_skill_score(val_set[TARGET], cal_val_pred)

    return {
        "val_season": val_season,
        "k": k,
        "model_train_seasons": model_train_seasons,
        "calib_seasons": calib_seasons,
        "raw_score": raw_score["score"],
        "cal_score": cal_score["score"],
    }


all_results = []
for k in (1, 2, 3):
    for val_season in ALL_SEASONS:
        r = run(val_season, k)
        if r is not None:
            all_results.append(r)
            print(f"K={k} val={r['val_season']} model_train={r['model_train_seasons']} "
                  f"calib={r['calib_seasons']} | raw={r['raw_score']:.2f} "
                  f"cal={r['cal_score']:.2f} (개선 {r['cal_score']-r['raw_score']:+.2f})")

print()
print("=== K별 평균 (동일 val_season 집합으로 공정 비교) ===")
common_val_seasons = {2023, 2024}  # K=1,2,3 모두 가능한 시즌
for k in (1, 2, 3):
    subset = [r for r in all_results if r["k"] == k and r["val_season"] in common_val_seasons]
    raw_mean = sum(r["raw_score"] for r in subset) / len(subset)
    cal_mean = sum(r["cal_score"] for r in subset) / len(subset)
    print(f"K={k} (val={sorted(common_val_seasons)}): raw_mean={raw_mean:.2f} "
          f"cal_mean={cal_mean:.2f} (개선 {cal_mean-raw_mean:+.2f})")

print()
print("=== K별 전체 평균 (가능한 모든 val_season 포함, 참고용) ===")
for k in (1, 2, 3):
    subset = [r for r in all_results if r["k"] == k]
    raw_mean = sum(r["raw_score"] for r in subset) / len(subset)
    cal_mean = sum(r["cal_score"] for r in subset) / len(subset)
    print(f"K={k} (val={[r['val_season'] for r in subset]}): raw_mean={raw_mean:.2f} "
          f"cal_mean={cal_mean:.2f} (개선 {cal_mean-raw_mean:+.2f})")
