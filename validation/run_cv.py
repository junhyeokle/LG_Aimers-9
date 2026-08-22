"""시간 기반 CV 파이프라인 실행기.

담당: (이름)

목적: 모델/피처를 바꿀 때마다 항상 동일한 방식(rolling-origin 시즌 분할)으로
검증해서, 로컬 CV 개선이 실제 LB 개선으로 이어지는지 팀 전체가 같은 기준으로
비교할 수 있게 한다.

사용법:
    python -m validation.run_cv
    python -m validation.run_cv --model lgbm
    python -m validation.run_cv --group-check   # pitcher_id 기준 group CV도 같이 확인
    python -m validation.run_cv --val-seasons 2023 2024

모델을 추가하려면 `build_model(cat_cols, num_cols, model_type)`에 분기를 추가한다.
"""

import argparse
import os
import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from features.build_features import build_features, get_feature_columns
from validation.cv_split import group_kfold_split, rolling_season_split
from validation.metrics import brier_skill_score

DATA_DIR = "./data"
ID = "row_id"
TARGET = "control_success"
DEFAULT_CAT_COLS = ["top_bottom", "game_type", "base_state"]


def load_train() -> pd.DataFrame:
    """train.csv 로드 (test.csv 컬럼 기준으로 피처 범위를 맞춤) + build_features 적용."""
    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"),
                             encoding="utf-8-sig", nrows=0).columns
    base_features = [c for c in test_cols if c != ID]

    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"),
                         encoding="utf-8-sig", usecols=base_features + [TARGET])
    train = build_features(train)
    return train


def build_model(cat_cols, num_cols, model_type="rf"):
    """model_type에 따라 학습 안 된 모델을 만들어 반환.

    - "rf": baseline과 동일한 RandomForest 파이프라인 (OrdinalEncoder + median impute)
    - "lgbm": LightGBM (범주형은 pandas category dtype으로, 결측치는 LightGBM이 직접 처리
      하므로 별도 전처리 없음 — main()에서 cat_cols를 category dtype으로 미리 캐스팅해둔다)
    """
    if model_type == "rf":
        preprocessor = ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                    unknown_value=-1), cat_cols),
            ("num", SimpleImputer(strategy="median"), num_cols),
        ])
        return Pipeline([
            ("pre", preprocessor),
            ("clf", RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_leaf=200,
                n_jobs=-1,
                random_state=42,
            )),
        ])
    elif model_type == "lgbm":
        import lightgbm as lgb
        # n_estimators는 넉넉히 크게 잡고 early stopping이 실제 개수를 정하게 한다.
        # num_leaves를 낮추고 L1/L2 규제 + 서브샘플링을 추가해 "과감한(overconfident)"
        # 예측을 억제한다 (RF 대비 std/범위가 훨씬 넓었던 문제에 대응).
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=200,
            reg_alpha=0.1,
            reg_lambda=0.1,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
            verbosity=-1,
        )
    else:
        raise ValueError(f"알 수 없는 model_type: {model_type}")


def compute_recency_weights(seasons: pd.Series, decay: float) -> pd.Series:
    """시즌별 recency 가중치. decay=1.0이면 전부 동일 가중치(기존 동작과 동일).

    decay < 1.0이면 "학습 구간의 가장 최근 시즌"을 기준으로, 한 시즌 멀어질 때마다
    가중치가 decay배씩 줄어든다 (예: decay=0.7, 최근 시즌=1.0, 1년 전=0.7, 2년 전=0.49).
    데이터를 버리는 게 아니라 전부 쓰되 최근 데이터에 더 귀 기울이게 하는 방식이라,
    calibration 구간(K) 실험 때 겪었던 "학습 데이터 손실" 문제가 없다.
    """
    if decay >= 1.0:
        return pd.Series(1.0, index=seasons.index)
    latest = seasons.max()
    return decay ** (latest - seasons)


def run_fold(train, train_mask, val_mask, features, cat_cols, num_cols, label,
             model_type="rf", es_holdout_frac=0.1, es_rounds=50, recency_decay=1.0):
    X_train, y_train = train.loc[train_mask, features], train.loc[train_mask, TARGET]
    X_val, y_val = train.loc[val_mask, features], train.loc[val_mask, TARGET]
    w_train = compute_recency_weights(train.loc[train_mask, "season"], recency_decay)

    model = build_model(cat_cols, num_cols, model_type=model_type)

    t = time.time()
    if model_type == "lgbm":
        import lightgbm as lgb
        # X_train은 이미 시간순으로 정렬된 train 전체에서 뽑은 것이므로, 마지막
        # es_holdout_frac 만큼을 "가장 최근" 내부 검증(early stopping)용으로 사용.
        # val_season 자체는 절대 건드리지 않는다 (시간 순서 유지, leakage 없음).
        n_holdout = max(1, int(len(X_train) * es_holdout_frac))
        X_fit, X_es = X_train.iloc[:-n_holdout], X_train.iloc[-n_holdout:]
        y_fit, y_es = y_train.iloc[:-n_holdout], y_train.iloc[-n_holdout:]
        w_fit = w_train.iloc[:-n_holdout]
        model.fit(
            X_fit, y_fit,
            sample_weight=w_fit,
            eval_set=[(X_es, y_es)],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
        )
    else:
        model.fit(X_train, y_train, clf__sample_weight=w_train)
    fit_s = time.time() - t

    val_pred = model.predict_proba(X_val)[:, 1]
    result = brier_skill_score(y_val, val_pred)
    result.update({
        "label": label,
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "fit_seconds": round(fit_s, 1),
        "auc": roc_auc_score(y_val, val_pred),
    })
    return result


def print_result(r):
    print(f"[{r['label']}] n_train={r['n_train']:>8} n_val={r['n_val']:>7} "
          f"fit={r['fit_seconds']:>5.1f}s | brier={r['brier']:.6f} "
          f"baseline={r['baseline_brier']:.6f} | score={r['score']:>7.2f} | auc={r['auc']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="시간 기반 CV 실행기")
    parser.add_argument("--model", choices=["rf", "lgbm"], default="rf",
                         help="검증할 모델 종류 (기본: rf)")
    parser.add_argument("--val-seasons", type=int, nargs="*", default=None,
                         help="validation으로 쓸 시즌 목록 (기본: 2번째 시즌부터 끝까지 전부)")
    parser.add_argument("--group-check", action="store_true",
                         help="pitcher_id 기준 GroupKFold 결과도 참고용으로 함께 출력")
    parser.add_argument("--group-splits", type=int, default=5)
    parser.add_argument("--recency-decay", type=float, default=1.0,
                         help="시즌별 recency 가중치 감쇠율 (1.0=끄기/기존과 동일, "
                              "0.7이면 1년 전 데이터는 가중치 0.7, 2년 전은 0.49 ...)")
    args = parser.parse_args()

    train = load_train()
    features = get_feature_columns(train, exclude=(ID, TARGET))
    cat_cols = [c for c in DEFAULT_CAT_COLS if c in features]
    num_cols = [c for c in features if c not in cat_cols]

    if args.model == "lgbm":
        # LightGBM은 pandas category dtype을 자동으로 범주형으로 인식한다.
        # 전체 train에 대해 한 번만 캐스팅(단순 dtype 변환, 미래 정보 사용 아님).
        for c in cat_cols:
            train[c] = train[c].astype("category")

    print(f"model={args.model} | train shape={train.shape} | features={len(features)} "
          f"(범주형 {len(cat_cols)}, 수치형 {len(num_cols)})")
    print(f"시즌: {train['season'].min()} ~ {train['season'].max()}")
    print()

    print("=== 1) Rolling-origin 시즌 분할 (주 검증 기준) ===")
    results = []
    for fold in rolling_season_split(train, val_seasons=args.val_seasons):
        r = run_fold(train, fold["train_mask"], fold["val_mask"],
                      features, cat_cols, num_cols, fold["label"], model_type=args.model,
                      recency_decay=args.recency_decay)
        r["train_n_seasons"] = int(train.loc[fold["train_mask"], "season"].nunique())
        results.append(r)
        print_result(r)

    if results:
        mean_score = sum(r["score"] for r in results) / len(results)
        scores = [r["score"] for r in results]
        std_score = (sum((s - mean_score) ** 2 for s in scores) / len(scores)) ** 0.5
        mean_auc = sum(r["auc"] for r in results) / len(results)
        print(f"\n>>> [참고] 5개 폴드 단순 평균 score={mean_score:.2f} "
              f"(std={std_score:.2f}, n_folds={len(results)}) | 평균 auc={mean_auc:.4f}")
        print(">>> 주의: 폴드마다 학습 시즌 수가 다르고(1~5개), 실제 제출은 6개 시즌 전체를 "
              "쓰므로 단순 평균은 모델 순위 판단에 오도될 수 있음 (2026-08-22 RF/LightGBM "
              "역전 사례 참고, docs/decision_log.md)")

        # 실제 제출과 가장 비슷한(학습 시즌 수가 가장 많은) 폴드를 주 지표로 삼는다.
        max_seasons = max(r["train_n_seasons"] for r in results)
        primary = [r for r in results if r["train_n_seasons"] == max_seasons]
        primary_score = sum(r["score"] for r in primary) / len(primary)
        primary_auc = sum(r["auc"] for r in primary) / len(primary)
        print(f"\n>>> *** 주 지표 *** 학습 시즌 수 최대({max_seasons}개, 실제 제출과 구조상 "
              f"가장 비슷)인 폴드 평균: score={primary_score:.2f} auc={primary_auc:.4f} "
              f"(폴드: {[r['label'] for r in primary]})")
        print(">>> 모델/피처 비교는 이 주 지표를 기준으로 판단할 것. "
              "experiment_log.csv에는 이 값을 기록.")

    if args.group_check:
        print("\n=== 2) 참고: pitcher_id 기준 GroupKFold (leakage 점검용, 주 지표 아님) ===")
        group_results = []
        for fold in group_kfold_split(train, group_col="pitcher_id",
                                       n_splits=args.group_splits):
            r = run_fold(train, fold["train_mask"], fold["val_mask"],
                          features, cat_cols, num_cols, fold["label"], model_type=args.model)
            group_results.append(r)
            print_result(r)
        if group_results:
            mean_score = sum(r["score"] for r in group_results) / len(group_results)
            print(f"\n>>> group CV 평균 score={mean_score:.2f}")
            print(">>> rolling-origin 결과와 크게 다르면 asof_* 피처의 선수별 leakage 의심")


if __name__ == "__main__":
    main()
