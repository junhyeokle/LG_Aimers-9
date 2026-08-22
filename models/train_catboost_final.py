"""최종 제출용 모델 2개 학습 (2019~2024 전체 데이터).

변형A: recency_v2 피처만 (conditional EB 없음) — **실전 채택, LB=772.24, 2026-08-22 기준 최고**
변형B: recency_v2 + 2-way conditional EB (4단계에서 로컬 검증된 20개 피처)
       — **실전 기각. 로컬은 +80점이었지만 실전 LB는 -109.28.** 원인과 재검증 계획은
       `docs/decision_log.md`의 "실전 제출 검증: CatBoost 제출(EB 유무 A/B)" 절 참고.
       변형B는 참고/재검증용으로만 남겨둠, `build_features.py`에는 미반영 상태.

산출물 (model_out/ 에 저장):
- model_a.cbm, model_b.cbm         : CatBoost 네이티브 포맷 (pickle 버전 문제 회피)
- lookup_pb_*.csv                  : 조건부 EB lookup 테이블(변형B용)
  (pitcher_id, 조건값, n, rate) — 전체 train 기준, test.csv 추론 시 병합해서 사용
- meta.json : li_median, K, feature_order_a, feature_order_b, cat_cols

실행: 프로젝트 루트에서 `python models/train_catboost_final.py`
(CPU로도 돌아가지만 느림 — GPU 환경이면 아래 USE_GPU=True로 바꿀 것. Colab 사용법은
`docs/decision_log.md` 참고)
"""
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import os

from features.build_features import build_features, get_feature_columns

ID = "row_id"; TARGET = "control_success"
CAT = ["top_bottom", "game_type", "base_state"]
K = 50
USE_GPU = False
OUT_DIR = "model_out"
os.makedirs(OUT_DIR, exist_ok=True)

test_cols = pd.read_csv("data/test.csv", encoding="utf-8-sig", nrows=0).columns
base_features = [c for c in test_cols if c != ID]
train = pd.read_csv("data/train.csv", encoding="utf-8-sig", usecols=base_features + [TARGET])
train = build_features(train)

# ---- 조건 컬럼 정의 (4단계와 동일) ----
train["count_pressure_bucket"] = np.sign(train["count_pressure"]).astype(str)
train["risp"] = ((train["runner_on_2b"] == 1) | (train["runner_on_3b"] == 1)).astype(int)
li_median = float(train["li"].median())
train["li_bucket"] = (train["li"] > li_median).astype(int)

COND_DEFS = [
    ("batter_hand", "pb_hand"),
    ("count_pressure_bucket", "pb_pressure"),
    ("risp", "pb_risp"),
    ("li_bucket", "pb_li"),
]


def add_conditional_eb_train(df, cond_col, name):
    """학습셋 자기 자신 안에서는 leakage 방지용 expanding(현재 행 제외) 방식 사용."""
    keys = ["pitcher_id", cond_col]
    grp = df.groupby(keys)[TARGET]
    prior_n = grp.cumcount()
    prior_sum = grp.cumsum() - df[TARGET]
    rate = np.where(prior_n > 0, prior_sum / prior_n.replace(0, np.nan), 0.0)
    rate = np.nan_to_num(rate, nan=0.0)
    w = prior_n / (prior_n + K)
    overall = df["asof_pitcher_success_rate"].values
    shrunk = w.values * rate + (1 - w.values) * overall
    delta = shrunk - overall
    reliability = w.values
    df[f"{name}_rate"] = shrunk
    df[f"{name}_n"] = prior_n.values
    df[f"{name}_delta"] = delta
    df[f"{name}_reliability"] = reliability
    df[f"{name}_rel_x_delta"] = reliability * delta
    return df


for cond_col, name in COND_DEFS:
    train = add_conditional_eb_train(train, cond_col, name)

EB_FEATS = [c for c in train.columns if c.startswith("pb_")]
print("EB 피처 개수:", len(EB_FEATS))

features_a = get_feature_columns(
    train, exclude=(ID, TARGET, "count_pressure_bucket", "risp", "li_bucket"))
features_a = [c for c in features_a if c not in EB_FEATS]
features_b = features_a + EB_FEATS

for c in CAT:
    train[c] = train[c].astype(str)

BEST = dict(depth=6, l2_leaf_reg=3.0, learning_rate=0.01)


def train_final(feats, label):
    cat_idx = [feats.index(c) for c in CAT]
    n_holdout = max(1, int(len(train) * 0.05))
    kwargs = dict(iterations=4000, loss_function="Logloss", eval_metric="Logloss",
                  cat_features=cat_idx, random_seed=42, verbose=False,
                  early_stopping_rounds=50, **BEST)
    kwargs["task_type"] = "GPU" if USE_GPU else "CPU"
    if not USE_GPU:
        kwargs["thread_count"] = -1
    m = CatBoostClassifier(**kwargs)
    m.fit(train[feats].iloc[:-n_holdout], train[TARGET].iloc[:-n_holdout],
          eval_set=(train[feats].iloc[-n_holdout:], train[TARGET].iloc[-n_holdout:]))
    print(f"{label}: best_iteration={m.get_best_iteration()}", flush=True)
    return m


print("변형A(EB 없음) 학습 중...", flush=True)
model_a = train_final(features_a, "A")
model_a.save_model(os.path.join(OUT_DIR, "model_a.cbm"))

print("변형B(2-way EB 포함) 학습 중...", flush=True)
model_b = train_final(features_b, "B")
model_b.save_model(os.path.join(OUT_DIR, "model_b.cbm"))

# ---- lookup 테이블 (전체 train 기준, test.csv 추론용) ----
def make_lookup(df, cond_col):
    g = df.groupby(["pitcher_id", cond_col])[TARGET].agg(["sum", "count"]).reset_index()
    g.columns = ["pitcher_id", cond_col, "succ_sum", "n"]
    g["rate"] = g["succ_sum"] / g["n"]
    return g[["pitcher_id", cond_col, "n", "rate"]]

for cond_col, name in COND_DEFS:
    lut = make_lookup(train, cond_col)
    lut.to_csv(os.path.join(OUT_DIR, f"lookup_{name}.csv"), index=False)
    print(f"lookup_{name}: {len(lut)} rows", flush=True)

meta = dict(K=K, li_median=li_median, cat_cols=CAT,
            feature_order_a=features_a, feature_order_b=features_b,
            cond_defs=COND_DEFS)
with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("완료. model_out/ 안에 model_a.cbm, model_b.cbm, lookup_*.csv, meta.json 생성됨.")
