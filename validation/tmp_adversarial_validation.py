"""임시 실험: 2022 vs 2023 adversarial validation.

목적: control_success를 잠시 잊고, "이 행이 2022년 것이냐 2023년 것이냐"를 예측하는
분류기를 만들어서 AUC를 본다.

- AUC ≈ 0.5 → 두 시즌의 피처 분포가 거의 구별 안 됨 (concept drift 쪽 가설에 힘 실림:
  같은 상황인데 결과만 달라졌다는 뜻)
- AUC가 뚜렷하게 높음 (예: 0.7+) → 두 시즌 피처 분포 자체가 다름 (covariate shift).
  이 경우 feature importance로 "무엇이 다른지" 바로 확인 가능.

random split을 쓴다 (시간 예측이 아니라 "구별 가능성"만 보는 것이므로 시간 순서 유지 불필요).
"""

import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ID = "row_id"
TARGET = "control_success"
CAT = ["top_bottom", "game_type", "base_state"]

test_cols = pd.read_csv("data/test.csv", encoding="utf-8-sig", nrows=0).columns
# season은 정답이나 마찬가지, ID류(pitcher_id/batter_id/team_id)는 "그 해 로스터가
# 누구였나"를 그대로 알려줘서 trivial하게 구별되므로 둘 다 제외.
# (실제로 이 둘을 포함해서 한 번씩 돌려봤더니 AUC=1.0000이 나와서 무효 처리함)
ID_LIKE = ["pitcher_id", "batter_id", "pitcher_team_id", "batter_team_id"]
# asof_* 전체(카운트+비율)는 선수 커리어/리그 전체에 걸친 누적 통계라서, 이미 알고 있는
# "리그 전체 성공률이 매년 하락하는 추세"를 그대로 흡수해 trivial하게 season을 알려줌
# (asof_*_n 만 뺐을 때도 AUC=0.9988, asof_pitcher_*_rate가 압도적 1위 - 무효 처리).
# 진짜 알고 싶은 건 "그 추세를 다 빼고도 현재 경기 상황 자체가 다른가"이므로 asof_* 전부
# 제외하고 순수 상황 피처(카운트/이닝/주자/승리기대치/손 유형 등)만 남긴다.
ASOF_COLS = [c for c in test_cols if c.startswith("asof_")]
FEATURES = [c for c in test_cols if c not in (ID, "season", *ID_LIKE, *ASOF_COLS)]

train = pd.read_csv("data/train.csv", encoding="utf-8-sig", usecols=FEATURES + [TARGET, "season"])
sub = train[train.season.isin([2022, 2023])].copy()
y = (sub["season"] == 2023).astype(int)

for c in CAT:
    sub[c] = sub[c].astype("category")

X_tr, X_va, y_tr, y_va = train_test_split(
    sub[FEATURES], y, test_size=0.2, random_state=42, stratify=y
)

model = lgb.LGBMClassifier(
    objective="binary", n_estimators=500, learning_rate=0.05,
    num_leaves=31, min_child_samples=200, n_jobs=-1, random_state=42, verbosity=-1,
)
model.fit(
    X_tr, y_tr,
    eval_set=[(X_va, y_va)],
    eval_metric="auc",
    callbacks=[lgb.early_stopping(50, verbose=False)],
)

pred = model.predict_proba(X_va)[:, 1]
auc = roc_auc_score(y_va, pred)
print(f"2022 n={sum(y==0)}  2023 n={sum(y==1)}")
print(f"Adversarial AUC (2022 vs 2023 구별) = {auc:.4f}")
print()

imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("=== feature importance 상위 15개 (이 분류기가 뭘로 구별하는지) ===")
print(imp.head(15).to_string())
