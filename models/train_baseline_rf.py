"""[Baseline] RandomForest — 학습

KBO 투구 하나가 제구 성공 투구일 확률을 예측하는 베이스라인.

입력: test.csv 의 47개 컬럼 (경기 상황, 투수·타자의 직전까지 누적 기록 등)
출력: 제구 성공 확률 (0 이상 1 이하의 실수)
평가지표: Brier Skill Score

trackman_history.csv 는 이 베이스라인에서 사용하지 않음. 2019~2024 과거 로그
179만 행이 그대로 남아 있으니 직접 활용 가능.

이 스크립트는 모델을 학습하여 ./model/rf.pkl 로 저장한다. 저장한 모델은
추론용 script.py 와 함께 submit.zip 으로 묶어 제출한다.
"""

import os
import time

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

DATA_DIR = "./data"

ID = "row_id"
TARGET = "control_success"
CAT_COLS = ["top_bottom", "game_type", "base_state"]


def load_train_data():
    """train.csv 로드. 피처 목록은 test.csv 컬럼이 정한다.

    train.csv 에만 있는 컬럼을 학습에 넣으면 평가 시점에 그 컬럼이 없어
    추론이 실패하므로, test.csv 기준으로 FEATURES 를 결정한다.
    """
    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"),
                             encoding="utf-8-sig", nrows=0).columns
    features = [c for c in test_cols if c != ID]
    num_cols = [c for c in features if c not in CAT_COLS]

    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"),
                         encoding="utf-8-sig", usecols=features + [TARGET])

    print("train:", train.shape, "| 피처:", len(features),
          f"(범주형 {len(CAT_COLS)}, 수치형 {len(num_cols)})")
    print("시즌:", train["season"].min(), "~", train["season"].max())
    print(f"제구 성공률: {train[TARGET].mean():.4f}")

    return train, features, num_cols


def build_pipeline(num_cols):
    """전처리 + 모델 파이프라인.

    범주형 3개(top_bottom, game_type, base_state)는 정수로, 수치형 결측값은
    중앙값으로 채운다. handle_unknown="use_encoded_value" 는 학습 때 보지
    못한 범주가 평가 데이터에 나타나면 -1 로 처리하라는 뜻.
    """
    preprocessor = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                unknown_value=-1), CAT_COLS),
        ("num", SimpleImputer(strategy="median"), num_cols),
    ])

    model = Pipeline([
        ("pre", preprocessor),
        ("clf", RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=200,
            n_jobs=-1,
            random_state=42,
        )),
    ])
    return model


def brier_skill_score(y_true, y_pred):
    """Brier Skill Score 계산.

    Brier: 예측 확률과 실제값(0/1) 차이의 제곱 평균.
    이를 상수 예측의 Brier 인 r(1-r) 로 나누어 Skill Score 를 구한다.
    """
    r = y_true.mean()
    brier = ((y_pred - y_true) ** 2).mean()
    baseline_brier = r * (1 - r)
    score = max(0, 100000 * (1 - brier / baseline_brier))
    return brier, baseline_brier, score


def main():
    train, features, num_cols = load_train_data()
    model = build_pipeline(num_cols)

    # 2024 시즌을 검증용으로 떼어 두고 2019~2023 으로 학습.
    is_val = train["season"] == 2024
    X_train, y_train = train.loc[~is_val, features], train.loc[~is_val, TARGET]
    X_val, y_val = train.loc[is_val, features], train.loc[is_val, TARGET]
    print("train:", len(X_train), "| val:", len(X_val))

    t = time.time()
    model.fit(X_train, y_train)
    print(f"학습 완료 :: {time.time() - t:.1f}s")

    # 검증 — Brier Skill Score
    val_pred = model.predict_proba(X_val)[:, 1]
    brier, baseline_brier, score = brier_skill_score(y_val, val_pred)
    print(f"Brier: {brier:.6f} | 기준선 r(1-r): {baseline_brier:.6f}")
    print(f"Validation Score: {score:.2f}")

    # 전체 데이터로 재학습 & 모델 저장
    t = time.time()
    model.fit(train[features], train[TARGET])
    print(f"재학습 완료 :: {time.time() - t:.1f}s")

    os.makedirs("./model", exist_ok=True)
    joblib.dump(model, "./model/rf.pkl", compress=3)
    print("저장 완료: ./model/rf.pkl")


if __name__ == "__main__":
    main()
