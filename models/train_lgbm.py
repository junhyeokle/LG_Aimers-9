"""LightGBM 기반 모델 학습.

담당: (이름)

baseline(RandomForest) 대비 확률 캘리브레이션과 추론 속도를 함께 비교할 것.
제출 환경 제약(245,789건 추론 10분 이내)을 반드시 로컬에서 벤치마크하고 진행.
"""

import os
import time

import joblib
import pandas as pd

# TODO: pip install lightgbm 후 requirements.txt에 버전 명시하고 아래 주석 해제
# import lightgbm as lgb

DATA_DIR = "./data"
ID = "row_id"
TARGET = "control_success"


def load_train_data():
    """train.csv 로드. 피처 목록은 features/build_features.py 를 거친 결과 사용 권장."""
    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"),
                             encoding="utf-8-sig", nrows=0).columns
    features = [c for c in test_cols if c != ID]

    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"),
                         encoding="utf-8-sig", usecols=features + [TARGET])
    return train, features


def build_model():
    """LightGBM 분류기 정의.

    TODO: 하이퍼파라미터 튜닝, 확률 캘리브레이션(CalibratedClassifierCV 등) 검토
    """
    raise NotImplementedError("lightgbm 설치 및 파이프라인 구성 후 구현")


def main():
    train, features = load_train_data()

    is_val = train["season"] == 2024
    X_train, y_train = train.loc[~is_val, features], train.loc[~is_val, TARGET]
    X_val, y_val = train.loc[is_val, features], train.loc[is_val, TARGET]

    model = build_model()

    t = time.time()
    model.fit(X_train, y_train)
    print(f"학습 완료 :: {time.time() - t:.1f}s")

    # TODO: validation/metrics.py 의 brier_skill_score 로 검증

    os.makedirs("./model", exist_ok=True)
    joblib.dump(model, "./model/lgbm.pkl", compress=3)
    print("저장 완료: ./model/lgbm.pkl")


if __name__ == "__main__":
    main()
