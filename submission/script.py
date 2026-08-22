"""[Baseline] RandomForest — 추론

학습 스크립트가 저장한 모델(./model/rf.pkl)을 불러와 평가 데이터
(./data/test.csv)를 예측하고, 제출 파일(./output/submission.csv)을 만든다.

코드 제출 방식 — 이 대회는 결과 CSV 가 아니라 코드를 제출한다. 아래 구조의 zip 을
제출하면 평가 서버가 zip 을 풀고 이 script.py 를 그대로 실행하여 채점한다.

submit.zip
├── model/
│   └── rf.pkl                # 학습 스크립트가 저장한 모델
├── script.py                 # 추론 코드 (서버가 실행) — 이 파일
└── requirements.txt          # 필요한 라이브러리
"""

import glob
import os

import joblib
import numpy as np
import pandas as pd

ID_COL = "row_id"
TARGET_COL = "control_success"


# =======================
# 데이터 로드 유틸
# =======================

def load_test(path):
    """평가 데이터(csv) 로드. 한 행이 투구 하나."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    if ID_COL not in df.columns:
        raise ValueError(f"test 데이터에 {ID_COL} 컬럼이 없음: {list(df.columns)[:5]}")
    return df


def load_sample_submission(path):
    """sample_submission.csv 로드 — 제출 파일의 row_id 순서/컬럼 기준."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    if list(df.columns[:2]) != [ID_COL, TARGET_COL]:
        raise ValueError(
            f"sample_submission 컬럼이 ({ID_COL}, {TARGET_COL})이 아님: "
            f"{list(df.columns)}")
    return df


# =======================
# 학습 때 사용한 전처리 (그대로)
# =======================
#
# 아래 피처 엔지니어링 로직은 features/build_features.py 와 반드시 동일해야 함
# (zip 구조 제약상 features/ 폴더를 따로 넣을 수 없어 여기 직접 복사해둠).
# features/build_features.py 를 수정하면 이 파일도 함께 수정할 것.

def build_features(df):
    """원본 df에 recency_v2 파생 피처를 추가해서 반환 (row_id는 유지, 나중에 제거).

    범주형 인코딩(top_bottom, game_type, base_state)과 결측 대치는 모델 번들에 저장된
    cat_maps/medians로 이후 apply_preprocess()에서 직접 처리한다
    (ColumnTransformer/Pipeline은 sklearn 버전 간 pickle 호환성이 약해 쓰지 않음 —
    2026-08-22 제출 실패 사례 참고, docs/decision_log.md).
    """
    out = df.copy()

    # --- Recency vs career delta ---------------------------------------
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

    # --- 카운트 압박 지수 -------------------------------------------------
    out["count_pressure"] = out["strikes_before"] - out["balls_before"]

    # --- 투타 손 매치업 ---------------------------------------------------
    out["same_hand_matchup"] = (out["pitcher_hand"] == out["batter_hand"]).astype(int)

    # --- 교호작용 ---------------------------------------------------------
    out["matchup_x_recent_form"] = out["same_hand_matchup"] * out["pitcher_recent5_minus_career_success"]
    out["pressure_x_recent_form"] = out["count_pressure"] * out["pitcher_recent5_minus_career_success"]

    return out


def apply_preprocess(df, feature_order, num_cols, cat_maps, medians):
    """학습 때 만든 cat_maps(범주->정수코드)/medians(수치 결측 대치값)를 그대로 적용.

    학습 때 못 본 범주값은 -1로 처리 (OrdinalEncoder의 handle_unknown="use_encoded_value"
    와 동일한 동작).
    """
    out = pd.DataFrame(index=df.index)
    for c in cat_maps:
        out[c] = df[c].map(cat_maps[c]).fillna(-1).astype(float)
    for c in num_cols:
        out[c] = df[c].fillna(medians[c]).astype(float)
    return out[feature_order].to_numpy(dtype=np.float64)


# =======================
# 제출 파일 생성 유틸
# =======================

def merge_predictions(sub, ids, preds):
    """sample_submission의 row_id 순서에 맞춰 예측 확률 병합.

    예측에 없는 row_id는 sample_submission의 기존 값(placeholder)을 유지.
    """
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


# =======================
# main
# =======================

def main():
    # ---- 경로 변수 (필요에 따라 수정) ----
    TEST_DIR = "./data"            # test.csv, sample_submission.csv 위치
    MODEL_DIR = "./model"          # rf.pkl 위치
    OUT_DIR = "./output"
    TEST_PATH = os.path.join(TEST_DIR, "test.csv")
    SAMPLE_SUB_PATH = os.path.join(TEST_DIR, "sample_submission.csv")
    # model/ 안의 .pkl 파일을 이름 상관없이 자동으로 찾음 (rf.pkl, lgbm.pkl 등 모델
    # 종류가 바뀌어도 이 script.py를 수정할 필요 없게 하기 위함).
    pkl_candidates = sorted(glob.glob(os.path.join(MODEL_DIR, "*.pkl")))
    if not pkl_candidates:
        raise FileNotFoundError(f"{MODEL_DIR} 안에 .pkl 파일이 없음")
    MODEL_PATH = pkl_candidates[0]
    OUT_PATH = os.path.join(OUT_DIR, "submission.csv")

    # ---- 모델 번들 로드 ----
    print("Load model...")
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    print(f" OK. n_features={len(bundle['feature_order'])}")

    # ---- 테스트 데이터 로드 ----
    print("Load test data...")
    test = load_test(TEST_PATH)
    sub = load_sample_submission(SAMPLE_SUB_PATH)
    print(f" test={len(test)}  submission={len(sub)}")

    # ---- 전처리 (학습과 동일) ----
    print("Build features...")
    ids = test[ID_COL].tolist()
    feats = build_features(test)
    X = apply_preprocess(feats, bundle["feature_order"], bundle["num_cols"],
                          bundle["cat_maps"], bundle["medians"])
    print(f" features={X.shape[1]}")

    # ---- 예측 (제구 성공 확률) ----
    print("Inference model...")
    preds = model.predict_proba(X)[:, 1] if len(X) else []
    print(f" preds={len(preds)}")

    # ---- sample_submission 기반 결과 생성 ----
    print("Build submission...")
    sub = merge_predictions(sub, ids, preds)
    save_submission(OUT_PATH, sub)
    print(f"Saved: {OUT_PATH} (rows={len(sub)})")


if __name__ == "__main__":
    main()
