"""경찰청 범죄 발생 건수 예측: 2023 학습 / 2024 튜닝 / 2025 테스트.
실행: python train.py --input crime_ml_2021_2025.csv
필요 패키지: pip install pandas numpy scikit-learn joblib
"""
import argparse
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

KEYS = ["지역", "범죄대분류", "범죄중분류"]
TARGET = "범죄발생건수"
NUM = ["연도", "전년도발생건수", "2년전발생건수"]
FEATURES = NUM + KEYS
SEED = 42

def prepare(path):
    """동일 지역·범죄 유형의 과거 연도 데이터만 결합한다."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = ["연도", *KEYS, TARGET]
    df = df[required].copy()
    assert not df.isna().any().any(), "결측치가 있습니다."
    assert not df.duplicated(["연도", *KEYS]).any(), "중복 키가 있습니다."
    assert (df[TARGET] >= 0).all(), "음수 건수가 있습니다."
    # 과거 행의 연도를 1년 또는 2년 앞으로 옮겨 현재 행과 매칭
    original = df.copy()
    for lag, col in [(1, NUM[1]), (2, NUM[2])]:
        past = original[required].copy()
        past["연도"] += lag
        past = past.rename(columns={TARGET: col})
        df = df.merge(past, on=["연도", *KEYS], how="inner", validate="one_to_one")
    df = df[["연도", *KEYS, *NUM[1:], TARGET]].sort_values(["연도", *KEYS]).reset_index(drop=True)
    return df

def pipeline(model):
    # 인코더도 학습 데이터에서만 fit되도록 파이프라인으로 구성
    pre = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), KEYS),
        ("number", "passthrough", NUM),
    ])
    return Pipeline([("preprocess", pre), ("model", model)])

def predict(model, X):
    # 발생 건수는 음수가 될 수 없으므로 모든 모델에 동일한 후처리 적용
    return np.maximum(0, model.predict(X))

def scores(y, pred):
    return {"R2": float(r2_score(y, pred)),
            "MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred)))}

def run(input_path, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    df = prepare(input_path)
    assert set(df["연도"]) == {2023, 2024, 2025}
    df["데이터구분"] = df["연도"].map({2023: "train", 2024: "validation", 2025: "test"})
    df.to_csv(output_dir / "crime_ml_lag_2023_2025.csv", index=False, encoding="utf-8-sig")
    train = df[df["연도"] == 2023]
    val = df[df["연도"] == 2024]
    test = df[df["연도"] == 2025]
    development = pd.concat([train, val], ignore_index=True)
    specs = {
        "Linear Regression": (LinearRegression(), {"fit_intercept": [True, False]}),
        "Decision Tree": (DecisionTreeRegressor(random_state=SEED),
                          {"max_depth": [None, 4, 8, 12], "min_samples_leaf": [1, 3, 10]}),
        "Random Forest": (RandomForestRegressor(random_state=SEED, n_jobs=2, n_estimators=100),
                          {"max_depth": [None, 8, 16], "min_samples_leaf": [1, 3, 8]}),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED),
                             {"n_estimators": [100, 200], "max_depth": [2, 3, 5],
                              "learning_rate": [0.05, 0.1]}),
    }
    # 2024 검증 R²로 모델 및 파라미터를 선택. 2025는 이 단계에 관여하지 않음.
    results, trials, selected = [], [], {}
    for name, (reg, grid) in specs.items():
        default = pipeline(reg).fit(train[FEATURES], train[TARGET])
        default_s = scores(val[TARGET], predict(default, val[FEATURES]))
        best = None
        for params in ParameterGrid(grid):
            from sklearn.base import clone
            candidate = pipeline(clone(reg).set_params(**params))
            candidate.fit(train[FEATURES], train[TARGET])
            s = scores(val[TARGET], predict(candidate, val[FEATURES]))
            trials.append({"model": name, "parameters": json.dumps(params), **s})
            if best is None or s["R2"] > best[0]["R2"]:
                best = (s, params)
        s, params = best
        selected[name] = (reg, params)
        results.append({"model": name, "default_validation_R2": default_s["R2"],
                        "validation_R2": s["R2"], "validation_MAE": s["MAE"],
                        "validation_RMSE": s["RMSE"], "parameters": json.dumps(params)})
        print(name, "validation", s, params, flush=True)
    winner = max(results, key=lambda r: r["validation_R2"])["model"]
    print("Selected before test:", winner, flush=True)

    # 2023~2024 재학습 후, 고정된 2025 테스트로 최종 평가.
    for row in results:
        reg, params = selected[row["model"]]
        from sklearn.base import clone
        model = pipeline(clone(reg).set_params(**params)).fit(development[FEATURES], development[TARGET])
        test_s = scores(test[TARGET], predict(model, test[FEATURES]))
        row.update({f"test_{k}": v for k, v in test_s.items()})
        row["selected_by_validation"] = row["model"] == winner
        print(row["model"], "test", test_s, flush=True)
        if row["model"] == winner:
            joblib.dump(model, output_dir / "crime_model_evaluation.joblib", compress=3)
    # 전년도 값을 그대로 쓰는 단순 기준 모델과 비교
    base_val = scores(val[TARGET], val[NUM[1]])
    base_test = scores(test[TARGET], test[NUM[1]])
    results.append({"model": "Baseline (previous year)", "default_validation_R2": base_val["R2"],
                    **{f"validation_{k}": v for k, v in base_val.items()},
                    **{f"test_{k}": v for k, v in base_test.items()},
                    "parameters": "{}", "selected_by_validation": False})
    pd.DataFrame(results).to_csv(output_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(trials).to_csv(output_dir / "tuning_results.csv", index=False, encoding="utf-8-sig")
    # 성능 평가 종료 후, 2026 예측용 모델은 알려진 2025까지 포함하여 학습
    reg, params = selected[winner]
    from sklearn.base import clone
    final = pipeline(clone(reg).set_params(**params)).fit(df[FEATURES], df[TARGET])
    joblib.dump(final, output_dir / "crime_model_2026.joblib", compress=3)
    print("Baseline test:", base_test)
    print("Final model:", winner)
    print("Saved to", output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("crime_ml_2021_2025.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run(args.input, args.output)
