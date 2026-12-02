"""Train and evaluate a used Toyota Corolla asking-price model."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

DATA_URL = "https://gedeck.github.io/DS-6030/datasets/homework/ToyotaCorolla.csv.gz"
NUMERIC = ["Age_08_04", "KM", "HP", "Automatic"]
CATEGORICAL = ["Fuel_Type"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Price"
SEED = 42


def train(data_source, model_path):
    records = pd.read_csv(data_source, usecols=FEATURES + [TARGET])
    clean = records.dropna().drop_duplicates()
    print(f"Rows: {len(records)} original, {len(clean)} usable")

    x_train, x_test, y_train, y_test = train_test_split(
        clean[FEATURES], clean[TARGET], test_size=0.2, random_state=SEED
    )
    print(f"Split: {len(x_train)} training, {len(x_test)} test")

    candidates = [
        (LinearRegression(), {}),
        (DecisionTreeRegressor(max_depth=5, random_state=SEED), {}),
        (RandomForestRegressor(random_state=SEED), {}),
        (
            GradientBoostingRegressor(random_state=SEED),
            {
                "gradientboostingregressor__max_depth": [2, 3, 4],
                "gradientboostingregressor__n_estimators": [100, 200],
            },
        ),
    ]
    cv = KFold(n_splits=5)
    scores = {}

    for estimator, parameters in candidates:
        preprocessing = ColumnTransformer([
            ("numeric", StandardScaler(), NUMERIC),
            ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ])
        pipeline = make_pipeline(preprocessing, estimator)
        search = GridSearchCV(pipeline, parameters, cv=cv, scoring="r2")
        search.fit(x_train, y_train)
        scores[type(estimator).__name__] = search

    # Choose the model using training folds before consulting the test set.
    winner = max(scores, key=lambda name: scores[name].best_score_)
    print(f"{'Model':30} {'CV R2':>8} {'Test R2':>8} {'Test MAE (EUR)':>15}")
    for name, search in scores.items():
        predicted = search.predict(x_test)
        test_r2 = r2_score(y_test, predicted)
        test_mae = mean_absolute_error(y_test, predicted)
        print(f"{name:30} {search.best_score_:8.3f} {test_r2:8.3f} {test_mae:15,.0f}")

    selected = scores[winner]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected.best_estimator_, model_path)
    print(f"Selected: {winner} | settings: {selected.best_params_}")
    print(f"Saved to: {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DATA_URL, help="CSV or CSV.GZ path or URL")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("model.joblib"))
    args = parser.parse_args()
    train(args.data, args.output)
