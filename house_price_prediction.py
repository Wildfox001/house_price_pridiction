from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "House Price Prediction Dataset.csv"
MODEL_PATH = BASE_DIR / "house_price_model.pkl"
TARGET_COLUMN = "Price"
DROP_COLUMNS = ["Id"]


def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    return pd.read_csv(csv_path)


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def save_model(model: Pipeline, model_path: Path) -> None:
    with model_path.open("wb") as file:
        pickle.dump(model, file)


def get_float_input(prompt: str) -> float:
    while True:
        try:
            return float(input(prompt).strip())
        except ValueError:
            print("Please enter a valid number.")


def get_int_input(prompt: str) -> int:
    while True:
        try:
            return int(input(prompt).strip())
        except ValueError:
            print("Please enter a valid integer.")


def get_choice_input(
    prompt: str,
    valid_options: list[str],
    aliases: dict[str, str] | None = None,
) -> str:
    normalized_map = {option.lower(): option for option in valid_options}
    if aliases:
        normalized_map.update({key.lower(): value for key, value in aliases.items()})
    while True:
        value = input(prompt).strip()
        if value.lower() in normalized_map:
            return normalized_map[value.lower()]
        print(f"Please choose one of: {', '.join(valid_options)}")


def collect_user_input() -> pd.DataFrame:
    print("\nEnter house details for price prediction:")

    area = get_float_input("Area (in square feet): ")
    bedrooms = get_int_input("Bedrooms: ")
    bathrooms = get_int_input("Bathrooms: ")
    floors = get_int_input("Floors: ")
    year_built = get_int_input("Year built: ")
    location = get_choice_input(
        "Location (Downtown/Suburban/Urban/Rural): ",
        ["Downtown", "Suburban", "Urban", "Rural"],
        aliases={"Suburb": "Suburban"},
    )
    condition = get_choice_input(
        "Condition (Excellent/Good/Fair/Poor): ",
        ["Excellent", "Good", "Fair", "Poor"],
    )
    garage = get_choice_input(
        "Garage (Yes/No): ",
        ["Yes", "No"],
    )

    return pd.DataFrame(
        [
            {
                "Area": area,
                "Bedrooms": bedrooms,
                "Bathrooms": bathrooms,
                "Floors": floors,
                "YearBuilt": year_built,
                "Location": location,
                "Condition": condition,
                "Garage": garage,
            }
        ]
    )


def main() -> None:
    df = load_data(DATASET_PATH)

    X = df.drop(columns=[TARGET_COLUMN] + DROP_COLUMNS, errors="ignore")
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    pipeline = build_pipeline(X)
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("House Price Prediction Model")
    print(f"Dataset shape: {df.shape}")
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")
    print(f"Mean Absolute Error: {mae:.2f}")
    print(f"R^2 Score: {r2:.4f}")

    user_house = collect_user_input()
    predicted_price = pipeline.predict(user_house)[0]

    print("\nPredicted house price")
    print(user_house.to_string(index=False))
    print(f"Estimated price: {predicted_price:.2f}")

    save_model(pipeline, MODEL_PATH)
    print(f"\nSaved trained model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
