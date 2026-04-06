from pathlib import Path

import joblib
from loguru import logger
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import typer

from srp_dyno_classifier.config import INTERIM_DATA_DIR, MODELS_DIR, PROCESSED_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    input_path: Path = INTERIM_DATA_DIR / "dataset_labeled.csv",
    output_path: Path = PROCESSED_DATA_DIR,
    scaler_path: Path = MODELS_DIR / "std_scaler.pkl",
    encoder_path: Path = MODELS_DIR / "label_encoder.pkl",
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:

    logger.info(f"Извлечение признаков из {input_path.name}.")
    try:
        df = pd.read_csv(input_path, index_col=0)
    except FileNotFoundError:
        logger.error(f"Файл не найден: {input_path}")
    except Exception as e:
        logger.error(f"Ошибка открытия файла {input_path}: {e}")
        return

    feature_cols = [c for c in df.columns if c.startswith("load_")]

    if not feature_cols:
        logger.error("Не найдено признаков (колонки load_*)")
        return

    X = df[feature_cols].to_numpy()
    y_raw = df["state"].to_numpy()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    scaler = StandardScaler()
    X_normalized = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_normalized, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    logger.info(f"Train: {X_train.shape[0]} образцов")
    logger.info(f"Test: {X_test.shape[0]} образцов")

    joblib.dump(X_train, output_path / "X_train.pkl")
    joblib.dump(X_test, output_path / "X_test.pkl")
    joblib.dump(y_train, output_path / "y_train.pkl")
    joblib.dump(y_test, output_path / "y_test.pkl")
    joblib.dump(scaler, scaler_path)
    joblib.dump(label_encoder, encoder_path)

    pd.DataFrame(X_train, columns=feature_cols).to_csv(
        output_path / "X_train.csv", index=False,
    )
    pd.DataFrame({"label": y_train}).to_csv(
        output_path / "y_train.csv", index=False,
    )
    logger.success(f"Файлы сохранены в {output_path}")


if __name__ == "__main__":
    app()
