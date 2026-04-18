from pathlib import Path

import joblib
from loguru import logger
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import typer

from srp_dyno_classifier.config import INTERIM_DATA_DIR, MODELS_DIR, PROCESSED_DATA_DIR

app = typer.Typer()

CLASS_MAPPING = {
    "Утечки в нагнетательном клапане": "valve_leak_discharge",
    "Утечки в BМТ в нагнетательном клапане": "valve_leak_discharge",
    "Утечки во всасывающем клапане": "valve_leak_suction",
    "Утечки в HМТ во всасывающем клапане": "valve_leak_suction",
    # Остальные остаются без изменений
    "Влияние газа": "gas",
    "Возможен обрыв штанг, либо фонтанирование": "rod_break",
    "Высокая посадка, либо заедание плунжера в ВМТ": "plunger_jam_vmt",
    "Выход плунжера из насоса": "plunger_exit",
    "Заедание плунжера в конце хода": "plunger_jam_end",
    "Недостаточный приток": "low_inflow",
    "Низкая посадка, либо заедание плунжера в НМТ": "plunger_jam_nmt",
    "Норма": "normal",
    "Отложения парафина": "paraffin",
    "Поздний спад нагнетательного клапана": "valve_late_drop",
    "Прихват плунжера": "plunger_stick",
}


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


@app.command()
def unite_classes(
    data_dir: Path = PROCESSED_DATA_DIR,
    model_dir: Path = MODELS_DIR,
    overwrite: bool = False,
) -> None:
    """Объединение классов клапанов в уже подготовленных метках."""
    logger.info("Загрузка текущих меток и энкодера...")
    y_train = joblib.load(data_dir / "y_train.pkl")
    y_test = joblib.load(data_dir / "y_test.pkl")
    le_old = joblib.load(model_dir / "label_encoder.pkl")

    y_train_str = le_old.inverse_transform(y_train)
    y_test_str = le_old.inverse_transform(y_test)

    logger.info("Применение маппинга классов...")
    y_train_merged_str = [CLASS_MAPPING.get(lbl, lbl) for lbl in y_train_str]
    y_test_merged_str = [CLASS_MAPPING.get(lbl, lbl) for lbl in y_test_str]

    # Fit на объединении train+test, чтобы избежать ошибки "unseen label"
    all_merged_labels = sorted(list(set(y_train_merged_str) | set(y_test_merged_str)))
    le_new = LabelEncoder()
    le_new.fit(all_merged_labels)

    y_train_merged_num = le_new.transform(y_train_merged_str)
    y_test_merged_num = le_new.transform(y_test_merged_str)

    logger.info(f"Было классов: {len(le_old.classes_)} -> Стало: {len(le_new.classes_)}")
    logger.info(f"Новые классы: {le_new.classes_}")

    suffix = "_merged" if not overwrite else ""
    out_train = data_dir / f"y_train{suffix}.pkl"
    out_test = data_dir / f"y_test{suffix}.pkl"
    out_le = model_dir / f"label_encoder{suffix}.pkl"

    joblib.dump(y_train_merged_num, out_train)
    joblib.dump(y_test_merged_num, out_test)
    joblib.dump(le_new, out_le)

    logger.success(f"Сохранено:\n  - {out_train.name}\n  - {out_test.name}\n  - {out_le.name}")

if __name__ == "__main__":
    app()
