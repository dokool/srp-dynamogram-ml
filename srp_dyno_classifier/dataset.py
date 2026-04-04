"""Модуль для обработки данных динамограмм ШГН.

Данный модуль предназначен для загрузки, парсинга и предобработки данных
динамограмм штанговых глубинных насосов (ШГН), экспортированных из
СУБД Borland Paradox в формат XML.

Модуль является частью дипломной работы на тему:
«Классификация динамограмм ШГН средствами машинного обучения»
направление: «Цифровые технологии и защита информации»

Автор: Муратов Владислав
Год: 2026
"""
import base64
from pathlib import Path
import struct

from loguru import logger
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from tqdm import tqdm
import typer

from srp_dyno_classifier.config import INTERIM_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    input_path: Path = RAW_DATA_DIR / "XMLs",
    output_path: Path = INTERIM_DATA_DIR / "dataset.csv",
    n_points: int = 200,
) -> None:
    """_summary_.

    :param Path input_path: _description_, defaults to RAW_DATA_DIR/"XMLs"
    :param Path output_path: _description_, defaults to INTERIM_DATA_DIR/"dataset.csv"
    :param int n_points: _description_, defaults to 200
    """
    logger.info("Processing dataset...")

    xml_files = list(input_path.glob("*.xml"))

    logger.info(f"Found {len(xml_files)} xml files.")

    all_records = []

    for xml_file in tqdm(xml_files):
        try:
            xml_df = pd.read_xml(xml_file, xpath="//ROW")
        except ValueError as e:
            logger.error(f"Ошибка в файле {xml_file}: {e}")

        logger.info(f"{xml_file.name} имеет {len(xml_df)} записей скважин.")

        xml_df["load_raw"] = xml_df["DinamSkvB"].apply(_decode_dinamogram_data)
        xml_df["load_norm"] = xml_df["load_raw"].apply(
            lambda x: _normalize_dinamogram_points_to_200(x, n_points),
        )

        # Фильтруем успешные записи
        valid_df = xml_df[xml_df["load_norm"].notna()].copy()

        if valid_df.empty:
            logger.warning(f"Файл {xml_file.name} не имеет валидных записей")
            continue

        # Добавляем метаданные
        valid_df["xml_file"] = xml_file.name
        valid_df["state"] = None
        valid_df["n_original_points"] = valid_df["load_raw"].apply(len)

        # Разворачиваем нормализованную нагрузку в отдельные колонки
        load_cols = [f"load_{i}" for i in range(n_points)]
        load_expanded = pd.DataFrame(
            valid_df["load_norm"].tolist(),
            columns=load_cols,
            index=valid_df.index,
        )

        # Объединяем метаданные и признаки
        result_df = pd.concat(
            [valid_df[["state", "xml_file", "NSkvc", "NKustc", "DateWork", "n_original_points"]],
                load_expanded],
            axis=1,
        )

        all_records.append(result_df)

    final_df = pd.concat(all_records, ignore_index=True)
    final_df.to_csv(output_path, encoding="utf-8-sig")

    logger.success(f"Сохранено {len(final_df)} записей в {output_path}")


def _decode_dinamogram_data(dinamogram_bytes: str) -> np.ndarray[float]:
    """Декодирует строку из байтов в массив чисел float.

    :param str input: байт строка нагрузок динамограммы
    :return np.ndarray[float]: одномерный массив numpy из нагрузок
    """
    binary = base64.b64decode(dinamogram_bytes)

    # Парсим как float32 little-endian
    values = struct.unpack(f"<{len(binary)//4}f", binary)

    return np.array(values)


def _normalize_dinamogram_points_to_200(
    load: np.ndarray[float],
    n_points: int = 200,
) -> np.ndarray[float]:
    """Интерполирует нагрузки динамограммы к 200 значениям.

    :param np.ndarray[float] load: одномерный массив numpy из нагрузок
    :param int n_points: количество точек после интерполяции, defaults to 200
    """
    load = np.asarray(load, dtype=float)
    n_original = len(load)

    # Создаём исходную ось X
    x_original = np.arange(n_original)

    # Создаём целевую ось X
    x_new = np.linspace(0, n_original - 1, n_points)

    # Интерполяция
    f = interp1d(x_original, load, kind="cubic",
                 fill_value="extrapolate", bounds_error=False)

    return f(x_new)


if __name__ == "__main__":
    app()
