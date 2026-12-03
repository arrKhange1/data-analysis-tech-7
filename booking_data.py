from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TARGET = "СледующийСтатус"
STATUS_CODES = {"Свободна": 0, "Продана": 1}


def load_bookings():
    return pd.read_csv(
        ROOT / "data" / "база.csv", sep=";", encoding="cp1251", decimal=","
    )


def select_housing(data):
    housing = data.loc[data["ВидПомещения"].eq("жилые помещения")]
    known = housing.loc[housing[TARGET].isin(STATUS_CODES)].copy()
    known[TARGET] = known[TARGET].map(STATUS_CODES).astype(int)
    return known.drop(columns=["УИД_Брони", "ВидПомещения"])


if __name__ == "__main__":
    raw = load_bookings()
    bookings = select_housing(raw)
    print(f"Исходный файл: {raw.shape[0]} строк, столбцов: {raw.shape[1]}")
    print("Жилые помещения:", raw["ВидПомещения"].eq("жилые помещения").sum())
    print("Жилые помещения с известным итогом:", len(bookings))
    print(bookings[TARGET].value_counts().sort_index().to_string())
