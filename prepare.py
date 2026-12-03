import pandas as pd

from booking_data import TARGET, load_bookings, select_housing


AREA = "ПродаваемаяПлощадь"
DISCOUNT = "СкидкаНаКвартиру"
PRICE = "ФактическаяСтоимостьПомещения"
YES_NO = {"Нет": 0, "Да": 1}
PAYMENT = "ВариантОплаты"
PAYMENT_DETAIL = "ВариантОплатыДоп"
BINARY = {
    "ИсточникБрони": {"ручная": 0, "МП": 1},
    "ВременнаяБронь": YES_NO,
    "ТипСтоимости": {"Стоимость при 100% оплате": 0,
                     "Стоимость в рассрочку": 1},
    PAYMENT: {"Единовременная оплата": 0, "Оплата в рассрочку": 1},
    "СделкаАН": YES_NO,
    "ИнвестиционныйПродукт": YES_NO,
    "Привилегия": YES_NO,
}
NUMERIC = [AREA, "Этаж", "СтоимостьНаДатуБрони", DISCOUNT, PRICE]


def encode_fields(bookings):
    # Итог лида в CRM может стать известен уже после бронирования.
    data = bookings.drop(columns=["Статус лида (из CRM)"])
    dates = pd.to_datetime(data.pop("ДатаБрони"), format="%d.%m.%Y")
    data["ДеньБрони"] = (dates - pd.Timestamp("1970-01-01")).dt.days
    times = data.pop("ВремяБрони")
    data["СекундаБрони"] = pd.to_timedelta(times).dt.total_seconds()
    rooms = data["Тип"].str.strip().str.removesuffix("к")
    data["Тип"] = pd.to_numeric(rooms.str.replace(",", "."), errors="coerce")
    data[NUMERIC] = data[NUMERIC].apply(pd.to_numeric)
    data[PAYMENT_DETAIL] = data[PAYMENT_DETAIL].fillna(data[PAYMENT])
    for name, codes in BINARY.items():
        data[name] = data[name].map(codes)
    return data


def fill_fields(data):
    data = data.copy()
    data[DISCOUNT] = data[DISCOUNT].fillna(0)
    for name in ("Тип", AREA):
        data[name] = data[name].fillna(data[name].median())
    return data.dropna()


def prepare_bookings():
    bookings = select_housing(load_bookings())
    data = fill_fields(encode_fields(bookings))
    return pd.get_dummies(data, columns=["Город", PAYMENT_DETAIL], dtype=int)


if __name__ == "__main__":
    encoded = encode_fields(select_housing(load_bookings()))
    print("Пропуски после преобразования полей")
    missing = encoded.isna().sum()
    print(missing[missing.gt(0)].to_string())
    print("\nМедианы")
    print(encoded[["Тип", AREA]].median().to_string())
    data = prepare_bookings()
    print(f"После обработки осталось {len(data)} строк")
    print("Столбцов факторов:", len(data.columns) - 1)
    print("Пропусков:", data.isna().sum().sum())
    print("Типы после one-hot")
    print(data.dtypes.value_counts().to_string())
    print(data[TARGET].value_counts().sort_index().to_string())
