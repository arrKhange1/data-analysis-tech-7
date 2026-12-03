from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from booking_data import TARGET
from prepare import AREA, DISCOUNT, PRICE, prepare_bookings


SEED = 42


def add_features(data):
    data = data.copy()
    data["Цена за квадратный метр"] = data[PRICE] / data[AREA]
    # До скидки стоимость равна итоговой цене плюс предоставленная скидка.
    before_discount = data[PRICE] + data[DISCOUNT]
    data["Скидка в процентах"] = 100 * data[DISCOUNT] / before_discount
    return data


def split_bookings():
    data = add_features(prepare_bookings())
    y = data[TARGET]
    x = data.drop(columns=[TARGET])
    return train_test_split(x, y, test_size=0.25, random_state=SEED, stratify=y)


def normalization():
    return ColumnTransformer(
        [("discount", MinMaxScaler((-0.5, 0.5), clip=True), [DISCOUNT])],
        remainder=MinMaxScaler(clip=True),
    )


if __name__ == "__main__":
    x_train, x_test, y_train, y_test = split_bookings()
    print("Размеры выборок:", x_train.shape, x_test.shape)
    for name, target in [("Обучение", y_train), ("Тест", y_test)]:
        print(name, target.value_counts().sort_index().to_dict())
    print("Факторные признаки")
    print(", ".join(x_train.columns))
