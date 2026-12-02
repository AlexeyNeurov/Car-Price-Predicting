from io import BytesIO
from pathlib import Path
import pickle
import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent

RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner",
    "mileage", "engine", "max_power", "torque", "seats",
]
CATEGORICAL_COLUMNS = ["name", "fuel", "seller_type", "transmission", "owner", "seats"]


def clean_cars(data):
    """Разбираем единицы и переводим числовые столбцы в общий формат."""
    data = data.copy()
    units = {"mileage": r"kmpl|km/kg", "engine": "cc", "max_power": "bhp"}
    for column, unit in units.items():
        value = data[column].astype("string").str.replace(unit, "", case=False, regex=True)
        data[column] = pd.to_numeric(value.str.strip(), errors="coerce").astype(float)

    raw_torque = data["torque"].astype("string").str.lower().str.strip()
    parts = raw_torque.str.extract(r"^(\d+(?:\.\d+)?)(.*)$")
    torque = pd.to_numeric(parts[0], errors="coerce").astype(float)
    explicit_kgm = parts[1].str.match(r"\s*kgm", na=False)
    # В части строк единица подписана в конце, даже когда число уже в Н·м.
    suffix_kgm = parts[1].str.contains(r"\(kgm", na=False) & (torque < 70)
    data["torque"] = torque.where(~(explicit_kgm | suffix_kgm), torque * 9.80665)

    rpm_text = parts[1].str.replace(r"\([^)]*\)", "", regex=True)
    rpm_text = rpm_text.str.replace(",", "", regex=False)
    rpm_parts = rpm_text.str.extract(r"(?:@|\bat\b|/)\s*(\d+)(?:\s*([+]/-|[-~–—])\s*(\d+))?")
    rpm = pd.to_numeric(rpm_parts[0], errors="coerce").astype(float)
    upper = pd.to_numeric(rpm_parts[2], errors="coerce").astype(float)
    upper = upper.where(rpm_parts[1].ne("+/-"), rpm + upper)
    rpm = upper.fillna(rpm)
    data["max_torque_rpm"] = rpm.where(rpm.between(500, 10000))

    for column in ["year", "km_driven", "seats"]:
        data[column] = pd.to_numeric(data[column], errors="coerce").astype(float)
    return data.replace([np.inf, -np.inf], np.nan)


def categorical_features(data):
    data = data.copy()
    names = data["name"].astype("string").str.lower().str.split()
    data["name"] = names.str[0]
    for column in CATEGORICAL_COLUMNS:
        values = data[column].astype("string").str.strip()
        data[column] = values.replace("", pd.NA).fillna("unknown").astype(object)
    return data


def prepare_features(data, add_numbers=False, add_model=False):
    """Создаём те же признаки при обучении и при загрузке нового CSV."""
    missing = [column for column in RAW_COLUMNS if column not in data]
    if missing:
        raise ValueError(f"Не хватает столбцов: {', '.join(missing)}")
    raw = data[RAW_COLUMNS]
    clean = clean_cars(raw)
    features = categorical_features(clean)
    if add_numbers:
        year = clean["year"] - 2000
        power = clean["max_power"]
        liters = clean["engine"].where(clean["engine"] > 0) / 1000
        features["year_squared"] = year ** 2
        features["power_squared"] = power ** 2
        features["power_per_liter"] = power / liters
        features["log_km_driven"] = np.log1p(clean["km_driven"].where(clean["km_driven"] >= 0))
        features["year_power"] = year * power
    if add_model:
        names = raw["name"].astype("string").str.lower().str.split()
        features["car_model"] = names.str[:2].str.join(" ").replace("", pd.NA).fillna("unknown")
    return features


def load_model():
    with (ROOT / "model.pickle").open("rb") as file:
        return pickle.load(file)


def load_train():
    train = pd.read_csv(ROOT / "data" / "cars_train.csv")
    return train.drop_duplicates(subset=train.columns.drop("selling_price"))


def predict_csv(content, model_data):
    data = pd.read_csv(BytesIO(content), sep=None, engine="python", encoding="utf-8-sig")
    data.columns = data.columns.str.strip()
    missing = [column for column in model_data["input_columns"] if column not in data]
    if missing:
        raise ValueError(f"Не хватает столбцов: {', '.join(missing)}")
    if data.empty:
        raise ValueError("В CSV есть заголовок, но нет строк с машинами.")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories.*", module="sklearn.preprocessing._encoders")
        features = prepare_features(data, **model_data["feature_options"])
        predictions = model_data["model"].predict(features)
    return data.assign(predicted_price=predictions.round(0))


def show_eda(train):
    alt.data_transformers.disable_max_rows()
    price = alt.Chart(train[["selling_price"]]).mark_bar(color="#0A817B").encode(
        x=alt.X("selling_price:Q", title="Цена", bin=alt.Bin(maxbins=35)),
        y=alt.Y("count():Q", title="Число машин"),
        tooltip=[alt.Tooltip("count():Q", title="Число машин")],
    ).properties(title="Большинство машин в нижней части ценового диапазона", height=240)

    by_year = train.groupby("year", as_index=False)["selling_price"].median()
    years = alt.Chart(by_year).mark_line(point=True, color="#0A817B").encode(
        x=alt.X("year:O", title="Год выпуска", axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("selling_price:Q", title="Медианная цена"),
        tooltip=[alt.Tooltip("year:O", title="Год"), alt.Tooltip("selling_price:Q", title="Медиана", format=",.0f")],
    ).properties(title="Как меняется медианная цена по годам выпуска", height=240)

    st.altair_chart(price, use_container_width=True)
    st.altair_chart(years, use_container_width=True)
    box = alt.Chart(train[["transmission", "selling_price"]]).mark_boxplot(color="#0A817B").encode(
        x=alt.X("transmission:N", title="Коробка передач"),
        y=alt.Y("selling_price:Q", title="Цена, логарифмическая шкала", scale=alt.Scale(type="log")),
    ).properties(title="Разброс цен у машин с механикой и автоматом", height=240)
    st.altair_chart(box, use_container_width=True)


def show_prediction(train, model_data):
    sample = train[model_data["input_columns"]].head(3).to_csv(index=False).encode("utf-8")
    st.download_button("Скачать пример CSV", sample, "cars_example.csv", "text/csv")
    uploaded = st.file_uploader("Загрузите CSV с характеристиками машин", type="csv")
    if uploaded is None:
        return

    try:
        result = predict_csv(uploaded.getvalue(), model_data)
    except (ValueError, UnicodeError) as error:
        st.error(f"Не удалось прочитать данные: {error}")
        return

    nonpositive = (result["predicted_price"] <= 0).sum()
    if nonpositive:
        st.warning(f"Неположительных прогнозов — {nonpositive}. Для этих строк стоит проверить данные и оценить цену отдельно.")
    st.dataframe(result[["name", "year", "predicted_price"]], hide_index=True, use_container_width=True)
    st.download_button("Скачать прогнозы", result.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")


def show_weights(model_data):
    weights = model_data["weights"].sort_values(key=abs, ascending=False)
    st.caption("Для числовых признаков показано изменение цены при росте на одно стандартное отклонение. Для категорий — разница с опорной категорией при остальных равных.")
    data = weights.head(20).rename_axis("Признак").reset_index(name="Коэффициент")
    chart = alt.Chart(data).mark_bar().encode(
        y=alt.Y("Признак:N", sort=data["Признак"].tolist()),
        x=alt.X("Коэффициент:Q", title="Коэффициент модели"),
        color=alt.condition(alt.datum["Коэффициент"] >= 0, alt.value("#0A817B"), alt.value("#C75841")),
        tooltip=["Признак:N", alt.Tooltip("Коэффициент:Q", format=",.0f")],
    ).properties(height=460)
    st.altair_chart(chart, use_container_width=True)
    with st.expander("Все коэффициенты"):
        st.dataframe(weights.to_frame("Коэффициент"), use_container_width=True)


def main():
    st.set_page_config(page_title="Оценка стоимости автомобиля", layout="wide")
    train = st.cache_data(load_train)()
    model_data = st.cache_resource(load_model)()
    st.title("Оценка стоимости автомобиля")
    st.caption(f"Модель: {model_data['name']}. Все цены в единицах исходного датасета.")

    prediction_tab, eda_tab, weights_tab = st.tabs(["Прогноз", "Данные", "Коэффициенты"])
    with prediction_tab:
        show_prediction(train, model_data)
    with eda_tab:
        show_eda(train)
    with weights_tab:
        show_weights(model_data)


if __name__ == "__main__":
    main()
