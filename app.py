from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


BASE_YEAR = 2025
MODEL_PATH = Path("models/final_model.joblib")
CLEAN_PATH = Path("data/processed/assessments_clean.parquet")
GOOGLE_DRIVE_FILE_ID = "1L9dS2EvpYc3bawFhRf8xu-OIWEjrIaJr"


st.set_page_config(
    page_title="Calgary Home Value Checker",
    layout="wide",
)


@st.cache_resource
def load_model_package():
    ensure_model_file()
    return joblib.load(MODEL_PATH)


def ensure_model_file():
    if MODEL_PATH.exists():
        return

    import gdown

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={GOOGLE_DRIVE_FILE_ID}"
    gdown.download(url, str(MODEL_PATH), quiet=False)


@st.cache_data
def load_reference_data():
    if not CLEAN_PATH.exists():
        return pd.DataFrame()

    cols = [
        "land_size_sm",
        "year_of_construction",
        "building_age",
        "lat",
        "lon",
        "comm_name",
        "land_use_designation",
        "property_type",
        "sub_property_use",
        "assessed_value",
    ]
    return pd.read_parquet(CLEAN_PATH, columns=cols)


def sorted_options(series, fallback):
    if series is None or series.empty:
        return fallback
    return sorted(series.dropna().astype(str).unique().tolist())


def extract_encoded_values(feature_columns, column):
    prefix = f"{column}_"
    values = [
        col.replace(prefix, "", 1)
        for col in feature_columns
        if col.startswith(prefix)
    ]
    return sorted(values)


def normalize_category(value, column, feature_columns):
    encoded_col = f"{column}_{value}"
    other_col = f"{column}_OTHER"

    if encoded_col in feature_columns:
        return value
    if other_col in feature_columns:
        return "OTHER"
    return value


def add_engineered_features(df, land_size_median):
    df = df.copy()
    df["building_age"] = BASE_YEAR - df["year_of_construction"]
    df["log_land_size"] = np.log1p(df["land_size_sm"])
    df["is_newer_home"] = (df["building_age"] <= 10).astype(int)
    df["is_large_land"] = (df["land_size_sm"] >= land_size_median).astype(int)
    return df


def prepare_input(input_df, package, land_size_median):
    feature_columns = package["feature_columns"]
    numeric_features = package["numeric_features"]
    categorical_features = package["categorical_features"]
    scaler = package.get("scaler")

    model_input = add_engineered_features(input_df, land_size_median)

    for col in categorical_features:
        model_input[col] = model_input[col].astype(str).apply(
            lambda value: normalize_category(value, col, feature_columns)
        )

    model_input = model_input[numeric_features + categorical_features].copy()
    model_input = pd.get_dummies(
        model_input,
        columns=categorical_features,
        drop_first=True,
    )
    model_input = model_input.reindex(columns=feature_columns, fill_value=0)

    if scaler is not None:
        model_input[numeric_features] = scaler.transform(model_input[numeric_features])

    return model_input


def judge_listing_price(predicted_value, listing_price, threshold=0.10):
    diff_ratio = (listing_price - predicted_value) / predicted_value

    if diff_ratio <= -threshold:
        return "저렴", diff_ratio
    if diff_ratio >= threshold:
        return "비쌈", diff_ratio
    return "적정", diff_ratio


st.title("Calgary Home Value Checker")
st.caption(
    "Calgary 감정평가 데이터를 기반으로 예상 감정평가액과 입력 호가를 비교합니다."
)

try:
    with st.spinner("Loading model file..."):
        package = load_model_package()
except Exception as exc:
    st.error("모델 파일을 불러오지 못했습니다. Google Drive 공유 설정과 모델 파일 경로를 확인하세요.")
    st.exception(exc)
    st.stop()

model = package["model"]
feature_columns = package["feature_columns"]
performance = package.get("performance", pd.DataFrame())
ref_df = load_reference_data()

if ref_df.empty:
    st.warning("정제 데이터 파일이 없어 기본 입력값만 표시합니다.")

land_median = (
    float(ref_df["land_size_sm"].median())
    if not ref_df.empty
    else 450.0
)

comm_options = sorted_options(ref_df.get("comm_name"), ["OTHER"])
land_use_options = sorted_options(ref_df.get("land_use_designation"), ["R-G"])
property_type_options = sorted_options(ref_df.get("property_type"), ["LI"])
sub_use_options = sorted_options(ref_df.get("sub_property_use"), ["RE0110"])

known_comm = extract_encoded_values(feature_columns, "comm_name")
known_land_use = extract_encoded_values(feature_columns, "land_use_designation")
known_property_type = extract_encoded_values(feature_columns, "property_type")
known_sub_use = extract_encoded_values(feature_columns, "sub_property_use")

if known_comm:
    comm_options = sorted(set(comm_options).intersection(known_comm) | {"OTHER"})
if known_land_use:
    land_use_options = sorted(set(land_use_options).intersection(known_land_use) | {"OTHER"})
if known_property_type:
    property_type_options = sorted(set(property_type_options).intersection(known_property_type))
if known_sub_use:
    sub_use_options = sorted(set(sub_use_options).intersection(known_sub_use) | {"OTHER"})

left, right = st.columns(2)

with left:
    st.subheader("Property Inputs")
    land_size_sm = st.number_input("Land size (m²)", min_value=1.0, value=450.0, step=10.0)
    year_of_construction = st.number_input(
        "Year of construction",
        min_value=1800,
        max_value=BASE_YEAR,
        value=2000,
        step=1,
    )
    lat = st.number_input("Latitude", value=51.050000, step=0.01, format="%.6f")
    lon = st.number_input("Longitude", value=-114.070000, step=0.01, format="%.6f")

with right:
    st.subheader("Category Inputs")
    comm_name = st.selectbox("Community", comm_options)
    land_use_designation = st.selectbox("Land use designation", land_use_options)
    property_type = st.selectbox("Property type", property_type_options)
    sub_property_use = st.selectbox("Sub property use", sub_use_options)
    listing_price = st.number_input(
        "Listing price (CAD)",
        min_value=1.0,
        value=600000.0,
        step=10000.0,
    )

input_df = pd.DataFrame(
    [
        {
            "land_size_sm": land_size_sm,
            "year_of_construction": year_of_construction,
            "lat": lat,
            "lon": lon,
            "comm_name": comm_name,
            "land_use_designation": land_use_designation,
            "property_type": property_type,
            "sub_property_use": sub_property_use,
        }
    ]
)

if st.button("Predict", type="primary"):
    model_input = prepare_input(input_df, package, land_median)
    predicted_value = float(model.predict(model_input)[0])
    label, diff_ratio = judge_listing_price(predicted_value, listing_price)

    metric_cols = st.columns(3)
    metric_cols[0].metric("Predicted assessed value", f"CAD {predicted_value:,.0f}")
    metric_cols[1].metric("Listing price", f"CAD {listing_price:,.0f}")
    metric_cols[2].metric("Difference", f"{diff_ratio:+.1%}", label)

    if label == "저렴":
        st.success("입력 호가는 예측 감정평가액보다 10% 이상 낮아 상대적으로 저렴한 편입니다.")
    elif label == "비쌈":
        st.warning("입력 호가는 예측 감정평가액보다 10% 이상 높아 상대적으로 비싼 편입니다.")
    else:
        st.info("입력 호가는 예측 감정평가액의 ±10% 범위에 있어 적정 구간으로 분류됩니다.")

st.divider()

info_cols = st.columns(2)

with info_cols[0]:
    st.subheader("Model Info")
    st.write(f"Final selected model: **{package.get('best_model_name', 'Unknown')}**")
    st.write(f"Input feature count: **{len(feature_columns):,}**")

with info_cols[1]:
    st.subheader("Performance")
    if isinstance(performance, pd.DataFrame) and not performance.empty:
        st.dataframe(performance, use_container_width=True, hide_index=True)
    else:
        st.write("Performance table is not available in the saved model package.")

st.caption(
    "This app is for educational reference only. The prediction is based on Calgary assessed value data, "
    "not actual transaction prices or investment advice."
)



