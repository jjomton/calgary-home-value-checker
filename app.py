from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

try:
    import folium
    from streamlit_folium import st_folium
except Exception:
    folium = None
    st_folium = None


BASE_YEAR = 2025
CALGARY_CENTER = (51.0447, -114.0719)
MODEL_PATH = Path("models/final_model.joblib")
CLEAN_PATH = Path("data/processed/assessments_clean.parquet")
GOOGLE_DRIVE_FILE_ID = "1L9dS2EvpYc3bawFhRf8xu-OIWEjrIaJr"

st.set_page_config(page_title="Calgary Home Value Checker", layout="wide")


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
    return sorted(
        col.replace(prefix, "", 1)
        for col in feature_columns
        if col.startswith(prefix)
    )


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
    model_input = pd.get_dummies(model_input, columns=categorical_features, drop_first=True)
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


def nearest_property(ref_df, lat, lon):
    if ref_df.empty:
        return None

    distances = (ref_df["lat"].to_numpy() - lat) ** 2 + (ref_df["lon"].to_numpy() - lon) ** 2
    return ref_df.iloc[int(np.argmin(distances))]


def option_index(options, value):
    value = str(value)
    if value in options:
        return options.index(value)
    if "OTHER" in options:
        return options.index("OTHER")
    return 0


def money(value):
    return f"CAD {value:,.0f}"


try:
    with st.spinner("Loading local model..."):
        package = load_model_package()
except Exception as exc:
    st.error("모델 파일을 불러오지 못했습니다. models/final_model.joblib 파일을 확인하세요.")
    st.exception(exc)
    st.stop()

model = package["model"]
feature_columns = package["feature_columns"]
performance = package.get("performance", pd.DataFrame())
ref_df = load_reference_data()

land_median = float(ref_df["land_size_sm"].median()) if not ref_df.empty else 450.0

known_comm = extract_encoded_values(feature_columns, "comm_name")
known_land_use = extract_encoded_values(feature_columns, "land_use_designation")
known_property_type = extract_encoded_values(feature_columns, "property_type")
known_sub_use = extract_encoded_values(feature_columns, "sub_property_use")

comm_options = sorted(set(sorted_options(ref_df.get("comm_name"), ["OTHER"])).intersection(known_comm) | {"OTHER"}) if known_comm else ["OTHER"]
land_use_options = sorted(set(sorted_options(ref_df.get("land_use_designation"), ["R-G"])).intersection(known_land_use) | {"OTHER"}) if known_land_use else ["R-G"]
property_type_options = sorted(set(sorted_options(ref_df.get("property_type"), ["LI"])).intersection(known_property_type)) if known_property_type else ["LI"]
sub_use_options = sorted(set(sorted_options(ref_df.get("sub_property_use"), ["RE0110"])).intersection(known_sub_use) | {"OTHER"}) if known_sub_use else ["RE0110"]

st.title("Calgary Home Value Checker")
st.caption("지도에서 위치를 선택하고 매물 호가를 입력해 예상 감정평가액과 비교합니다.")

if "selected_lat" not in st.session_state:
    st.session_state.selected_lat = CALGARY_CENTER[0]
if "selected_lon" not in st.session_state:
    st.session_state.selected_lon = CALGARY_CENTER[1]

map_col, input_col = st.columns([1.35, 1.0], gap="large")

with map_col:
    st.subheader("1. Pick a Location")

    if folium is not None and st_folium is not None:
        m = folium.Map(
            location=[st.session_state.selected_lat, st.session_state.selected_lon],
            zoom_start=11,
            tiles="CartoDB positron",
        )
        folium.Marker(
            [st.session_state.selected_lat, st.session_state.selected_lon],
            tooltip="Selected property location",
            icon=folium.Icon(color="blue", icon="home", prefix="fa"),
        ).add_to(m)
        folium.CircleMarker(
            location=[st.session_state.selected_lat, st.session_state.selected_lon],
            radius=18,
            color="#2563eb",
            fill=True,
            fill_opacity=0.12,
        ).add_to(m)

        map_result = st_folium(m, height=520, use_container_width=True, returned_objects=["last_clicked"])
        if map_result and map_result.get("last_clicked"):
            click = map_result["last_clicked"]
            st.session_state.selected_lat = float(click["lat"])
            st.session_state.selected_lon = float(click["lng"])
            st.rerun()
    else:
        st.warning("지도 패키지가 없어 수동 좌표 입력 모드로 실행 중입니다.")

    coord_cols = st.columns(2)
    with coord_cols[0]:
        lat = st.number_input(
            "Latitude",
            value=float(st.session_state.selected_lat),
            step=0.001,
            format="%.6f",
            help="지도에서 선택한 위치의 위도입니다. 모델의 위치 변수로 사용됩니다.",
        )
    with coord_cols[1]:
        lon = st.number_input(
            "Longitude",
            value=float(st.session_state.selected_lon),
            step=0.001,
            format="%.6f",
            help="지도에서 선택한 위치의 경도입니다. 모델의 위치 변수로 사용됩니다.",
        )

    st.session_state.selected_lat = lat
    st.session_state.selected_lon = lon

nearby = nearest_property(ref_df, st.session_state.selected_lat, st.session_state.selected_lon)

if nearby is not None:
    default_land_size = float(nearby["land_size_sm"])
    default_year = int(nearby["year_of_construction"])
    default_comm = str(nearby["comm_name"])
    default_land_use = str(nearby["land_use_designation"])
    default_property_type = str(nearby["property_type"])
    default_sub_use = str(nearby["sub_property_use"])
    default_listing = float(nearby["assessed_value"]) * 1.05
else:
    default_land_size = 450.0
    default_year = 2000
    default_comm = "OTHER"
    default_land_use = land_use_options[0]
    default_property_type = property_type_options[0]
    default_sub_use = sub_use_options[0]
    default_listing = 600000.0

with input_col:
    st.subheader("2. Listing Details")
    listing_price = st.number_input(
        "Listing price (CAD)",
        min_value=1.0,
        value=float(round(default_listing / 1000) * 1000),
        step=10000.0,
        help="확인하려는 매물의 호가입니다. 예측 감정평가액과 비교해 저렴/적정/비쌈을 판단합니다.",
    )

    basic_cols = st.columns(2)
    with basic_cols[0]:
        land_size_sm = st.number_input(
            "Land size (m²)",
            min_value=1.0,
            value=float(max(default_land_size, 1.0)),
            step=10.0,
            help="토지 면적입니다. 단위는 제곱미터이며, 주택 가치에 영향을 줄 수 있는 주요 변수입니다.",
        )
    with basic_cols[1]:
        year_of_construction = st.number_input(
            "Year built",
            min_value=1800,
            max_value=BASE_YEAR,
            value=int(min(max(default_year, 1800), BASE_YEAR)),
            step=1,
            help="건축연도입니다. 앱 내부에서 건축연식으로 변환되어 모델 입력값으로 사용됩니다.",
        )

    with st.expander("Advanced property categories", expanded=False):
        comm_name = st.selectbox("Community", comm_options, index=option_index(comm_options, default_comm), help="Calgary의 커뮤니티/동네 이름입니다. 지역별 감정평가액 차이를 반영합니다.")
        land_use_designation = st.selectbox(
            "Land use designation",
            land_use_options,
            index=option_index(land_use_options, default_land_use),
            help="토지 이용 구분입니다. 주거 형태와 개발 가능성 등 토지의 성격을 나타냅니다.",
        )
        property_type = st.selectbox(
            "Property type",
            property_type_options,
            index=option_index(property_type_options, default_property_type),
            help="부동산 유형입니다. 데이터에서 분류한 주택/토지의 큰 유형을 의미합니다.",
        )
        sub_property_use = st.selectbox(
            "Sub property use",
            sub_use_options,
            index=option_index(sub_use_options, default_sub_use),
            help="세부 부동산 용도입니다. 주거용 안에서도 더 구체적인 용도/형태를 나타냅니다.",
        )

    input_df = pd.DataFrame(
        [
            {
                "land_size_sm": land_size_sm,
                "year_of_construction": year_of_construction,
                "lat": st.session_state.selected_lat,
                "lon": st.session_state.selected_lon,
                "comm_name": comm_name,
                "land_use_designation": land_use_designation,
                "property_type": property_type,
                "sub_property_use": sub_property_use,
            }
        ]
    )

    predict_clicked = st.button("Check Listing", type="primary", use_container_width=True)

    if predict_clicked:
        model_input = prepare_input(input_df, package, land_median)
        predicted_value = float(model.predict(model_input)[0])
        label, diff_ratio = judge_listing_price(predicted_value, listing_price)

        st.divider()
        st.metric("Predicted assessed value", money(predicted_value))
        st.metric("Listing price", money(listing_price), f"{diff_ratio:+.1%} vs prediction")

        if label == "저렴":
            st.success("저렴: 호가가 예측 감정평가액보다 10% 이상 낮습니다.")
        elif label == "비쌈":
            st.warning("비쌈: 호가가 예측 감정평가액보다 10% 이상 높습니다.")
        else:
            st.info("적정: 호가가 예측 감정평가액의 ±10% 범위에 있습니다.")

st.divider()

info_cols = st.columns([1, 1])
with info_cols[0]:
    st.subheader("Model Info")
    st.write(f"Final selected model: **{package.get('best_model_name', 'Unknown')}**")
    st.write(f"Input feature count: **{len(feature_columns):,}**")

with info_cols[1]:
    st.subheader("Performance")
    if isinstance(performance, pd.DataFrame) and not performance.empty:
        st.dataframe(performance.head(6), use_container_width=True, hide_index=True)
    else:
        st.write("Performance table is not available in the saved model package.")

st.caption(
    "Educational reference only. The model predicts Calgary assessed value, not actual transaction price or investment advice."
)

