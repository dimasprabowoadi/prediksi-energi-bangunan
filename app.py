import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Prediksi Heating & Cooling Load", layout="centered")

st.title("🏠 Prediksi Heating Load & Cooling Load")
st.write(
    "Aplikasi ini memprediksi kebutuhan energi pemanasan (Heating Load) dan "
    "pendinginan (Cooling Load) suatu bangunan menggunakan model Random Forest, "
    "berdasarkan dataset Energy Efficiency (ENB2012)."
)


@st.cache_resource
def load_model():
    df = pd.read_excel("ENB2012_data.xlsx")
    df.columns = [
        "Relative_Compactness", "Surface_Area", "Wall_Area", "Roof_Area",
        "Overall_Height", "Orientation", "Glazing_Area", "Glazing_Area_Dist",
        "Heating_Load", "Cooling_Load",
    ]
    X = df.drop(columns=["Heating_Load", "Cooling_Load"])
    y = df[["Heating_Load", "Cooling_Load"]]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(random_state=42)
    model.fit(X_train, y_train)
    return model


model = load_model()

st.header("Masukkan karakteristik bangunan")

col1, col2 = st.columns(2)

with col1:
    x1 = st.slider("Relative Compactness", 0.62, 0.98, 0.75, 0.01)
    x2 = st.slider("Surface Area (m²)", 514.5, 808.5, 650.0, 0.5)
    x3 = st.slider("Wall Area (m²)", 245.0, 416.5, 300.0, 0.5)
    x4 = st.slider("Roof Area (m²)", 110.25, 220.5, 150.0, 0.25)

with col2:
    x5 = st.slider("Overall Height (m)", 3.5, 7.0, 5.0, 0.5)
    x6 = st.selectbox("Orientation", [2, 3, 4, 5], index=0)
    x7 = st.slider("Glazing Area (m²)", 0.0, 0.4, 0.2, 0.05)
    x8 = st.selectbox("Glazing Area Distribution", [0, 1, 2, 3, 4, 5], index=0)

if st.button("Prediksi", type="primary"):
    input_df = pd.DataFrame(
        [[x1, x2, x3, x4, x5, x6, x7, x8]],
        columns=[
            "Relative_Compactness", "Surface_Area", "Wall_Area", "Roof_Area",
            "Overall_Height", "Orientation", "Glazing_Area", "Glazing_Area_Dist",
        ],
    )
    pred = model.predict(input_df)[0]

    c1, c2 = st.columns(2)
    c1.metric("Heating Load (kWh/m²)", f"{pred[0]:.2f}")
    c2.metric("Cooling Load (kWh/m²)", f"{pred[1]:.2f}")

st.caption("Model: Random Forest Regressor (multi-output) | Dataset: Tsanas & Xifara, ENB2012")
