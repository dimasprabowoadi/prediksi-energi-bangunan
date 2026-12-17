import io
import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import streamlit as st
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.multivariate.multivariate_ols import _MultivariateOLS
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

st.set_page_config(
    page_title="Prediksi Efisiensi Energi Bangunan",
    page_icon="⚡",
    layout="wide",
)
sns.set_theme(style="white")
plt.rcParams["figure.dpi"] = 110

# ================= KONFIGURASI =================
DATA_PATH = "ENB2012_data.xlsx"

COL_NAMES = {
    "X1": "Relative_Compactness",
    "X2": "Surface_Area",
    "X3": "Wall_Area",
    "X4": "Roof_Area",
    "X5": "Overall_Height",
    "X6": "Orientation",
    "X7": "Glazing_Area",
    "X8": "Glazing_Area_Dist",
    "Y1": "Heating_Load",
    "Y2": "Cooling_Load",
}
FEATURE_COLS = list(COL_NAMES.values())[:8]
TARGET_COLS = list(COL_NAMES.values())[8:]
CONTINUOUS_COLS = [
    "Relative_Compactness",
    "Surface_Area",
    "Wall_Area",
    "Roof_Area",
    "Overall_Height",
    "Glazing_Area",
]
CATEGORICAL_COLS = ["Orientation", "Glazing_Area_Dist"]

# Ganti nilai di bawah ini dengan output grid_search.best_params_ dari Colab Anda
DEFAULT_RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
}


# ================= FUNGSI UTILITAS =================
def hitung_vif(X_df: pd.DataFrame) -> pd.DataFrame:
    Xc = sm.add_constant(X_df, has_constant="add")
    vif = [variance_inflation_factor(Xc.values, i + 1) for i in range(X_df.shape[1])]
    return pd.DataFrame({"Fitur": X_df.columns, "VIF": vif}).sort_values(
        "VIF", ascending=False
    ).reset_index(drop=True)


def evaluate_predictions(y_true_df: pd.DataFrame, y_pred_arr: np.ndarray, model_name: str, split_name: str):
    rows = []
    for i, t in enumerate(TARGET_COLS):
        rows.append(
            {
                "Model": model_name,
                "Data": split_name,
                "Target": t,
                "R2": r2_score(y_true_df[t], y_pred_arr[:, i]),
                "RMSE": float(np.sqrt(mean_squared_error(y_true_df[t], y_pred_arr[:, i]))),
                "MAE": mean_absolute_error(y_true_df[t], y_pred_arr[:, i]),
            }
        )
    return rows


@st.cache_data
def load_data(file_bytes: Optional[bytes], path: str) -> pd.DataFrame:
    if file_bytes is not None:
        df = pd.read_excel(io.BytesIO(file_bytes))
    else:
        df = pd.read_excel(path)
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    df.columns = df.columns.astype(str).str.strip()
    df = df.rename(columns=COL_NAMES)
    return df


@st.cache_resource
def build_pipeline_and_models(
    df_hash_key: tuple,
    file_bytes: Optional[bytes],
    path: str,
    n_estimators: int,
    max_depth: Optional[int],
    min_samples_split: int,
    min_samples_leaf: int,
):
    df = load_data(file_bytes, path)
    df_clean = df.dropna(subset=TARGET_COLS).drop_duplicates().reset_index(drop=True)

    X = df_clean[FEATURE_COLS]
    y = df_clean[TARGET_COLS]

    # Split 80% Train : 20% Test yang SAMA untuk Model 1 dan Model 2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Deteksi Outlier Univariate (1.5 x IQR pada X_train) ---
    outlier_report = []
    for col in CONTINUOUS_COLS:
        q1 = X_train[col].quantile(0.25)
        q3 = X_train[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        jml = int(((X_train[col] < lower) | (X_train[col] > upper)).sum())
        outlier_report.append(
            {
                "Fitur": col,
                "Min": round(float(X_train[col].min()), 2),
                "Max": round(float(X_train[col].max()), 2),
                "Batas_Bawah_IQR": round(float(lower), 2),
                "Batas_Atas_IQR": round(float(upper), 2),
                "Jumlah_Outlier": jml,
            }
        )
    df_outlier = pd.DataFrame(outlier_report)

    # --- Preprocessing Model 1 (One-Hot + StandardScaler) ---
    X_train_prep = X_train.copy()
    X_test_prep = X_test.copy()
    for col in CATEGORICAL_COLS:
        X_train_prep[col] = X_train_prep[col].astype(int)
        X_test_prep[col] = X_test_prep[col].astype(int)

    preprocessor_lr = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), CONTINUOUS_COLS),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL_COLS),
        ],
        verbose_feature_names_out=False,
    )

    X_train_lr = pd.DataFrame(
        preprocessor_lr.fit_transform(X_train_prep),
        columns=preprocessor_lr.get_feature_names_out(),
        index=X_train_prep.index,
    )
    X_test_lr = pd.DataFrame(
        preprocessor_lr.transform(X_test_prep),
        columns=preprocessor_lr.get_feature_names_out(),
        index=X_test_prep.index,
    )

    # Cek multikolinearitas sempurna
    max_diff_sa = float(
        (df_clean["Surface_Area"] - (df_clean["Wall_Area"] + 2 * df_clean["Roof_Area"])).abs().max()
    )

    # Buang Surface_Area & cek VIF awal
    X_train_m1 = X_train_lr.drop(columns=["Surface_Area"])
    vif_awal = hitung_vif(X_train_m1)

    dropped_vif = [{"Fitur": "Surface_Area", "Alasan": "Multikolinearitas sempurna (Wall + 2*Roof)", "VIF": np.inf}]
    while True:
        vif = hitung_vif(X_train_m1)
        if vif["VIF"].max() <= 10 or X_train_m1.shape[1] <= 1:
            break
        buang = vif.iloc[0]["Fitur"]
        dropped_vif.append(
            {"Fitur": buang, "Alasan": "VIF > 10", "VIF": round(float(vif.iloc[0]["VIF"]), 2)}
        )
        X_train_m1 = X_train_m1.drop(columns=[buang])

    cols_m1 = list(X_train_m1.columns)
    X_test_m1 = X_test_lr[cols_m1]
    vif_final = hitung_vif(X_train_m1)

    # Fitur kontinu yang lolos untuk Model 1 & uji Mahalanobis
    cont_m1 = [c for c in CONTINUOUS_COLS if c in cols_m1]
    Xc_mah = X_train[cont_m1]
    selisih = Xc_mah.values - Xc_mah.mean().values
    cov_mat = np.cov(Xc_mah.values, rowvar=False)
    cov_inv = np.linalg.pinv(cov_mat)
    d2 = np.einsum("ij,jk,ik->i", selisih, cov_inv, selisih)
    batas_chi2 = float(stats.chi2.ppf(0.999, df=len(cont_m1)))
    jml_outlier_mv = int((d2 > batas_chi2).sum())

    # --- Model 1: Regresi Linier Multivariat Berganda ---
    model_lr = LinearRegression()
    model_lr.fit(X_train_m1, y_train)

    koef = pd.DataFrame(model_lr.coef_.T, index=cols_m1, columns=TARGET_COLS)
    koef.loc["Intercept"] = model_lr.intercept_

    X_train_sm = sm.add_constant(X_train_m1, has_constant="add")
    hasil_ols = {t: sm.OLS(y_train[t], X_train_sm).fit() for t in TARGET_COLS}

    y_pred_lr_train = np.asarray(model_lr.predict(X_train_m1))
    y_pred_lr_test = np.asarray(model_lr.predict(X_test_m1))
    resid_train_lr = y_train - pd.DataFrame(y_pred_lr_train, columns=TARGET_COLS, index=y_train.index)

    # Uji Normalitas Residual (Shapiro-Wilk)
    hasil_normalitas = []
    for t in TARGET_COLS:
        r = resid_train_lr[t]
        stat_sw, p_sw = stats.shapiro(r)
        hasil_normalitas.append(
            {
                "Target": t,
                "Shapiro-Wilk (W)": round(float(stat_sw), 4),
                "p-value": float(p_sw),
                "Skewness": round(float(stats.skew(r)), 3),
                "Kurtosis": round(float(stats.kurtosis(r, fisher=False)), 3),
                "Kesimpulan": "Normal" if p_sw > 0.05 else "Tidak normal",
            }
        )

    # Uji Homoskedastisitas (Breusch-Pagan) & Independensi (Durbin-Watson)
    hasil_asumsi = []
    for t in TARGET_COLS:
        resid = hasil_ols[t].resid
        lm, lm_p, _, _ = het_breuschpagan(resid, X_train_sm)
        dw = durbin_watson(resid)
        hasil_asumsi.append(
            {
                "Target": t,
                "Breusch-Pagan (LM)": round(float(lm), 3),
                "p-value BP": float(lm_p),
                "Homoskedastisitas": "Terpenuhi" if lm_p > 0.05 else "Tidak terpenuhi",
                "Durbin-Watson": round(float(dw), 3),
            }
        )

    # Uji Multivariat
    r_target, p_r_target = stats.pearsonr(y_train["Heating_Load"], y_train["Cooling_Load"])
    n_obs, k_tgt = y_train.shape
    corr_mat = y_train.corr().values
    det_corr = max(float(np.linalg.det(corr_mat)), 1e-12)
    chi2_bart = -(n_obs - 1 - (2 * k_tgt + 5) / 6) * np.log(det_corr)
    df_bart = k_tgt * (k_tgt - 1) / 2
    p_bart = float(stats.chi2.sf(chi2_bart, df_bart))

    hasil_mv = _MultivariateOLS(y_train.values, X_train_sm.values).fit()
    L_semua = np.eye(X_train_sm.shape[1])[1:]
    tab_sim = hasil_mv.mv_test([("Semua fitur", L_semua, None, None)]).results["Semua fitur"]["stat"]
    df_simultan = pd.DataFrame(
        {
            "Statistik Uji": ["Wilks' Lambda", "Pillai's Trace"],
            "Nilai": [
                float(tab_sim.loc["Wilks' lambda", "Value"]),
                float(tab_sim.loc["Pillai's trace", "Value"]),
            ],
            "F": [
                float(tab_sim.loc["Wilks' lambda", "F Value"]),
                float(tab_sim.loc["Pillai's trace", "F Value"]),
            ],
            "p-value": [
                float(tab_sim.loc["Wilks' lambda", "Pr > F"]),
                float(tab_sim.loc["Pillai's trace", "Pr > F"]),
            ],
        }
    )
    df_simultan["Kesimpulan"] = np.where(
        df_simultan["p-value"] < 0.05, "Signifikan", "Tidak signifikan"
    )

    baris_mv_fitur = []
    for j, nama in enumerate(cols_m1):
        L_j = np.eye(X_train_sm.shape[1])[[j + 1]]
        t_stat = hasil_mv.mv_test([(nama, L_j, None, None)]).results[nama]["stat"]
        baris_mv_fitur.append(
            {
                "Fitur": nama,
                "Wilks' Lambda": round(float(t_stat.loc["Wilks' lambda", "Value"]), 4),
                "p-value": float(t_stat.loc["Wilks' lambda", "Pr > F"]),
            }
        )
    df_mv_fitur = pd.DataFrame(baris_mv_fitur)
    df_mv_fitur["Kesimpulan"] = np.where(
        df_mv_fitur["p-value"] < 0.05, "Signifikan", "Tidak signifikan"
    )

    # --- Model 2: Random Forest Multi-Output ---
    X_train_rf = X_train.copy()
    X_test_rf = X_test.copy()

    model_rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
    )
    model_rf.fit(X_train_rf, y_train)

    y_pred_rf_train = np.asarray(model_rf.predict(X_train_rf))
    y_pred_rf_test = np.asarray(model_rf.predict(X_test_rf))

    # Evaluasi Model 2 (Keseluruhan + per Target untuk cek overfitting)
    eval_rf_rows = []
    for name, y_tr, y_tr_p, y_te, y_te_p in [
        ("Keseluruhan", y_train, y_pred_rf_train, y_test, y_pred_rf_test),
        ("Heating_Load", y_train["Heating_Load"], y_pred_rf_train[:, 0], y_test["Heating_Load"], y_pred_rf_test[:, 0]),
        ("Cooling_Load", y_train["Cooling_Load"], y_pred_rf_train[:, 1], y_test["Cooling_Load"], y_pred_rf_test[:, 1]),
    ]:
        r2_tr = r2_score(y_tr, y_tr_p)
        r2_te = r2_score(y_te, y_te_p)
        eval_rf_rows.append(
            {
                "Target": name,
                "MAE_Train": round(mean_absolute_error(y_tr, y_tr_p), 4),
                "MAE_Test": round(mean_absolute_error(y_te, y_te_p), 4),
                "RMSE_Train": round(float(np.sqrt(mean_squared_error(y_tr, y_tr_p))), 4),
                "RMSE_Test": round(float(np.sqrt(mean_squared_error(y_te, y_te_p))), 4),
                "R2_Train": round(r2_tr, 4),
                "R2_Test": round(r2_te, 4),
                "Selisih_R2": round(r2_tr - r2_te, 4),
            }
        )
    eval_rf_df = pd.DataFrame(eval_rf_rows)

    fi_df = pd.DataFrame(
        {"Fitur": FEATURE_COLS, "Importance": model_rf.feature_importances_}
    ).sort_values("Importance", ascending=False).reset_index(drop=True)
    fi_df["Persentase (%)"] = (fi_df["Importance"] * 100).round(2)

    # --- Evaluasi Perbandingan Model 1 vs Model 2 ---
    nama_m1 = "Model 1 (Regresi Linier)"
    nama_m2 = "Model 2 (Random Forest)"
    eval_all = []
    eval_all.extend(evaluate_predictions(y_train, y_pred_lr_train, nama_m1, "Latih"))
    eval_all.extend(evaluate_predictions(y_test, y_pred_lr_test, nama_m1, "Uji"))
    eval_all.extend(evaluate_predictions(y_train, y_pred_rf_train, nama_m2, "Latih"))
    eval_all.extend(evaluate_predictions(y_test, y_pred_rf_test, nama_m2, "Uji"))
    df_eval = pd.DataFrame(eval_all)

    cek_overfit = df_eval.pivot_table(index=["Model", "Target"], columns="Data", values="R2")
    cek_overfit["Selisih R2"] = cek_overfit["Latih"] - cek_overfit["Uji"]

    return {
        "df_clean": df_clean,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "df_outlier": df_outlier,
        "X_train_m1": X_train_m1,
        "X_test_m1": X_test_m1,
        "X_train_rf": X_train_rf,
        "X_test_rf": X_test_rf,
        "max_diff_sa": max_diff_sa,
        "vif_awal": vif_awal,
        "dropped_vif": pd.DataFrame(dropped_vif),
        "vif_final": vif_final,
        "cont_m1": cont_m1,
        "batas_chi2": batas_chi2,
        "jml_outlier_mv": jml_outlier_mv,
        "preprocessor_lr": preprocessor_lr,
        "cols_m1": cols_m1,
        "model_lr": model_lr,
        "koef": koef,
        "hasil_ols": hasil_ols,
        "resid_train_lr": resid_train_lr,
        "y_pred_lr_test": y_pred_lr_test,
        "hasil_normalitas": pd.DataFrame(hasil_normalitas),
        "hasil_asumsi": pd.DataFrame(hasil_asumsi),
        "r_target": float(r_target),
        "p_r_target": float(p_r_target),
        "chi2_bart": float(chi2_bart),
        "df_bart": int(df_bart),
        "p_bart": p_bart,
        "df_simultan": df_simultan,
        "df_mv_fitur": df_mv_fitur,
        "model_rf": model_rf,
        "y_pred_rf_test": y_pred_rf_test,
        "eval_rf_df": eval_rf_df,
        "fi_df": fi_df,
        "df_eval": df_eval,
        "cek_overfit": cek_overfit,
        "nama_m1": nama_m1,
        "nama_m2": nama_m2,
    }


@st.cache_data
def run_cv_and_ttest(
    df_hash_key: tuple,
    file_bytes: Optional[bytes],
    path: str,
    cont_m1_tuple: tuple,
    n_estimators: int,
    max_depth: Optional[int],
    min_samples_split: int,
    min_samples_leaf: int,
):
    art = build_pipeline_and_models(
        df_hash_key, file_bytes, path, n_estimators, max_depth, min_samples_split, min_samples_leaf
    )
    X_tr_all = art["X_train_rf"].copy()
    for col in CATEGORICAL_COLS:
        X_tr_all[col] = X_tr_all[col].astype(int)
    y_tr_all = art["y_train"]

    prep_m1 = ColumnTransformer(
        [
            ("num", StandardScaler(), list(cont_m1_tuple)),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL_COLS),
        ]
    )
    nama_m1, nama_m2 = art["nama_m1"], art["nama_m2"]
    model_cv = {
        nama_m1: Pipeline([("prep", prep_m1), ("lr", LinearRegression())]),
        nama_m2: clone(art["model_rf"]),
    }

    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    baris = []
    for fold, (idx_tr, idx_va) in enumerate(kf.split(X_tr_all), start=1):
        X_tr, X_va = X_tr_all.iloc[idx_tr], X_tr_all.iloc[idx_va]
        y_tr, y_va = y_tr_all.iloc[idx_tr], y_tr_all.iloc[idx_va]
        for nama, mdl in model_cv.items():
            mdl.fit(X_tr, y_tr)
            pred = mdl.predict(X_va)
            for i, t in enumerate(TARGET_COLS):
                baris.append(
                    {
                        "Fold": fold,
                        "Model": nama,
                        "Target": t,
                        "R2": r2_score(y_va[t], pred[:, i]),
                        "RMSE": float(np.sqrt(mean_squared_error(y_va[t], pred[:, i]))),
                        "MAE": mean_absolute_error(y_va[t], pred[:, i]),
                    }
                )
    df_cv = pd.DataFrame(baris)
    ringkas = df_cv.groupby(["Model", "Target"])[["R2", "RMSE", "MAE"]].agg(["mean", "std"])

    hasil_t = []
    for t in TARGET_COLS:
        for metrik in ["R2", "RMSE", "MAE"]:
            a = df_cv[(df_cv["Model"] == nama_m1) & (df_cv["Target"] == t)].sort_values("Fold")[metrik].values
            b = df_cv[(df_cv["Model"] == nama_m2) & (df_cv["Target"] == t)].sort_values("Fold")[metrik].values
            stat_t, p_t = stats.ttest_rel(b, a)
            hasil_t.append(
                {
                    "Target": t,
                    "Metrik": metrik,
                    "Rata-rata M1": float(a.mean()),
                    "Rata-rata M2": float(b.mean()),
                    "Selisih (M2 - M1)": float((b - a).mean()),
                    "t": float(stat_t),
                    "p-value": float(p_t),
                    "Kesimpulan": "Signifikan" if p_t < 0.05 else "Tidak signifikan",
                }
            )
    return df_cv, ringkas, pd.DataFrame(hasil_t)


# ================= HEADER & INPUT DATA =================
st.title("Prediksi Efisiensi Energi Bangunan (Heating & Cooling Load)")
st.write(
    "Perbandingan **Model 1: Regresi Linier Multivariat Berganda** dan "
    "**Model 2: Random Forest Multi-Output** pada dataset `ENB2012_data.xlsx`."
)

file_bytes = None
if os.path.exists(DATA_PATH):
    st.sidebar.success(f"Dataset dimuat dari `{DATA_PATH}`")
else:
    st.sidebar.warning(f"File `{DATA_PATH}` tidak ditemukan di folder aplikasi.")
    uploaded = st.sidebar.file_uploader("Upload ENB2012_data.xlsx", type=["xlsx", "xls"])
    if uploaded is None:
        st.info(
            f"Letakkan file **`{DATA_PATH}`** di folder yang sama dengan `app.py`, "
            "atau unggah file tersebut lewat panel sidebar di sebelah kiri."
        )
        st.stop()
    file_bytes = uploaded.getvalue()

try:
    df = load_data(file_bytes, DATA_PATH)
except Exception as e:
    st.error(f"Gagal membaca file Excel: {e}")
    st.stop()

missing_cols = [c for c in FEATURE_COLS + TARGET_COLS if c not in df.columns]
if missing_cols:
    st.error(f"Kolom wajib berikut tidak ditemukan di dataset: {missing_cols}")
    st.stop()

# ================= SIDEBAR HYPERPARAMETER RF =================
st.sidebar.header("Parameter Random Forest")
rf_n_estimators = st.sidebar.selectbox(
    "n_estimators", [100, 200, 300], index=[100, 200, 300].index(DEFAULT_RF_PARAMS["n_estimators"])
)
max_depth_opts = ["None", "10", "15", "20"]
default_md_str = "None" if DEFAULT_RF_PARAMS["max_depth"] is None else str(DEFAULT_RF_PARAMS["max_depth"])
rf_max_depth_str = st.sidebar.selectbox(
    "max_depth", max_depth_opts, index=max_depth_opts.index(default_md_str)
)
rf_max_depth = None if rf_max_depth_str == "None" else int(rf_max_depth_str)
rf_min_split = st.sidebar.selectbox(
    "min_samples_split", [2, 5], index=[2, 5].index(DEFAULT_RF_PARAMS["min_samples_split"])
)
rf_min_leaf = st.sidebar.selectbox(
    "min_samples_leaf", [1, 2], index=[1, 2].index(DEFAULT_RF_PARAMS["min_samples_leaf"])
)

df_hash_key = (df.shape[0], df.shape[1], round(float(df[TARGET_COLS].sum().sum()), 4))
art = build_pipeline_and_models(
    df_hash_key, file_bytes, DATA_PATH, rf_n_estimators, rf_max_depth, rf_min_split, rf_min_leaf
)

# ================= TABS UTAMA =================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. EDA Dataset",
        "2. Preprocessing & Outlier",
        "3. Model 1: Regresi Linier",
        "4. Model 2: Random Forest",
        "5. Perbandingan & Uji CV",
        "6. Prediksi Interaktif",
    ]
)

# --- TAB 1: EDA ---
with tab1:
    st.subheader("Ringkasan Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Baris (Awal)", df.shape[0])
    c2.metric("Jumlah Kolom", df.shape[1])
    c3.metric("Baris Duplikat", int(df.duplicated().sum()))
    c4.metric("Baris Bersih (Split)", art["df_clean"].shape[0])

    st.write("**Preview 10 Baris Pertama**")
    st.dataframe(df.head(10))

    col_a, col_b = st.columns(2)
    with col_a:
        st.write("**Tipe Data, Missing Values & Nilai Unik**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Tipe Data": df.dtypes.astype(str),
                    "Missing Values": df.isnull().sum(),
                    "Nilai Unik": df.nunique(),
                }
            )
        )
    with col_b:
        st.write("**Statistik Deskriptif**")
        st.dataframe(df.describe().T.round(2))

    corr_pearson = df[FEATURE_COLS + TARGET_COLS].corr(method="pearson")
    corr_features = df[FEATURE_COLS].corr(method="pearson")
    corr_targets = df[TARGET_COLS].corr(method="pearson")
    corr_feat_target = corr_pearson.loc[FEATURE_COLS, TARGET_COLS]

    st.subheader("Heatmap Korelasi Keseluruhan (Pearson)")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    mask = np.triu(np.ones_like(corr_pearson, dtype=bool))
    sns.heatmap(
        corr_pearson, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", vmin=-1, vmax=1, center=0,
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
    )
    ax.set_title("Heatmap Korelasi Keseluruhan (Pearson)", fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Korelasi Antar Fitur & Fitur vs Target")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [2.2, 1]})
    mask_feat = np.triu(np.ones_like(corr_features, dtype=bool))
    sns.heatmap(
        corr_features, mask=mask_feat, annot=True, fmt=".2f",
        cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        square=True, linewidths=0.6, ax=axes[0], cbar_kws={"shrink": 0.85},
    )
    axes[0].set_title("Korelasi Antar Fitur (Multikolinearitas)", fontsize=11, fontweight="bold")
    sns.heatmap(
        corr_feat_target, annot=True, fmt=".2f",
        cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        linewidths=0.6, ax=axes[1], cbar_kws={"shrink": 0.85},
    )
    axes[1].set_title("Korelasi Fitur vs Target", fontsize=11, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Korelasi Antar Target (Heating Load vs Cooling Load)")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 1.5]})
    sns.heatmap(
        corr_targets, annot=True, fmt=".4f",
        cmap="coolwarm", vmin=-1, vmax=1, center=0,
        square=True, linewidths=1, ax=axes[0], cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("Korelasi Antar Target", fontsize=11, fontweight="bold")
    r_val = corr_targets.loc["Heating_Load", "Cooling_Load"]
    sns.regplot(
        data=df, x="Heating_Load", y="Cooling_Load",
        scatter_kws={"alpha": 0.5, "s": 25},
        line_kws={"color": "crimson", "linewidth": 2},
        ax=axes[1],
    )
    axes[1].set_title(f"Heating Load vs Cooling Load (r = {r_val:.4f})", fontsize=11, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# --- TAB 2: PREPROCESSING & OUTLIER ---
with tab2:
    st.subheader("Pembagian Data (80% Train : 20% Test)")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Data Train", art["X_train"].shape[0])
    p2.metric("Data Test", art["X_test"].shape[0])
    p3.metric("Fitur Model 1 (VIF ≤ 10)", art["X_train_m1"].shape[1])
    p4.metric("Fitur Model 2 (Asli)", art["X_train_rf"].shape[1])

    st.caption(
        "Catatan perbaikan dari notebook: Model 1 dan Model 2 kini sama-sama menggunakan "
        "`df_clean` (tanpa duplikat/target kosong) serta split `train_test_split(..., random_state=42)` yang sama."
    )

    st.subheader("Deteksi Outlier Univariat (Metode 1.5 × IQR pada Data Train)")
    st.dataframe(art["df_outlier"])
    total_out = int(art["df_outlier"]["Jumlah_Outlier"].sum())
    if total_out == 0:
        st.success("Tidak ditemukan outlier (0 outlier) pada seluruh fitur kontinu data train.")
    else:
        st.warning(f"Ditemukan total {total_out} nilai outlier pada fitur kontinu data train.")

    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5))
    axes = axes.flatten()
    for i, col in enumerate(CONTINUOUS_COLS):
        sns.boxplot(
            x=art["X_train"][col], ax=axes[i], color="steelblue",
            flierprops={"marker": "o", "markerfacecolor": "darkred", "markersize": 5},
        )
        axes[i].set_title(f"{col} (Train)", fontsize=10, fontweight="bold")
        axes[i].set_xlabel("")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Multikolinearitas Sempurna & Seleksi VIF (Model 1)")
    st.write(
        f"Selisih maksimum `|Surface_Area - (Wall_Area + 2 * Roof_Area)|` = **`{art['max_diff_sa']:.6f}`**"
    )
    vc1, vc2, vc3 = st.columns(3)
    with vc1:
        st.write("**VIF Awal (setelah buang Surface_Area)**")
        st.dataframe(art["vif_awal"].round(2))
    with vc2:
        st.write("**Fitur yang Dibuang**")
        st.dataframe(art["dropped_vif"])
    with vc3:
        st.write("**VIF Final (Model 1)**")
        st.dataframe(art["vif_final"].round(2))

    st.subheader("Deteksi Outlier Multivariat (Jarak Mahalanobis)")
    st.write(
        f"Fitur kontinu final: `{art['cont_m1']}` | "
        f"Batas Chi-kuadrat (p = 0.001, df = {len(art['cont_m1'])}): **`{art['batas_chi2']:.2f}`** | "
        f"Jumlah outlier multivariat: **`{art['jml_outlier_mv']}`**"
    )

# --- TAB 3: MODEL 1 ---
with tab3:
    st.subheader("Koefisien Model 1 (Regresi Linier Multivariat - Data Ter-scale)")
    st.dataframe(art["koef"].round(4))

    with st.expander("Lihat Summary Lengkap OLS (statsmodels)"):
        for t in TARGET_COLS:
            st.write(f"**Summary OLS: {t}**")
            st.text(art["hasil_ols"][t].summary().as_text())

    st.subheader("Uji Asumsi: Normalitas Residual")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for i, t in enumerate(TARGET_COLS):
        r = art["resid_train_lr"][t]
        sm.qqplot(r, line="s", ax=axes[i, 0])
        axes[i, 0].set_title(f"Q-Q Plot Residual: {t}")
        sns.histplot(r, kde=True, ax=axes[i, 1], color="steelblue")
        axes[i, 1].set_title(f"Histogram Residual: {t}")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(
        art["hasil_normalitas"].style.format({"p-value": "{:.2e}"})
    )

    st.subheader("Uji Asumsi: Homoskedastisitas, Linearitas & Independensi")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, t in enumerate(TARGET_COLS):
        fitted = art["hasil_ols"][t].fittedvalues
        resid = art["hasil_ols"][t].resid
        sns.residplot(
            x=fitted, y=resid, lowess=True, ax=axes[i],
            scatter_kws={"alpha": 0.5, "s": 20},
            line_kws={"color": "crimson", "linewidth": 2},
        )
        axes[i].set_title(f"Residual vs Prediksi: {t}")
        axes[i].set_xlabel("Nilai Prediksi")
        axes[i].set_ylabel("Residual")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(
        art["hasil_asumsi"].style.format({"p-value BP": "{:.2e}"})
    )

    st.subheader("Uji Multivariat")
    mc1, mc2 = st.columns(2)
    with mc1:
        st.metric("Korelasi Antar-Target (Pearson r)", f"{art['r_target']:.4f}")
        st.caption(f"p-value = {art['p_r_target']:.2e}")
    with mc2:
        st.metric("Bartlett's Sphericity Chi-Square", f"{art['chi2_bart']:.2f}")
        st.caption(f"df = {art['df_bart']} | p-value = {art['p_bart']:.2e}")

    st.write("**Uji Simultan Multivariat (Wilks' Lambda & Pillai's Trace)**")
    st.dataframe(
        art["df_simultan"].style.format({"Nilai": "{:.4f}", "F": "{:.2f}", "p-value": "{:.2e}"})
    )
    st.write("**Uji Multivariat per Fitur (Wilks' Lambda)**")
    st.dataframe(
        art["df_mv_fitur"].style.format({"Wilks' Lambda": "{:.4f}", "p-value": "{:.2e}"})
    )

# --- TAB 4: MODEL 2 ---
with tab4:
    st.subheader("Parameter Random Forest Aktif")
    st.json(
        {
            "n_estimators": rf_n_estimators,
            "max_depth": rf_max_depth,
            "min_samples_split": rf_min_split,
            "min_samples_leaf": rf_min_leaf,
            "random_state": 42,
        }
    )
    st.caption(
        "Ubah parameter lewat panel sidebar kiri atau langsung ubah `DEFAULT_RF_PARAMS` di `app.py` "
        "sesuai hasil `grid_search.best_params_` dari Google Colab Anda."
    )

    with st.expander("Opsional: Jalankan GridSearchCV (10-Fold) Langsung di Aplikasi"):
        st.warning("Proses ini menguji 48 kombinasi × 10 fold (480 fit) sehingga dapat memakan waktu beberapa menit.")
        if st.button("Mulai GridSearchCV"):
            with st.spinner("Sedang menjalankan GridSearchCV..."):
                param_grid = {
                    "n_estimators": [100, 200, 300],
                    "max_depth": [None, 10, 15, 20],
                    "min_samples_split": [2, 5],
                    "min_samples_leaf": [1, 2],
                }
                gs = GridSearchCV(
                    estimator=RandomForestRegressor(random_state=42),
                    param_grid=param_grid,
                    cv=10,
                    scoring="r2",
                    n_jobs=1,
                )
                gs.fit(art["X_train_rf"], art["y_train"])
                st.success(f"Selesai! Best CV R² = **{gs.best_score_:.4f}**")
                st.write("**Best Params:**")
                st.json(gs.best_params_)

    st.subheader("Evaluasi & Cek Overfitting (Random Forest)")
    st.dataframe(art["eval_rf_df"])

    st.subheader("Feature Importance & Plot Asli vs Prediksi")
    st.dataframe(art["fi_df"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.barplot(data=art["fi_df"], x="Importance", y="Fitur", color="steelblue", ax=axes[0])
    axes[0].set_title("Feature Importance (Random Forest)")
    for i, col in enumerate(TARGET_COLS):
        ax = axes[i + 1]
        sns.scatterplot(x=art["y_test"][col], y=art["y_pred_rf_test"][:, i], alpha=0.7, ax=ax)
        min_v, max_v = art["y_test"][col].min(), art["y_test"][col].max()
        ax.plot([min_v, max_v], [min_v, max_v], "r--")
        ax.set_title(f"Asli vs Prediksi: {col}")
        ax.set_xlabel("Nilai Asli")
        ax.set_ylabel("Prediksi")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# --- TAB 5: PERBANDINGAN & CV ---
with tab5:
    st.subheader("Evaluasi Kedua Model (Data Latih & Data Uji)")
    st.dataframe(art["df_eval"].round(4))

    st.subheader("Cek Overfitting: Selisih R² (Latih - Uji)")
    st.dataframe(art["cek_overfit"].round(4))

    st.subheader("Perbandingan 10-Fold Cross Validation & Paired t-test")
    with st.spinner("Menghitung 10-Fold Cross Validation..."):
        df_cv, ringkas_cv, df_ttest = run_cv_and_ttest(
            df_hash_key,
            file_bytes,
            DATA_PATH,
            tuple(art["cont_m1"]),
            rf_n_estimators,
            rf_max_depth,
            rf_min_split,
            rf_min_leaf,
        )

    st.write("**Ringkasan 10-Fold CV (Rata-rata & Simpangan Baku)**")
    st.dataframe(ringkas_cv.round(4))

    st.write("**Paired t-test Model 1 vs Model 2 (H₀: selisih rata-rata = 0, α = 0.05)**")
    st.dataframe(
        df_ttest.style.format(
            {
                "Rata-rata M1": "{:.4f}",
                "Rata-rata M2": "{:.4f}",
                "Selisih (M2 - M1)": "{:.4f}",
                "t": "{:.4f}",
                "p-value": "{:.2e}",
            }
        )
    )

    with st.expander("Lihat Skor Lengkap per Lipatan (10-Fold CV)"):
        st.dataframe(df_cv.round(4))

# --- TAB 6: PREDIKSI INTERAKTIF ---
with tab6:
    st.subheader("Simulasi Prediksi Beban Energi Bangunan")
    with st.form("form_prediksi"):
        col1, col2 = st.columns(2)
        inputs = {}
        with col1:
            for col in CONTINUOUS_COLS:
                col_min = float(df[col].min())
                col_max = float(df[col].max())
                col_med = float(df[col].median())
                step = 0.01 if col_max <= 2.0 else 0.5
                inputs[col] = st.number_input(
                    col,
                    min_value=col_min,
                    max_value=col_max,
                    value=col_med,
                    step=step,
                )
        with col2:
            for col in CATEGORICAL_COLS:
                opsi = sorted(art["X_train"][col].astype(int).unique().tolist())
                inputs[col] = st.selectbox(col, options=opsi)

        submit = st.form_submit_button("Prediksi")

    if submit:
        input_df = pd.DataFrame([inputs], columns=FEATURE_COLS)

        # Model 1: Regresi Linier
        input_prep = input_df.copy()
        for col in CATEGORICAL_COLS:
            input_prep[col] = input_prep[col].astype(int)
        input_lr = pd.DataFrame(
            art["preprocessor_lr"].transform(input_prep),
            columns=art["preprocessor_lr"].get_feature_names_out(),
        )[art["cols_m1"]]
        pred_lr = art["model_lr"].predict(input_lr)[0]

        # Model 2: Random Forest
        pred_rf = art["model_rf"].predict(input_df)[0]

        st.markdown("#### Hasil Prediksi")
        m1, m2 = st.columns(2)
        with m1:
            st.write("**Model 1: Regresi Linier Multivariat**")
            st.metric("Heating Load", f"{pred_lr[0]:.2f}")
            st.metric("Cooling Load", f"{pred_lr[1]:.2f}")
        with m2:
            st.write("**Model 2: Random Forest Multi-Output**")
            st.metric(
                "Heating Load",
                f"{pred_rf[0]:.2f}",
                delta=f"{pred_rf[0] - pred_lr[0]:+.2f} vs Regresi Linier",
            )
            st.metric(
                "Cooling Load",
                f"{pred_rf[1]:.2f}",
                delta=f"{pred_rf[1] - pred_lr[1]:+.2f} vs Regresi Linier",
            )

        comp_df = pd.DataFrame(
            {
                "Target": ["Heating_Load", "Cooling_Load", "Heating_Load", "Cooling_Load"],
                "Model": ["Regresi Linier", "Regresi Linier", "Random Forest", "Random Forest"],
                "Prediksi": [pred_lr[0], pred_lr[1], pred_rf[0], pred_rf[1]],
            }
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(data=comp_df, x="Target", y="Prediksi", hue="Model", ax=ax)
        ax.set_title("Perbandingan Hasil Prediksi Antar Model")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
