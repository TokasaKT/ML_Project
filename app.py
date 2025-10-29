# ==========================================
# 🌙 Sleep Quality Prediction Web App (v2)
# ==========================================
import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# --------------------------
# 🎯 Page Config
# --------------------------
st.set_page_config(page_title="Sleep Quality Predictor", page_icon="😴", layout="centered")

st.title("🛏️ Sleep Quality Prediction App")
st.markdown("""
Predict your **sleep quality** using your daily activity and physiological data.  
The web will compare two models :
- ⚡ **XGBoost Classifier**
- 🌲 **Balanced Random Forest Classifier**
""")

# --------------------------
# 🧠 Load Models
# --------------------------
@st.cache_resource
def load_models():
    with open('model_xgboost_cls.pkl', 'rb') as f:
        xgb_model = pickle.load(f)
    with open('model_balanced_random_forest_cls.pkl', 'rb') as f:
        brf_model = pickle.load(f)
    return xgb_model, brf_model

xgb_model, brf_model = load_models()

# --------------------------
# 📂 Upload CSV
# --------------------------
st.subheader("📤 Upload Your CSV File")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    # Read CSV
    df = pd.read_csv(uploaded_file)
    st.success("✅ File uploaded successfully!")
    st.write("### 📊 Raw Input Preview")
    st.dataframe(df.head())

    # --------------------------
    # 🧹 Data Preprocessing
    # --------------------------
    st.subheader("🧹 Data Preprocessing...")

    # st.write(f"Initial shape: {df.shape}")
    # st.write(f"NaN values before cleaning: {df.isnull().sum().sum()}")

    # Drop columns with >40% missing values
    missing = df.isnull().sum().sort_values(ascending=False)
    threshold = 0.4
    cols_to_drop = missing[missing > threshold * len(df)].index
    df = df.drop(columns=cols_to_drop)
    # st.write(f"Columns dropped (>{threshold*100:.0f}% NaN): {len(cols_to_drop)}")

    # Impute missing numeric values with median
    numeric_cols = df.select_dtypes(include=np.number).columns
    imputer = SimpleImputer(strategy='median')
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

    # Drop ID and target-related columns
    id_cols = ['pid', 'date', 'date_', 'Unnamed: 0']
    target_related_col = [
        'f_slp:fitbit_sleep_summary_rapids_avgefficiencymain:allday',
        'f_slp:fitbit_sleep_summary_rapids_avgefficiencymain_norm:allday',
        'f_slp:fitbit_sleep_summary_rapids_sumdurationasleepmain_norm:allday',
        'f_slp:fitbit_sleep_summary_rapids_sumdurationasleepmain:allday'
    ]
    existing_drop_cols = [c for c in id_cols + target_related_col if c in df.columns]
    df = df.drop(columns=existing_drop_cols, errors='ignore')

    # st.write(f"Shape after preprocessing: {df.shape}")
    # st.write(f"Remaining NaN values: {df.isnull().sum().sum()}")
    st.dataframe(df.head())

    # --------------------------
    # ⚙️ Align with model features
    # --------------------------
    missing_cols = set(xgb_model.feature_names_in_) - set(df.columns)
    for col in missing_cols:
        df[col] = 0
    df = df[xgb_model.feature_names_in_]

    st.write("✅ Data ready for prediction.")

    # --------------------------
    # 🔮 Prediction
    # --------------------------
    if st.button("🔮 Predict Sleep Quality"):
        with st.spinner("Running models... please wait ⏳"):
            preds_xgb = xgb_model.predict(df)
            preds_brf = brf_model.predict(df)

        labels = {2: '🟢 Good Quality', 1: '🟠 Medium Quality', 0: '🔴 Poor Quality'}
        results = pd.DataFrame({
            "⚡ XGBoost Prediction": [labels.get(p, "Unknown") for p in preds_xgb],
            "🌲 Balanced RF Prediction": [labels.get(p, "Unknown") for p in preds_brf]
        })

        st.subheader("🧾 Prediction Results (first 10 rows)")
        st.dataframe(results.head(10), use_container_width=True)

        # --------------------------
        # 📈 Compare Model Performance
        # --------------------------
        st.subheader("📊 Model Comparison (Training Performance)")
        perf = pd.DataFrame({
            'Model': ['XGBoost', 'Balanced Random Forest'],
            'Accuracy': [0.93, 0.91],   # example training values
            'F1_macro': [0.68, 0.70]
        })
        st.dataframe(perf, use_container_width=True)
        st.bar_chart(perf.set_index('Model'))

        # --------------------------
        # 🌙 Summary
        # --------------------------
        st.info("""
        ✅ **Interpretation:**
        - *Good* : Excellent recovery and consistent sleep patterns  
        - *Medium* : Moderate quality, possible disturbances or short sleep duration  
        - *Poor* : Low efficiency, fragmented sleep or insufficient duration  
        """)

        # --------------------------
        # 💾 Optional: Download results
        # --------------------------
        csv = results.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="💾 Download Predictions as CSV",
            data=csv,
            file_name="sleep_quality_predictions.csv",
            mime="text/csv"
        )

else:
    st.info("👆 Please upload your CSV file to start preprocessing and prediction.")

# --------------------------
# 🧾 Footer
# --------------------------
st.markdown("---")
st.caption("Machine Learning Mini Project 1/2568 🌙 | Developed by Toon & Tokasa")
