import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ===============================
# TITLE
# ===============================
st.set_page_config(page_title="Sepsis Predictor", layout="wide")
st.title("🏥 AI Early Sepsis Prediction System (Advanced)")

# ===============================
# LOAD DATA (LIMIT FOR SPEED)
# ===============================
try:
    df = pd.read_csv("sepsis.csv", sep=",", engine="python")
    df = df.head(3000)   # limit data
    st.success("✅ Dataset Loaded")
except:
    st.error("❌ Dataset error")
    st.stop()

# ===============================
# CLEAN DATA
# ===============================
df = df.replace("None", pd.NA)
df = df.apply(pd.to_numeric, errors='coerce')
df = df.fillna(df.mean())

# ===============================
# REQUIRED FEATURES
# ===============================
features = ['HR', 'Temp', 'Resp', 'SBP', 'O2Sat', 'MAP']

if not all(col in df.columns for col in features):
    st.error("❌ Required columns missing!")
    st.stop()

df = df[features].copy()

# ===============================
# CREATE TARGET (SMART LOGIC)
# ===============================
df['SepsisLabel'] = (
    (df['HR'] > 100) |
    (df['Temp'] > 38) |
    (df['Resp'] > 22) |
    (df['SBP'] < 90) |
    (df['O2Sat'] < 92) |
    (df['MAP'] < 65)
).astype(int)

# ===============================
# MODEL
# ===============================
X = df[features]
y = df['SepsisLabel']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier(n_estimators=120)
model.fit(X_train, y_train)

st.success("✅ Model Ready")

# ===============================
# INPUT UI
# ===============================
st.header("🧾 Enter Patient Details")

col1, col2, col3 = st.columns(3)

with col1:
    hr = st.slider("Heart Rate", 40, 150, 80)
    temp = st.slider("Temperature", 30, 45, 37)

with col2:
    resp = st.slider("Respiration Rate", 10, 40, 16)
    sbp = st.slider("Systolic BP", 60, 180, 110)

with col3:
    o2 = st.slider("Oxygen Saturation", 70, 100, 98)
    mapv = st.slider("MAP", 40, 120, 75)

# ===============================
# PREDICTION
# ===============================
if st.button("🔮 Predict Sepsis Risk"):

    input_data = pd.DataFrame({
        'HR': [hr],
        'Temp': [temp],
        'Resp': [resp],
        'SBP': [sbp],
        'O2Sat': [o2],
        'MAP': [mapv]
    })

    pred = model.predict(input_data)[0]

    st.subheader("🧠 Prediction Result")

    if pred == 1:
        st.error("⚠ HIGH RISK OF SEPSIS")
    else:
        st.success("✅ LOW RISK")

# ===============================
# GRAPH
# ===============================
st.subheader("📊 Data Visualization")
st.line_chart(df)