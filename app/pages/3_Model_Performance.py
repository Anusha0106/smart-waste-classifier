import os
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "outputs")

st.title("📈 Model Performance")

st.subheader("Algorithm comparison")
comp = pd.read_csv(os.path.join(OUT, "model_comparison.csv"))
st.dataframe(comp)
st.bar_chart(comp.set_index("model")["test_accuracy"])

st.subheader("Dataset: images per class (after cleaning)")
rep = pd.read_csv(os.path.join(OUT, "cleaning_report.csv"))
st.bar_chart(rep.set_index("class")["count_after"])

tuning_path = os.path.join(OUT, "tuning_results.csv")
if os.path.exists(tuning_path):
    st.subheader("Hyperparameter tuning (CNN)")
    st.dataframe(pd.read_csv(tuning_path))
cv_path = os.path.join(OUT, "cv_results.csv")
if os.path.exists(cv_path):
    st.subheader("3-fold cross-validation (CNN)")
    st.dataframe(pd.read_csv(cv_path))   

col1, col2 = st.columns(2)
for col, name, cap in [(col1, "confusion_matrix_cnn.png", "Confusion matrix (CNN)"),
                       (col2, "accuracy_curve.png", "Accuracy curve (train vs validation)")]:
    path = os.path.join(OUT, name)
    if os.path.exists(path):
        col.image(path, caption=cap)