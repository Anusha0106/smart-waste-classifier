import hashlib
import streamlit as st
from PIL import Image
from predictor import load_assets, predict
from database import init_db, save_prediction

st.set_page_config(page_title="Smart Waste Classifier", page_icon="♻️")
init_db()

@st.cache_resource
def get_assets():
    return load_assets()

model, names, cats = get_assets()

st.title("♻️ Smart Waste Classification and Recycling Recommendation")
tab1, tab2 = st.tabs(["Upload image", "Use camera"])
with tab1:
    uploaded = st.file_uploader("Upload a waste image", type=["jpg", "jpeg", "png"])
with tab2:
    captured = st.camera_input("Take a photo")
file = uploaded or captured

if file:
    img = Image.open(file)
    st.image(img, caption="Your image", width=300)
    r = predict(model, names, cats, img)

    if r["uncertain"]:
        st.warning(f"Low confidence ({r['confidence']:.0%}). Please try another image.")
    else:
        st.success(f"Category: {r['category']} ({r['label']})")
        st.metric("Confidence", f"{r['confidence']:.1%}")
        st.write("Recyclable:", r["recyclable"])
        st.info(r["recommendation"])

    st.write("Top 3 predictions:")
    for name, p in r["top3"]:
        st.write(f"{name}: {p:.1%}")

    file_id = hashlib.md5(file.getvalue()).hexdigest()
    if st.session_state.get("last_saved") != file_id:
        save_prediction(file.name, r)
        st.session_state["last_saved"] = file_id