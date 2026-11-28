import streamlit as st
from database import init_db, get_history, delete_record

st.title("🕘 Classification History")
init_db()
df = get_history()

if df.empty:
    st.info("No classifications yet. Go to the main page and classify an image.")
    st.stop()

choice = st.selectbox("Filter by category", ["All"] + sorted(df["category"].unique()))
view = df if choice == "All" else df[df["category"] == choice]

st.metric("Total classifications", len(df))
st.dataframe(view)

st.subheader("Delete a record")
rid = st.selectbox("Record ID", view["id"].tolist())
if st.button("Delete"):
    delete_record(int(rid))
    st.rerun()