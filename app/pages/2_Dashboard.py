import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from database import init_db, get_history

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")
st.title("📊 Dashboard")
init_db()
df = get_history()

if df.empty:
    st.info("No data yet. Classify some images first.")
    st.stop()

df["created_at"] = pd.to_datetime(df["created_at"])
df["date"] = df["created_at"].dt.date

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
min_d, max_d = df["date"].min(), df["date"].max()
picked = st.sidebar.date_input("Date range", (min_d, max_d), min_value=min_d, max_value=max_d)
all_cats = sorted(df["category"].unique())
chosen = st.sidebar.multiselect("Category", all_cats, default=all_cats)

if isinstance(picked, tuple) and len(picked) == 2:
    start, end = picked
else:
    start, end = min_d, max_d
view = df[(df["date"] >= start) & (df["date"] <= end) & (df["category"].isin(chosen))]
if view.empty:
    st.warning("No records for these filters.")
    st.stop()

# ---------- KPIs ----------
recyclable_pct = (view["recyclable"] == "Recyclable").mean()
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total classified", len(view))
k2.metric("Most common", view["category"].mode()[0])
k3.metric("Avg confidence", f"{view['confidence'].mean():.1%}")
k4.metric("Low confidence", int(view["uncertain"].sum()))
k5.metric("Recyclable share", f"{recyclable_pct:.0%}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Confidence", "Trends", "Records", "Insights"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Category-wise count")
        st.bar_chart(view["category"].value_counts())
    with c2:
        st.subheader("Recyclable vs non-recyclable")
        counts = view["recyclable"].value_counts()
        fig, ax = plt.subplots()
        ax.pie(counts, labels=counts.index, autopct="%1.1f%%")
        st.pyplot(fig)
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Top detected items")
        st.bar_chart(view["class_name"].value_counts().head(10))
    with c4:
        st.subheader("Recyclability by category")
        st.bar_chart(pd.crosstab(view["category"], view["recyclable"]))

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confidence distribution")
        fig, ax = plt.subplots()
        ax.hist(view["confidence"], bins=10, range=(0, 1))
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Images")
        st.pyplot(fig)
    with c2:
        st.subheader("Average confidence by category")
        st.bar_chart(view.groupby("category")["confidence"].mean())
    st.subheader("Low-confidence predictions (needs review)")
    low = view[view["uncertain"] == 1][["created_at", "image_name", "class_name", "confidence"]]
    if low.empty:
        st.success("No low-confidence predictions.")
    else:
        st.dataframe(low)

with tab3:
    period = st.radio("View", ["Daily", "Weekly", "Monthly"], horizontal=True)
    rule = {"Daily": "D", "Weekly": "W", "Monthly": "MS"}[period]
    trend = view.set_index("created_at").resample(rule).size()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"{period} classifications")
        st.bar_chart(trend)
    with c2:
        st.subheader("Cumulative classifications")
        st.line_chart(trend.cumsum())
    st.subheader("Activity by hour of day")
    st.bar_chart(view["created_at"].dt.hour.value_counts().sort_index())

with tab4:
    table = view.drop(columns=["date"])
    st.dataframe(table)
    st.download_button("Download CSV", table.to_csv(index=False), "classifications.csv", "text/csv")

with tab5:
    diverted = view["recyclable"].isin(["Recyclable", "Reusable"]).mean()
    m1, m2 = st.columns(2)
    m1.metric("Waste diversion rate", f"{diverted:.0%}",
              help="Share of items that can be recycled or reused instead of general disposal")
    m2.metric("Items needing review", int(view["uncertain"].sum()))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Category share")
        cat_counts = view["category"].value_counts().reset_index()
        cat_counts.columns = ["category", "count"]
        st.plotly_chart(px.pie(cat_counts, names="category", values="count", hole=0.45))
    with c2:
        st.subheader("Average confidence")
        gauge = go.Figure(go.Indicator(mode="gauge+number",
                                       value=view["confidence"].mean() * 100,
                                       gauge={"axis": {"range": [0, 100]}}))
        st.plotly_chart(gauge)

    st.subheader("Category to item breakdown")
    tree = view.groupby(["category", "class_name"]).size().reset_index(name="count")
    st.plotly_chart(px.treemap(tree, path=["category", "class_name"], values="count"))

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Confidence by category")
        st.plotly_chart(px.box(view, x="category", y="confidence", points="all"))
    with c4:
        st.subheader("Confidence over time")
        timeline = view.assign(status=view["uncertain"].map({0: "Confident", 1: "Low confidence"}))
        st.plotly_chart(px.scatter(timeline, x="created_at", y="confidence", color="category",
                                   symbol="status", hover_data=["image_name", "class_name"]))

with st.expander("♻️ Recycling awareness tips"):
    st.write("- Separate waste at source: dry, wet and e-waste.")
    st.write("- Keep paper, cardboard and plastic clean and dry before recycling.")
    st.write("- Sort glass by colour and handle it carefully.")
    st.write("- Never throw batteries or electronics in normal bins. Give them to authorized e-waste centres.")