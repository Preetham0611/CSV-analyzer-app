import io
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CSV Analyzer", layout="wide")
st.title("📊 CSV Analyzer App")

# Helpers
@st.cache_data(show_spinner=False)
def load_csv(file):
    """Robust CSV loader with simple fallbacks for encoding/delimiter."""
    try:
        file.seek(0)
        return pd.read_csv(file)
    except Exception:
        pass

    # Try common encodings from raw bytes
    try:
        file.seek(0)
        raw = file.read()
        for enc in ["utf-8", "latin-1"]:
            try:
                return pd.read_csv(io.BytesIO(raw), encoding=enc)
            except Exception:
                continue
    except Exception:
        pass

    # Try semicolon delimiter
    file.seek(0)
    return pd.read_csv(file, sep=";")

# Sidebar: Upload and Filters
st.sidebar.header("1) Upload")
uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV from the sidebar to get started 👉")
    st.stop()

df = load_csv(uploaded_file)

st.subheader("Overview")
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Rows", len(df))
with c2:
    st.metric("Columns", df.shape[1])
with c3:
    st.metric("Numeric Columns", len(df.select_dtypes(include="number").columns))

with st.expander("Preview (first 5 rows)"):
    st.dataframe(df.head())
with st.expander("Column dtypes"):
    st.write(df.dtypes.to_frame("dtype"))
with st.expander("Summary statistics (all types)"):
    st.write(df.describe(include="all"))

# Filters
st.sidebar.header("2) Filters")
working = df.copy()

# Categorical multiselects
for c in working.select_dtypes(exclude="number").columns:
    opts = sorted(working[c].dropna().unique(), key=lambda x: str(x))[:1000]
    picked = st.sidebar.multiselect(f"{c}", options=opts)
    if picked:
        working = working[working[c].isin(picked)]

# Numeric range sliders
for c in working.select_dtypes(include="number").columns:
    col_min, col_max = float(working[c].min()), float(working[c].max())
    if not np.isfinite([col_min, col_max]).all():
        continue
    lo, hi = st.sidebar.slider(f"{c} range", min_value=col_min, max_value=col_max, value=(col_min, col_max))
    working = working[(working[c] >= lo) & (working[c] <= hi)]

st.subheader("Filtered Data")
st.caption(f"Rows after filters: **{len(working)}**")
st.dataframe(working.head())

# Missing values & cleaning
st.subheader("Missing Values")
st.write(working.isnull().sum().to_frame("missing_count"))

filtered_df = working.dropna()
with st.expander("Cleaned (rows with any NA dropped) – preview"):
    st.dataframe(filtered_df.head())

# Visualize
st.subheader("Visualize a Numeric Column")
numeric_cols = filtered_df.select_dtypes(include="number").columns
if len(numeric_cols) == 0:
    st.info("No numeric columns available after filtering.")
else:
    col = st.selectbox("Pick a numeric column", numeric_cols, index=0)
    chart_type = st.radio("Chart type", ["Line", "Bar", "Histogram"], horizontal=True, index=0)

    if chart_type in ["Line", "Bar"]:
        if chart_type == "Line":
            st.line_chart(filtered_df[col])
        else:
            st.bar_chart(filtered_df[col])
    else:
        bins = st.slider("Number of bins", 5, 100, 30)
        data = filtered_df[col].dropna().to_numpy()
        counts, edges = np.histogram(data, bins=bins)
        hist_df = pd.DataFrame({"bin_left": edges[:-1], "count": counts}).set_index("bin_left")
        st.bar_chart(hist_df["count"])

# Categorical explorer
st.subheader("Categorical Explorer")
cat_cols = filtered_df.select_dtypes(exclude="number").columns
if len(cat_cols) == 0:
    st.info("No categorical columns found.")
else:
    cat = st.selectbox("Pick a categorical column", cat_cols, index=0)
    vc = filtered_df[cat].value_counts(dropna=False).to_frame("count")
    st.dataframe(vc)
    st.bar_chart(vc)

# Correlations
st.subheader("Correlation Matrix (numeric)")
if len(numeric_cols) > 1:
    st.dataframe(filtered_df[numeric_cols].corr(numeric_only=True))
else:
    st.info("Need at least two numeric columns for correlations.")

# aggregation
st.subheader("Quick Aggregation")
group_by = st.selectbox("Group by (optional)", ["(none)"] + list(filtered_df.columns))
agg_candidates = filtered_df.select_dtypes(include="number").columns.tolist()
if len(agg_candidates) == 0:
    st.info("No numeric columns to aggregate.")
else:
    agg_col = st.selectbox("Aggregate column", agg_candidates)
    agg_fn = st.selectbox("Aggregation", ["mean", "sum", "count", "median", "min", "max"], index=0)

    if group_by != "(none)":
        out = filtered_df.groupby(group_by, dropna=False)[agg_col].agg(agg_fn).reset_index()
        st.dataframe(out)
        # Simple visual if the group column is reasonable as an index
        with st.container():
            try:
                st.bar_chart(out.set_index(group_by)[agg_col])
            except Exception:
                pass
    else:
        st.write({agg_fn: getattr(filtered_df[agg_col], agg_fn)()})

# Download
st.subheader("Download")
st.download_button(
    "Download cleaned CSV",
    data=filtered_df.to_csv(index=False).encode("utf-8"),
    file_name="cleaned.csv",
    mime="text/csv"
)
