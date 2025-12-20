import streamlit as st
import pandas as pd
import plotly.express as px
from modules.visualizations import (
    render_model_visuals,
    render_mutual_information,
    render_basic_stats_cards,
)
from modules.descriptive import (
    plot_histogram,
    plot_corr_heatmap,
)
from modules.theme import load_theme
from modules.chart_insights import generate_chart_interpretation

# Load theme
load_theme()


def _build_data_profile(df_slice: pd.DataFrame, cat_cols, num_cols):
    cols = [c for c in (cat_cols + num_cols) if c in df_slice.columns]
    missingness = {c: float(df_slice[c].isna().mean()) for c in cols}

    value_counts = {}
    for c in cat_cols:
        if c in df_slice.columns:
            counts = df_slice[c].value_counts().head(10)
            value_counts[c] = list(zip(counts.index.astype(str), counts.values))

    numeric_stats = {}
    for c in num_cols:
        if c in df_slice.columns:
            series = df_slice[c].dropna()
            if not series.empty:
                numeric_stats[c] = {
                    "mean": float(series.mean()),
                    "median": float(series.median()),
                    "std": float(series.std()),
                    "min": float(series.min()),
                    "max": float(series.max()),
                }

    return {
        "n_rows": int(df_slice.shape[0]),
        "n_cols": int(df_slice.shape[1]),
        "missingness": missingness,
        "value_counts": value_counts,
        "numeric_stats": numeric_stats,
    }

# ---------------- AUTH CHECK ----------------
if "admin_logged_in" not in st.session_state or not st.session_state.admin_logged_in:
    st.error("Access Denied! Please login from the admin page.")
    st.stop()

# ---------------- DATASET CHECK ----------------
if "active_dataset" not in st.session_state or st.session_state.active_dataset is None:
    st.error("No dataset found! Please upload a dataset first.")
    st.stop()

dataset_key = st.session_state.get("active_dataset_name")

if "datasets" not in st.session_state or dataset_key not in st.session_state["datasets"]:
    st.error("Dataset not available in memory. Please re-upload or retrain.")
    st.stop()

df = st.session_state["datasets"][dataset_key]

st.title("Visualizations Dashboard")

# ---------------- MODEL CHECK ----------------
if "model_state" not in st.session_state:
    st.warning("Train a model first in the Model Training page.")
    st.stop()

ms = st.session_state["model_state"]
dataset_name = ms.get("dataset_name")

# Validate correct dataset
if dataset_name not in st.session_state["datasets"]:
    st.error("Dataset mismatch. Please re-upload or retrain.")
    st.stop()

df = st.session_state["datasets"][dataset_name]

use_ai = st.sidebar.checkbox("Use AI chart insights (if available)", value=False)
st.session_state["use_ai_insights"] = use_ai

# ---------------- Tabs ----------------
tab1, tab2, tab3 = st.tabs([
    "Model Performance",
    "Mutual Information",
    "Descriptive Plots"
])

# ======================================================
# TAB 1 — MODEL PERFORMANCE (Plotly)
# ======================================================
with tab1:
    st.markdown("### Model Performance Overview")
    render_model_visuals(ms)


# ======================================================
# TAB 2 — MUTUAL INFORMATION (Plotly)
# ======================================================
with tab2:
    st.markdown("### Mutual Information Analysis")
    render_mutual_information(df, ms)


# ======================================================
# TAB 3 — DESCRIPTIVE PLOTS (Plotly)
# ======================================================
with tab3:
    st.subheader("Descriptive Analytics")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include="object").columns.tolist()

    # ---------- HISTOGRAM ----------
    st.markdown("### Histogram")
    hist_col = st.selectbox("Select a numeric column", numeric_cols, key="hist_col")
    if st.button("Plot Histogram"):
        plot_histogram(df, hist_col)

    st.markdown("---")

    # ---------- COLUMN CHART ----------
    st.markdown("### Column Chart (Bar)")
    if not categorical_cols:
        st.info("No categorical columns available for a column chart.")
    else:
        bar_cat = st.selectbox("Category column", categorical_cols, key="bar_cat")
        bar_agg = st.selectbox("Aggregation", ["count", "sum", "mean"], key="bar_agg")

        bar_value = None
        if bar_agg in ("sum", "mean"):
            if not numeric_cols:
                st.warning("Select a numeric column to use sum/mean.")
            else:
                bar_value = st.selectbox("Numeric column", numeric_cols, key="bar_value")

        bar_top_n = st.number_input(
            "Top N categories", min_value=3, max_value=50, value=10, step=1, key="bar_top_n"
        )

        if st.button("Plot Column Chart"):
            use_cols = [bar_cat] + ([bar_value] if bar_value else [])
            df_slice = df[use_cols].copy()

            if bar_agg == "count":
                df_plot = df_slice.dropna(subset=[bar_cat])
                chart_data = (
                    df_plot[bar_cat].value_counts().head(bar_top_n).reset_index()
                )
                chart_data.columns = [bar_cat, "count"]
                y_col = "count"
            else:
                if bar_value is None:
                    st.stop()
                df_plot = df_slice.dropna(subset=[bar_cat, bar_value])
                chart_data = (
                    df_plot.groupby(bar_cat)[bar_value]
                    .agg(bar_agg)
                    .sort_values(ascending=False)
                    .head(bar_top_n)
                    .reset_index()
                )
                y_col = bar_value

            if chart_data.empty:
                st.warning("No data available for the selected options.")
            else:
                fig = px.bar(
                    chart_data,
                    x=bar_cat,
                    y=y_col,
                    title="Column Chart",
                    template="plotly_white",
                )
                st.plotly_chart(fig, use_container_width=True)

                chart_spec = {
                    "chart_type": "column",
                    "category_col": bar_cat,
                    "value_col": y_col if bar_agg != "count" else None,
                    "agg": bar_agg,
                    "top_n": int(bar_top_n),
                    "notes": "Top N categories displayed.",
                }
                data_profile = _build_data_profile(
                    df_plot, cat_cols=[bar_cat], num_cols=[bar_value] if bar_value else []
                )
                st.session_state["last_chart_context"] = {
                    "chart_spec": chart_spec,
                    "data_profile": data_profile,
                    "sample_rows": df_plot.head(20),
                }

                interpretation = generate_chart_interpretation(
                    chart_spec=chart_spec,
                    data_profile=data_profile,
                    sample_rows=df_plot.head(20),
                    tone="business",
                    use_ai=use_ai,
                )
                st.markdown("### Interpretation")
                st.info(interpretation)

    st.markdown("---")

    # ---------- PIE CHART ----------
    st.markdown("### Pie Chart")
    if not categorical_cols:
        st.info("No categorical columns available for a pie chart.")
    else:
        pie_cat = st.selectbox("Category column (pie)", categorical_cols, key="pie_cat")
        pie_top_n = st.number_input(
            "Top N categories (pie)", min_value=3, max_value=20, value=8, step=1, key="pie_top_n"
        )
        pie_other = st.checkbox("Group remaining into 'Other'", value=True, key="pie_other")

        if st.button("Plot Pie Chart"):
            df_plot = df[[pie_cat]].dropna().copy()
            counts = df_plot[pie_cat].value_counts()

            top_counts = counts.head(pie_top_n)
            if pie_other and counts.shape[0] > pie_top_n:
                other_sum = counts.iloc[pie_top_n:].sum()
                top_counts.loc["Other"] = other_sum

            chart_data = top_counts.reset_index()
            chart_data.columns = [pie_cat, "count"]

            if chart_data.empty:
                st.warning("No data available for the selected options.")
            else:
                fig = px.pie(
                    chart_data,
                    names=pie_cat,
                    values="count",
                    title="Pie Chart",
                    template="plotly_white",
                )
                st.plotly_chart(fig, use_container_width=True)

                chart_spec = {
                    "chart_type": "pie",
                    "category_col": pie_cat,
                    "agg": "count",
                    "top_n": int(pie_top_n),
                    "notes": "Other bucket enabled." if pie_other else "No other bucket.",
                }
                data_profile = _build_data_profile(
                    df_plot, cat_cols=[pie_cat], num_cols=[]
                )
                st.session_state["last_chart_context"] = {
                    "chart_spec": chart_spec,
                    "data_profile": data_profile,
                    "sample_rows": df_plot.head(20),
                }

                interpretation = generate_chart_interpretation(
                    chart_spec=chart_spec,
                    data_profile=data_profile,
                    sample_rows=df_plot.head(20),
                    tone="business",
                    use_ai=use_ai,
                )
                st.markdown("### Interpretation")
                st.info(interpretation)

    st.markdown("---")

    # ---------- TIME SERIES LINE ----------
    st.markdown("### Time Series Line")
    datetime_cols = df.select_dtypes(include=["datetime64[ns]"]).columns.tolist()
    if not datetime_cols or not numeric_cols:
        st.info("Need a datetime column and a numeric column for time series.")
    else:
        time_date_col = st.selectbox("Date/time column", datetime_cols, key="time_date_col")
        time_value_col = st.selectbox("Numeric column (time)", numeric_cols, key="time_value_col")
        time_agg = st.selectbox("Aggregation (time)", ["sum", "mean"], key="time_agg")

        if st.button("Plot Time Series"):
            df_plot = df[[time_date_col, time_value_col]].copy()
            df_plot[time_date_col] = pd.to_datetime(df_plot[time_date_col], errors="coerce")
            df_plot = df_plot.dropna(subset=[time_date_col, time_value_col])

            if df_plot.empty:
                st.warning("No data available for the selected options.")
            else:
                df_plot["__date"] = df_plot[time_date_col].dt.date
                chart_data = (
                    df_plot.groupby("__date")[time_value_col]
                    .agg(time_agg)
                    .reset_index()
                )
                chart_data.columns = ["date", time_value_col]

                fig = px.line(
                    chart_data,
                    x="date",
                    y=time_value_col,
                    title="Time Series",
                    template="plotly_white",
                )
                st.plotly_chart(fig, use_container_width=True)

                chart_spec = {
                    "chart_type": "time_series",
                    "x": time_date_col,
                    "y": time_value_col,
                    "agg": time_agg,
                    "notes": "Grouped by day.",
                }
                data_profile = _build_data_profile(
                    df_plot, cat_cols=[time_date_col], num_cols=[time_value_col]
                )
                st.session_state["last_chart_context"] = {
                    "chart_spec": chart_spec,
                    "data_profile": data_profile,
                    "sample_rows": df_plot.head(20),
                }

                interpretation = generate_chart_interpretation(
                    chart_spec=chart_spec,
                    data_profile=data_profile,
                    sample_rows=df_plot.head(20),
                    tone="business",
                    use_ai=use_ai,
                )
                st.markdown("### Interpretation")
                st.info(interpretation)

    st.markdown("---")

    # ---------- STACKED BAR ----------
    st.markdown("### Stacked Bar")
    if len(categorical_cols) < 2:
        st.info("Need at least two categorical columns for a stacked bar chart.")
    else:
        stack_cat1 = st.selectbox("Primary category", categorical_cols, key="stack_cat1")
        stack_cat2_options = [c for c in categorical_cols if c != stack_cat1]
        if not stack_cat2_options:
            st.info("Select a different primary category.")
        else:
            stack_cat2 = st.selectbox("Stack by", stack_cat2_options, key="stack_cat2")
            stack_top_n = st.number_input(
                "Top N primary categories",
                min_value=3,
                max_value=30,
                value=10,
                step=1,
                key="stack_top_n",
            )

            if st.button("Plot Stacked Bar"):
                df_plot = df[[stack_cat1, stack_cat2]].dropna().copy()
                if df_plot.empty:
                    st.warning("No data available for the selected options.")
                else:
                    top_primary = df_plot[stack_cat1].value_counts().head(stack_top_n).index
                    df_plot = df_plot[df_plot[stack_cat1].isin(top_primary)]
                    chart_data = (
                        df_plot.groupby([stack_cat1, stack_cat2])
                        .size()
                        .reset_index(name="count")
                    )

                    if chart_data.empty:
                        st.warning("No data available for the selected options.")
                    else:
                        fig = px.bar(
                            chart_data,
                            x=stack_cat1,
                            y="count",
                            color=stack_cat2,
                            barmode="stack",
                            title="Stacked Bar",
                            template="plotly_white",
                        )
                        st.plotly_chart(fig, use_container_width=True)

                        chart_spec = {
                            "chart_type": "stacked_bar",
                            "category_col": stack_cat1,
                            "x": stack_cat1,
                            "y": "count",
                            "top_n": int(stack_top_n),
                            "notes": f"Stacked by {stack_cat2}.",
                        }
                        data_profile = _build_data_profile(
                            df_plot, cat_cols=[stack_cat1, stack_cat2], num_cols=[]
                        )
                        st.session_state["last_chart_context"] = {
                            "chart_spec": chart_spec,
                            "data_profile": data_profile,
                            "sample_rows": df_plot.head(20),
                        }

                        interpretation = generate_chart_interpretation(
                            chart_spec=chart_spec,
                            data_profile=data_profile,
                            sample_rows=df_plot.head(20),
                            tone="business",
                            use_ai=use_ai,
                        )
                        st.markdown("### Interpretation")
                        st.info(interpretation)

    st.markdown("---")

    # ---------- CORRELATION HEATMAP ----------
    st.markdown("### Correlation Heatmap")
    heat_cols = st.multiselect(
        "Select numeric columns",
        numeric_cols,
        default=numeric_cols[:5]
    )
    if st.button("Plot Heatmap"):
        plot_corr_heatmap(df, heat_cols)


# ======================================================
# QUICK STATS — MOVED BELOW TABS
# ======================================================
st.markdown("---")
st.subheader("Quick Stats Summary")

numeric_cols = df.select_dtypes(include="number").columns.tolist()

if numeric_cols:
    stat_col = st.selectbox("Choose a numeric column", numeric_cols)
    if st.button("Show Column Statistics"):
        render_basic_stats_cards(df, stat_col)
else:
    st.info("No numeric columns found in this dataset.")
