# app.py
import os
import json
import base64
from io import BytesIO

import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

# Optional Prophet support: use if installed, otherwise fall back to linear regression.
try:
    from prophet import Prophet
    from prophet.plot import plot_plotly
    PROPHET_AVAILABLE = True
except Exception:
    try:
        # Older package name
        from prophet import Prophet
        from prophet.plot import plot_plotly
        PROPHET_AVAILABLE = True
    except Exception:
        PROPHET_AVAILABLE = False


# OpenAI client (matches the usage in your prototype)
from openai import OpenAI

# sklearn / modeling
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# --------------------------
# Helpers
# --------------------------
def try_figure_to_base64(fig):
    """
    Try to export a Plotly figure to PNG base64.
    If kaleido isn't installed or export fails, return None.
    """
    buf = BytesIO()
    try:
        # fig.write_image requires kaleido
        fig.write_image(buf, format="png")
        buf.seek(0)
        bit = base64.b64encode(buf.read()).decode("utf-8")
        return bit
    except Exception:
        return None


def make_viz_summary(fig_type, metadata):
    """
    Make a textual summary for a visualization so the AI can reason about it
    if we can't attach images.
    """
    if fig_type == "histogram":
        return f"Histogram of `{metadata['column']}`: count={len(metadata.get('data_sample', []))}, " \
               f"min={metadata.get('min')}, max={metadata.get('max')}, mean={metadata.get('mean'):.3f}"
    if fig_type == "bar":
        return f"Bar chart of `{metadata['category_col']}` vs `{metadata.get('value_col','count')}`: " \
               f"top categories = {metadata.get('top_categories')}"
    if fig_type == "pie" or fig_type == "donut":
        return f"{fig_type.capitalize()} chart of `{metadata['labels']}` vs `{metadata['values']}`: " \
               f"unique labels={metadata.get('unique_labels')}"
    if fig_type == "scatter":
        return f"Scatter plot of `{metadata['x']}` vs `{metadata['y']}`; color by {metadata.get('color')}"
    if fig_type == "box":
        return f"Box plot of `{metadata['y']}` grouped by `{metadata.get('x','None')}`"
    if fig_type == "heatmap":
        return f"Correlation heatmap of numeric columns: {', '.join(metadata.get('columns', []))}"
    return "Visualization summary not available."


# --------------------------
# UI + config
# --------------------------
st.set_page_config(page_title="DataLyst", layout="wide")
background_image_url = "https://i.postimg.cc/9F9C67fS/360-F-707027965-o1-Nawl8-IUYv-Bow-X2-BWb-JBO8l-Ay-Htku-Ia.jpg"

st.markdown(
    f"""
    <style>
        .stApp {{
            background-image: url('{background_image_url}');
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            font-family: 'Segoe UI', sans-serif;
        }}
        .block-container {{
            background-color: rgba(0, 0, 0, 0.65);
            padding: 2rem;
            border-radius: 12px;
            border: 2px solid white;
        }}
        .css-1v0mbdj p, .css-1v0mbdj h1, .css-1v0mbdj h2, .css-1v0mbdj h3 {{
            color: white !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns([1, 8])
with col1:
    st.image("https://i.postimg.cc/K89BXfnm/logo1.gif", width=150)
with col2:
    st.markdown(
        "<h1 style='font-size: 56px; font-weight:700; color:#520094;'>DataLyst</h1>", unsafe_allow_html=True
    )

# --------------------------
# Sidebar: upload & AI chat
# --------------------------
st.sidebar.header("🔧 Controls")
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel file:", type=["csv", "xlsx"])
color_sequence = px.colors.qualitative.Plotly

# If no file uploaded, show info and return early
if uploaded_file is None:
    st.info("Upload a CSV or Excel file from the sidebar to get started.")
    # Still show minimal chat UI: load config if present, allow chat (but no dataset context)
    # Load OpenAI client if config exists
    try:
        working_dir = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(working_dir, "config.json")) as f:
            cfg = json.load(f)
        OPENAI_API_KEY = cfg.get("OPENAI_API_KEY", "")
        client = OpenAI(api_key=OPENAI_API_KEY)
    except Exception:
        client = None

    # Chatbox in sidebar but limited (no dataset context)
    if client is not None:
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []
        with st.sidebar:
            st.title("🤖 AI Assistant")
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
            user_prompt = st.chat_input("Ask (no dataset loaded)...")
            if user_prompt:
                st.session_state.chat_history.append({"role": "user", "content": user_prompt})
                with st.chat_message("user"):
                    st.markdown(user_prompt)
                try:
                    messages = [{"role": "system", "content": "You are a helpful assistant (no dataset loaded)."},
                                *st.session_state.chat_history]
                    resp = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
                    assistant_response = resp.choices[0].message.content
                    st.session_state.chat_history.append({"role": "assistant", "content": assistant_response})
                    with st.chat_message("assistant"):
                        st.markdown(assistant_response)
                except Exception as e:
                    st.sidebar.error(f"API error: {e}")
    st.stop()

# --------------------------
# Load dataset
# --------------------------
if uploaded_file.name.endswith(".csv"):
    df_raw = pd.read_csv(uploaded_file)
else:
    df_raw = pd.read_excel(uploaded_file)

# Basic cleaning
df_clean = df_raw.dropna()
numeric_cols = df_clean.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = df_clean.select_dtypes(include=["object", "category"]).columns.tolist()

max_rows = len(df_clean)
num_rows = st.sidebar.slider(
    "Select Number Of Rows For Visualization:", 1, max_rows, min(50, max_rows)
)
df = df_clean.head(num_rows)

# Load OpenAI key + client
working_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(working_dir, "config.json")) as f:
    cfg = json.load(f)
OPENAI_API_KEY = cfg.get("OPENAI_API_KEY", "")
client = OpenAI(api_key=OPENAI_API_KEY)
MODEL_NAME = cfg.get("MODEL_NAME", "gpt-4o-mini")

# Session-state storage for context and images
if "context_data" not in st.session_state:
    st.session_state.context_data = []
if "viz_images" not in st.session_state:
    st.session_state.viz_images = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "prediction_results" not in st.session_state:
    st.session_state.prediction_results = []
if "prediction_summary" not in st.session_state:
    st.session_state.prediction_summary = ""

# Build dataset hidden context (only once per upload)
if not any(item.get("tag") == "dataset_summary" for item in st.session_state.context_data):
    dataset_summary = {
        "tag": "dataset_summary",
        "text": f"Dataset has {df.shape[0]} rows and {df.shape[1]} columns. Columns: {', '.join(df.columns)}"
    }
    st.session_state.context_data.append(dataset_summary)

    # numeric summary
    try:
        desc = df.describe().to_string()
        st.session_state.context_data.append({"tag": "numeric_summary", "text": desc})
    except Exception:
        pass

# --------------------------
# Sidebar: AI Assistant (visible chat only)
# --------------------------
with st.sidebar:
    st.title("🤖 AI Assistant")
    st.markdown("Ask questions about the uploaded dataset, visualizations, and predictions.")
    # Display visible chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # chat input
    user_prompt = st.chat_input("Ask about your data...")

    if user_prompt:
        # add user message
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        # Prepare messages: system instruction + hidden context + visible chat
        # Provide dataset summaries, viz summaries, prediction summary as system context so model can reason
        system_msg = {
            "role": "system",
            "content": (
                "You are a data analyst assistant. Answer using ONLY the uploaded dataset, "
                "generated visualizations and prediction summaries passed as context. "
                "If the user asks for specific chart details, use that chart's context. "
                "Provide actionable business suggestions when asked."
            ),
        }

        # Build full message list
        messages = [system_msg]

        # Add hidden contextual text items
        for item in st.session_state.context_data:
            messages.append({"role": "system", "content": item["text"]})

        # Add saved visualization textual summaries (if we couldn't attach images)
        for viz in st.session_state.viz_images:
            # viz dict can include 'image' (base64) OR 'summary_text'
            if "summary_text" in viz:
                messages.append({"role": "system", "content": f"Visualization: {viz['summary_text']}"})
            elif "image" in viz:
                # attach a short textual caption describing the image
                messages.append(
                    {"role": "system", "content": f"Visualization image attached (type: {viz.get('type')}, column: {viz.get('column','N/A')})."}
                )
            else:
                messages.append({"role": "system", "content": "Visualization generated (no extra summary)."})

        # Add prediction summary if available
        if st.session_state.prediction_summary:
            messages.append({"role": "system", "content": st.session_state.prediction_summary})

        # Append visible chat history
        for m in st.session_state.chat_history:
            messages.append(m)

        # Call OpenAI (wrap in try/except)
        try:
            response = client.chat.completions.create(model=MODEL_NAME, messages=messages)
            assistant_response = response.choices[0].message.content
        except Exception as e:
            assistant_response = f"❗ API error: {e}"

        # Save and display
        st.session_state.chat_history.append({"role": "assistant", "content": assistant_response})
        with st.chat_message("assistant"):
            st.markdown(assistant_response)

# --------------------------
# App Tabs: Charts / Prediction / Data / Stats / Insights / Forecast / Inventory
# --------------------------
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["📊 Charts", "🔮 Prediction", "📄 Cleaned Data", "📏 Stats", "💡 Insights", "📈 Forecasting", "🛒 Inventory & GST"])

# --------------------------
# Tab1: Charts (Plotly only) - save textual summaries & images if possible
# --------------------------
with tab1:
    st.header("Visualizations")

    # HISTOGRAM
    if numeric_cols:
        st.subheader("Histogram")
        col_hist = st.selectbox("Pick a numeric column for histogram:", numeric_cols, key="col_hist")
        fig_hist = px.histogram(df, x=col_hist, color_discrete_sequence=color_sequence)
        st.plotly_chart(fig_hist, use_container_width=True, key=f"hist_{col_hist}")

        # attempt to save image, else save summary
        bit = try_figure_to_base64(fig_hist)
        hist_meta = {
            "type": "histogram",
            "column": col_hist,
            "min": float(df[col_hist].min()),
            "max": float(df[col_hist].max()),
            "mean": float(df[col_hist].mean()),
            "data_sample": df[col_hist].head(10).tolist(),
        }
        if bit:
            st.session_state.viz_images.append({"type": "histogram", "column": col_hist, "image": bit})
        else:
            st.session_state.viz_images.append({"type": "histogram", "column": col_hist, "summary_text": make_viz_summary("histogram", hist_meta)})

    # BAR
    st.subheader("Bar Chart")
    if cat_cols and numeric_cols:
        col_cat = st.selectbox("Categorical column (X-axis):", cat_cols, key="bar_cat")
        col_num = st.selectbox("Numeric column (Y-axis):", numeric_cols, key="bar_num")
        fig_bar = px.bar(df, x=col_cat, y=col_num, color=col_cat, color_discrete_sequence=color_sequence)
        st.plotly_chart(fig_bar, use_container_width=True, key=f"bar_{col_cat}_{col_num}")

        bit = try_figure_to_base64(fig_bar)
        top_cats = df[col_cat].value_counts().head(5).to_dict()
        meta = {"category_col": col_cat, "value_col": col_num, "top_categories": top_cats}
        if bit:
            st.session_state.viz_images.append({"type": "bar", "column": f"{col_cat} vs {col_num}", "image": bit})
        else:
            st.session_state.viz_images.append({"type": "bar", "column": f"{col_cat} vs {col_num}", "summary_text": make_viz_summary("bar", meta)})
    else:
        st.info("Need at least one categorical and one numeric column for bar chart.")

    # DONUT / PIE
    st.subheader("Pie / Donut Chart")
    if cat_cols and numeric_cols:
        pie_label = st.selectbox("Pie labels (categorical):", cat_cols, key="pie_label")
        pie_value = st.selectbox("Pie values (numeric):", numeric_cols, key="pie_value")
        fig_pie = px.pie(df, names=pie_label, values=pie_value, color_discrete_sequence=color_sequence)
        fig_pie.update_traces(textinfo="percent+label")
        st.plotly_chart(fig_pie, use_container_width=True, key=f"pie_{pie_label}_{pie_value}")

        bit = try_figure_to_base64(fig_pie)
        meta = {"labels": pie_label, "values": pie_value, "unique_labels": df[pie_label].nunique()}
        if bit:
            st.session_state.viz_images.append({"type": "pie", "column": f"{pie_label} vs {pie_value}", "image": bit})
        else:
            st.session_state.viz_images.append({"type": "pie", "column": f"{pie_label} vs {pie_value}", "summary_text": make_viz_summary("pie", meta)})
    else:
        st.info("Need at least one categorical and one numeric column for pie/donut charts.")

    # SCATTER
    st.subheader("Scatter Plot")
    if numeric_cols:
        x_col = st.selectbox("X-axis (any column):", df.columns.tolist(), key="scatter_x")
        y_col = st.selectbox("Y-axis (numeric):", numeric_cols, key="scatter_y")
        color_opt = st.selectbox("Color by (optional):", ["None"] + df.columns.tolist(), key="scatter_color")
        fig_scat = px.scatter(df, x=x_col, y=y_col, color=(color_opt if color_opt != "None" else None), color_discrete_sequence=color_sequence)
        st.plotly_chart(fig_scat, use_container_width=True, key=f"scatter_{x_col}_{y_col}")

        bit = try_figure_to_base64(fig_scat)
        meta = {"x": x_col, "y": y_col, "color": color_opt}
        if bit:
            st.session_state.viz_images.append({"type": "scatter", "x": x_col, "y": y_col, "image": bit})
        else:
            st.session_state.viz_images.append({"type": "scatter", "x": x_col, "y": y_col, "summary_text": make_viz_summary("scatter", meta)})
    else:
        st.info("Need numeric columns for scatter.")

    # BOX
    st.subheader("Box Plot")
    if numeric_cols:
        box_y = st.selectbox("Y (numeric):", numeric_cols, key="box_y")
        box_x = None
        if cat_cols:
            box_x = st.selectbox("Group by (optional categorical):", ["None"] + cat_cols, key="box_x")
        fig_box = px.box(df, x=(box_x if box_x != "None" else None), y=box_y, points="all", color=(box_x if box_x != "None" else None), color_discrete_sequence=color_sequence)
        st.plotly_chart(fig_box, use_container_width=True, key=f"box_{box_y}_{box_x}")

        bit = try_figure_to_base64(fig_box)
        meta = {"x": box_x, "y": box_y}
        if bit:
            st.session_state.viz_images.append({"type": "box", "x": box_x, "y": box_y, "image": bit})
        else:
            st.session_state.viz_images.append({"type": "box", "x": box_x, "y": box_y, "summary_text": make_viz_summary("box", meta)})
    else:
        st.info("Need numeric columns for box plot.")

    # HEATMAP (correlation)
    st.subheader("Correlation Heatmap")
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()
        fig_heat = px.imshow(corr, text_auto=True, color_continuous_scale="Viridis")
        st.plotly_chart(fig_heat, use_container_width=True, key="heatmap_corr")

        bit = try_figure_to_base64(fig_heat)
        meta = {"columns": numeric_cols}
        if bit:
            st.session_state.viz_images.append({"type": "heatmap", "image": bit, "columns": numeric_cols})
        else:
            st.session_state.viz_images.append({"type": "heatmap", "summary_text": make_viz_summary("heatmap", meta)})
    else:
        st.info("At least 2 numeric columns required for heatmap.")

# --------------------------
# Tab2: Prediction - run ALL models and store summary for AI
# --------------------------
with tab2:
    st.header("Prediction")
    if numeric_cols:
        target_col = st.selectbox("Select Target Variable (Y):", numeric_cols, key="pred_target")
        feature_cols = st.multiselect("Select Feature Variables (X):", [c for c in numeric_cols if c != target_col], key="pred_features")
        label_col = st.selectbox("Label column for visualization (optional):", ["Use index"] + df.columns.tolist(), key="pred_label")

        if target_col and feature_cols:
            df_model = df[feature_cols + [target_col]].dropna()
            X = df_model[feature_cols]
            y = df_model[target_col]

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            models = {
                "Linear Regression": LinearRegression(),
                "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
            }

            st.session_state.prediction_results = []
            for name, model in models.items():
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                rmse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)

                st.write(f"### {name}")
                st.write(f"RMSE: {rmse:.3f} — R²: {r2:.3f} — MAE: {mae:.3f}")

                res_df = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred}).reset_index(drop=True)
                if label_col != "Use index":
                    labels = df.loc[y_test.index, label_col].reset_index(drop=True)
                    res_df[label_col] = labels
                    x_axis = label_col
                else:
                    res_df["Index"] = res_df.index + 1
                    x_axis = "Index"

                fig_line = px.line(res_df, x=x_axis, y=["Actual", "Predicted"], markers=True, title=f"{name}: Actual vs Predicted")
                st.plotly_chart(fig_line, use_container_width=True)

                # Save CSV download
                csv = res_df.to_csv(index=False).encode("utf-8")
                st.download_button(f"Download {name} predictions", csv, file_name=f"{name}_preds.csv")

                st.session_state.prediction_results.append({"model": name, "rmse": round(rmse, 3), "r2": round(r2, 3), "mae": round(mae, 3)})

            # Build overall prediction summary for AI
            pred_summary_lines = ["Prediction Results:"]
            for r in st.session_state.prediction_results:
                pred_summary_lines.append(f"- {r['model']}: RMSE={r['rmse']}, R2={r['r2']}, MAE={r['mae']}")
            st.session_state.prediction_summary = "\n".join(pred_summary_lines)
            st.success("✅ Predictions complete and stored for AI context.")
        else:
            st.info("Select a target and at least one feature column.")
    else:
        st.info("No numeric columns available for prediction.")

# --------------------------
# Tab3: Cleaned Data
# --------------------------
with tab3:
    st.header("Cleaned Data")
    st.dataframe(df)

# --------------------------
# Tab4: Stats
# --------------------------
with tab4:
    st.header("Statistics")
    if numeric_cols:
        stats_df = pd.DataFrame({
            "Count": df[numeric_cols].count(),
            "Mean": df[numeric_cols].mean(),
            "Median": df[numeric_cols].median(),
            "Mode": df[numeric_cols].mode().iloc[0],
            "Std Dev": df[numeric_cols].std(),
            "Variance": df[numeric_cols].var(),
            "Min": df[numeric_cols].min(),
            "Max": df[numeric_cols].max(),
            "IQR": df[numeric_cols].quantile(0.75) - df[numeric_cols].quantile(0.25),
            "Skewness": df[numeric_cols].skew(),
            "Kurtosis": df[numeric_cols].kurtosis()
        })
        st.dataframe(stats_df)
    else:
        st.info("No numeric columns to show statistics.")

# --------------------------
# Tab5: AI Insights (explicit button)
# --------------------------
with tab5:
    st.header("AI Insights")

    # Build context string to send to the model
    ctx_lines = []
    # dataset summary
    for item in st.session_state.context_data:
        if item.get("tag") == "dataset_summary":
            ctx_lines.append(item["text"])
    # numeric summary (short)
    if any(i.get("tag") == "numeric_summary" for i in st.session_state.context_data):
        numeric_item = next(i for i in st.session_state.context_data if i.get("tag") == "numeric_summary")
        ctx_lines.append("Numeric summary (top rows):")
        ctx_lines.append(numeric_item["text"].split("\n", 12)[:12] if numeric_item else "")

    # viz summaries (prefer textual summaries)
    if st.session_state.viz_images:
        viz_texts = []
        for viz in st.session_state.viz_images:
            if "summary_text" in viz:
                viz_texts.append(viz["summary_text"])
            else:
                # fallback short caption
                viz_texts.append(f"{viz.get('type','chart')} chart for {viz.get('column', 'N/A')}")
        ctx_lines.append("Visualizations:")
        ctx_lines.extend(viz_texts)

    # predictions
    if st.session_state.prediction_summary:
        ctx_lines.append("Predictions Summary:")
        ctx_lines.append(st.session_state.prediction_summary)

    context_summary = "\n".join([str(s) for s in ctx_lines])

    st.text_area("Context (sent to AI)", value=context_summary, height=200)

    if st.button("Generate AI Insights"):
        if not OPENAI_API_KEY:
            st.error("No OpenAI API key configured in config.json")
        else:
            try:
                messages = [
                    {"role": "system", "content": "You are a business analyst. Provide 5 short actionable decisions or recommendations based on the provided context. Use dataset, charts and prediction summary only."},
                    {"role": "user", "content": context_summary}
                ]
                resp = client.chat.completions.create(model=MODEL_NAME, messages=messages)
                insights = resp.choices[0].message.content
                st.markdown("### AI Recommendations")
                st.markdown(insights)
                # store to context for future queries
                st.session_state.context_data.append({"tag": "ai_insights", "text": insights})
            except Exception as e:
                st.error(f"API error: {e}")

# --------------------------
# Tab6: Forecasting (Prophet or linear fallback)
# --------------------------
with tab6:
    st.header("Forecasting")

    # detect datetime-like columns
    time_cols = df.select_dtypes(include=["datetime64[ns]", "datetime"]).columns.tolist()

    # if none, try to detect parseable date-like columns (string dates)
    if not time_cols:
        possible_dates = []
        for c in df.columns:
            try:
                # try parsing a few values; errors='raise' ensures only real date-like columns pass
                pd.to_datetime(df[c].dropna().head(10), errors="raise")
                possible_dates.append(c)
            except Exception:
                pass
        time_cols = possible_dates

    if not time_cols:
        st.info("No datetime-like column detected. Forecasting requires a time column.")
    else:
        time_col = st.selectbox("Select time column", time_cols, key="forecast_time")
        target_col_fc = st.selectbox("Select target (numeric) to forecast", numeric_cols, key="forecast_target")
        periods = st.slider("Periods to forecast (days)", 1, 90, 14)

        if st.button("Run Forecast", key="run_forecast"):
            df_fc = df[[time_col, target_col_fc]].dropna().copy()

            # try converting to datetime if not already
            if not pd.api.types.is_datetime64_any_dtype(df_fc[time_col]):
                try:
                    df_fc[time_col] = pd.to_datetime(df_fc[time_col])
                except Exception:
                    # keep as-is if conversion fails
                    pass

            # Use Prophet if available and time column is datetime dtype
            if PROPHET_AVAILABLE and pd.api.types.is_datetime64_any_dtype(df_fc[time_col]):
                st.info("Running Prophet forecasting.")
                pf = df_fc.rename(columns={time_col: "ds", target_col_fc: "y"})[["ds", "y"]]
                model_prophet = Prophet(daily_seasonality=True)
                model_prophet.fit(pf)
                future = model_prophet.make_future_dataframe(periods=periods)
                forecast = model_prophet.predict(future)

                # plotly figure from prophet
                fig = plot_plotly(model_prophet, forecast)
                st.plotly_chart(fig, use_container_width=True, key="prophet_forecast")

                # store summary for AI context
                st.session_state.context_data.append({
                    "tag": "forecast_summary",
                    "text": f"Forecast made with Prophet for {target_col_fc} for {periods} future periods."
                })
            else:
                # fallback linear model using index/time-as-index
                st.info("Prophet not available or time col not datetime. Using linear trend on index as fallback.")
                df_fc = df_fc.reset_index(drop=True)
                df_fc["t"] = np.arange(len(df_fc))

                X = df_fc[["t"]].values        # 2D for sklearn
                y = df_fc[target_col_fc].values

                lr = LinearRegression()
                lr.fit(X, y)

                future_idx = np.arange(len(df_fc), len(df_fc) + periods).reshape(-1, 1)
                preds = lr.predict(future_idx)

                # Build forecast dataframe
                if pd.api.types.is_datetime64_any_dtype(df_fc[time_col]):
                    last_date = df_fc[time_col].max()
                    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq="D")
                    forecast_df = pd.DataFrame({time_col: future_dates, "forecast": preds})
                    st.dataframe(forecast_df)
                    fig = px.line(forecast_df, x=time_col, y="forecast", title="Linear Forecast")
                else:
                    forecast_df = pd.DataFrame({"period": future_idx.flatten(), "forecast": preds})
                    st.dataframe(forecast_df)
                    fig = px.line(forecast_df, x="period", y="forecast", title="Linear Forecast")

                st.plotly_chart(fig, use_container_width=True, key="linear_forecast")


                st.session_state.context_data.append({
                    "tag": "forecast_summary",
                    "text": f"Linear forecast for {target_col_fc} for {periods} periods."
                })

# --------------------------
# Tab7: Inventory & GST
# --------------------------
with tab7:
    st.header("Inventory & GST Calculator")

    col1, col2, col3 = st.columns(3)
    with col1:
        cost_price = st.number_input("Cost Price per unit (₹)", min_value=0.0, value=100.0, step=0.01)
    with col2:
        selling_price = st.number_input("Selling Price per unit (₹)", min_value=0.0, value=150.0, step=0.01)
    with col3:
        quantity = st.number_input("Quantity Sold", min_value=1, value=10, step=1)

    gst_rate = st.slider("GST Rate (%)", 0, 28, 18)

    if st.button("Calculate Profit & GST", key="calc_gst"):
        revenue = selling_price * quantity
        cost = cost_price * quantity
        profit = revenue - cost
        gst_amount = (selling_price * gst_rate / 100) * quantity
        total_price = revenue + gst_amount

        st.write(f"Revenue (without GST): ₹{revenue:.2f}")
        st.write(f"Profit: ₹{profit:.2f}")
        st.write(f"GST Collected (@{gst_rate}%): ₹{gst_amount:.2f}")
        st.write(f"Total Price (with GST): ₹{total_price:.2f}")

        # ensure context_data exists
        if "context_data" not in st.session_state:
            st.session_state.context_data = []

        st.session_state.context_data.append({
            "tag": "inventory_summary",
            "text": f"Inventory calc: cost={cost_price}, selling={selling_price}, qty={quantity}, gst={gst_rate}%"
        })
