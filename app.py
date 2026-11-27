"""
app.py
======
AeroSense AI - interactive Streamlit dashboard (the main entry point).

Launch with:  streamlit run app.py

Provides a sidebar-navigated, 7-page dashboard styled with the "AeroSense
Atmospheric" theme, wrapping the entire ML pipeline (OOP, NumPy, Pandas,
Matplotlib, Seaborn, KMeans, KNN/Decision Tree, and a Keras neural network).

Author: Team AeroSense (Haris 24F-AI-130, Sapna 24F-AI-150, Nimoon 24F-AI-145)
"""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler

# Project modules.
import theme
import data_loader
import preprocessor
import visualizer
import clustering
import forecasting
import neural_network
import evaluator

# ---------------------------------------------------------------------------
# Page configuration + global theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(page_title="AeroSense AI", layout="wide")
st.markdown(theme.get_custom_css(), unsafe_allow_html=True)



# ===========================================================================
# Cached data + model helpers
# ===========================================================================
@st.cache_data(show_spinner=False)
def get_data():
    """Load, clean and encode the dataset once and cache the result.

    Returns:
        pandas.DataFrame: The model-ready dataset.
    """
    df = data_loader.load_data()
    df = preprocessor.clean_data(df)
    df = preprocessor.encode_categories(df)
    return df


@st.cache_resource(show_spinner=False)
def get_clustering(_df):
    """Run KMeans once and cache the labels, model and per-city zones.

    The leading underscore on _df tells Streamlit not to hash the DataFrame.

    Args:
        _df (pandas.DataFrame): The dataset.

    Returns:
        dict: scaled features, labels, model and city->zone mapping.
    """
    scaled = StandardScaler().fit_transform(
        _df[["pm25", "pm10", "no2", "aqi"]].values)
    optimal_k, _ = clustering.find_optimal_k(scaled)
    labels, model = clustering.apply_kmeans(scaled, optimal_k)
    city_zones = clustering.get_city_risk_zones(_df, labels)
    return {"scaled": scaled, "labels": labels, "model": model,
            "city_zones": city_zones}


@st.cache_resource(show_spinner=False)
def get_forecast_models(_df):
    """Build the next-day table, train classifiers + baselines, run the audit.

    Args:
        _df (pandas.DataFrame): The dataset.

    Returns:
        dict: forecast frame, classifier results and leakage audit rows.
    """
    frame = forecasting.build_forecast_frame(_df)
    return {"frame": frame,
            "cls": forecasting.evaluate_forecast_classifiers(frame),
            "audit": forecasting.leakage_audit(_df)}


@st.cache_resource(show_spinner=False)
def get_nn_predictor(_df):
    """Train the next-day PM2.5 network once (scaler fitted on train only).

    Args:
        _df (pandas.DataFrame): The dataset.

    Returns:
        dict: model, fitted scaler, test metrics and the persistence baseline.
    """
    frame = forecasting.build_forecast_frame(_df)
    X_tr, y_tr, X_te, y_te = forecasting.regression_split(frame)
    scaler = StandardScaler().fit(X_tr)
    model = neural_network.build_model(X_tr.shape[1])
    neural_network.train_model(model, scaler.transform(X_tr), y_tr, epochs=60)
    mse, mae = neural_network.evaluate_nn(model, scaler.transform(X_te), y_te)
    return {"model": model, "scaler": scaler, "mse": mse, "mae": mae,
            "persistence_mae": forecasting.persistence_pm25_mae(frame)}


def aqi_to_category(aqi):
    """Map an AQI value to its category text (matches data_loader thresholds).

    Args:
        aqi (float): AQI value.

    Returns:
        str: Good / Moderate / Unhealthy / Hazardous.
    """
    if aqi <= 50:
        return "Good"
    elif aqi <= 150:
        return "Moderate"
    elif aqi <= 300:
        return "Unhealthy"
    return "Hazardous"


def category_to_zone_color(category):
    """Return the brand colour for a given AQI category.

    Args:
        category (str): AQI category text.

    Returns:
        str: Hex colour from the theme palette.
    """
    # Good/Moderate map to friendlier colours; worse categories to coral.
    mapping = {"Good": theme.MINT, "Moderate": theme.AMBER,
               "Unhealthy": theme.CORAL, "Hazardous": theme.CORAL}
    return mapping.get(category, theme.MUTED)


def kpi_card(label, value):
    """Render a single KPI tile using the themed card CSS.

    Args:
        label (str): The metric caption.
        value (str): The metric value to display.
    """
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-value'>{value}</div>"
        f"<div class='kpi-label'>{label}</div></div>",
        unsafe_allow_html=True)


# ===========================================================================
# PAGES
# ===========================================================================
def page_home(df):
    """Render the Home page: hero banner, team credits and KPI tiles."""
    st.markdown(
        "<div class='hero-banner'><h1>AeroSense AI</h1>"
        "<p>Pakistan Air Quality Prediction &amp; Risk Zone Analyzer</p></div>",
        unsafe_allow_html=True)

    st.subheader("Project Team")
    st.markdown(
        "- **Muhammad Haris** - 24F-AI-130 *(Lead)*\n"
        "- **Sapna Bai** - 24F-AI-150\n"
        "- **Nimoon** - 24F-AI-145")
    st.caption("AI-2201 Programming for AI - Lab 14 Complex Computing "
               "Activity - DUET, Karachi")

    st.subheader("Project at a Glance")
    col1, col2, col3 = st.columns(3)
    with col1:
        kpi_card("Total Records", f"{len(df):,}")
    with col2:
        kpi_card("Cities Monitored", f"{df['city'].nunique()}")
    with col3:
        kpi_card("Date Range",
                 f"{df['date'].min()} - {df['date'].max()}")

    st.info("Use the sidebar to explore data, visualisations, risk zones, "
            "classification results and the live neural-network predictor.")
    st.warning("The dataset is synthetic: data_loader.py generates it with "
               "NumPy (seasonal pattern + random noise). Results show the "
               "method, not real Pakistani air quality.")


def page_data_explorer(df):
    """Render the Data Explorer page: filters, table and summary stats."""
    st.header("Data Explorer")

    # City filter (multiselect) + date range slider.
    cities = sorted(df["city"].unique())
    selected = st.multiselect("Filter by city", cities, default=cities)

    dates = pd.to_datetime(df["date"])
    min_date, max_date = dates.min().date(), dates.max().date()
    start, end = st.slider("Date range", min_value=min_date,
                           max_value=max_date, value=(min_date, max_date))

    # Apply the filters to a working copy.
    mask = (df["city"].isin(selected)) & \
           (dates.dt.date >= start) & (dates.dt.date <= end)
    filtered = df[mask]

    st.caption(f"Showing **{len(filtered):,}** of {len(df):,} rows.")
    st.dataframe(filtered, use_container_width=True, height=360)

    st.subheader("Summary Statistics")
    st.dataframe(filtered.describe(), use_container_width=True)


def page_visualizations(df):
    """Render the Visualizations page with one tab per chart type."""
    st.header("Visualizations")
    tabs = st.tabs(["AQI Trend", "City Comparison", "Correlation",
                    "Distribution", "Boxplot", "Violin", "Scatter", "Pairplot"])

    with tabs[0]:
        city = st.selectbox("Choose a city", sorted(df["city"].unique()),
                            index=sorted(df["city"].unique()).index("Lahore"))
        st.pyplot(visualizer.plot_aqi_trend(df, city))
    with tabs[1]:
        st.pyplot(visualizer.plot_city_comparison(df))
    with tabs[2]:
        st.pyplot(visualizer.plot_correlation_heatmap(df))
    with tabs[3]:
        pollutant = st.selectbox("Pollutant", ["pm25", "pm10", "no2", "aqi"])
        st.pyplot(visualizer.plot_pollutant_distribution(df, pollutant))
    with tabs[4]:
        st.pyplot(visualizer.plot_boxplot_by_city(df, "pm25"))
    with tabs[5]:
        st.pyplot(visualizer.plot_violin_by_city(df, "pm25"))
    with tabs[6]:
        st.pyplot(visualizer.plot_scatter(df, "temperature", "pm25"))
    with tabs[7]:
        with st.spinner("Building pairplot..."):
            st.pyplot(visualizer.plot_pairplot(df))


def page_risk_zones(df):
    """Render the Risk Zones page: elbow, clusters and zone cards."""
    st.header("Risk Zones (KMeans Clustering)")
    with st.spinner("Clustering cities into risk zones..."):
        bundle = get_clustering(df)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Elbow Method")
        _, elbow_fig = clustering.find_optimal_k(bundle["scaled"])
        st.pyplot(elbow_fig)
    with col2:
        st.subheader("Cluster Scatter")
        st.pyplot(clustering.visualize_clusters(
            bundle["scaled"], bundle["labels"], bundle["model"], df=df))

    st.subheader("City Risk Classification")
    zone_cols = st.columns(len(bundle["city_zones"]))
    for col, (city, zone) in zip(zone_cols, bundle["city_zones"].items(), strict=False):
        color = theme.RISK_COLORS[zone]
        with col:
            st.markdown(
                f"<div class='zone-card' style='background:{color};'>"
                f"<div style='font-size:1.1rem;'>{city}</div>"
                f"<div style='font-size:1.4rem;'>{zone}</div></div>",
                unsafe_allow_html=True)


def page_classification(df):
    """Tomorrow's AQI category: models vs baselines, plus the leakage audit."""
    st.header("Classification - tomorrow's AQI category")
    with st.spinner("Training classifiers..."):
        bundle = get_forecast_models(df)
    cls = bundle["cls"]
    st.caption(f"Chronological split: trained on days before "
               f"{cls['cutoff']:%d %b %Y}, tested on the days after. "
               "The scaler is fitted on training rows only.")

    st.subheader("Models vs baselines")
    st.dataframe(pd.DataFrame(
        [{"Model": s.name, "Accuracy": round(s.accuracy, 3),
          "Balanced accuracy": round(s.balanced_accuracy, 3),
          "Macro F1": round(s.macro_f1, 3)} for s in cls["scores"]]),
        hide_index=True, use_container_width=True)
    st.info("Accuracy looks high for every row because most test days are "
            "'Unhealthy'. Balanced accuracy and macro F1 show what each model "
            "actually adds over always guessing 'Unhealthy'.")

    st.subheader("Confusion Matrices")
    cm1, cm2 = st.columns(2)
    for col, name in zip((cm1, cm2), ("KNN (k=15)", "Decision Tree (depth 4)"), strict=True):
        with col:
            st.pyplot(evaluator.plot_confusion_matrix(
                cls["y_test"], cls["predictions"][name], name))

    st.subheader("Leakage audit - why the first version scored 99%")
    st.markdown(
        "The AQI category is calculated from PM2.5. When PM2.5 is an input, "
        "a tree only has to learn the breakpoints, so a near-perfect score "
        "says nothing about air quality.")
    st.dataframe(pd.DataFrame(bundle["audit"],
                              columns=["Setup", "Accuracy", "Balanced accuracy"])
                 .round(3), hide_index=True, use_container_width=True)


def page_neural_network(df):
    """Next-day PM2.5 forecast from today's readings."""
    st.header("Neural Network - tomorrow's PM2.5")
    with st.spinner("Preparing the model (first run trains it)..."):
        bundle = get_nn_predictor(df)

    c1, c2 = st.columns(2)
    c1.metric("Network test MAE", f"{bundle['mae']:.2f} ug/m3")
    c2.metric("Persistence baseline MAE", f"{bundle['persistence_mae']:.2f} ug/m3",
              help="Predict tomorrow = today. The network has to beat this.")

    col1, col2 = st.columns(2)
    with col1:
        city = st.selectbox("City", forecasting.CITIES)
        day = st.date_input("Today's date", value=pd.Timestamp("2023-12-01"))
        temperature = st.slider("Temperature (C)", 0.0, 50.0, 18.0, 0.5)
        humidity = st.slider("Humidity (%)", 10.0, 100.0, 65.0, 1.0)
    with col2:
        wind_speed = st.slider("Wind speed (km/h)", 0.0, 25.0, 8.0, 0.5)
        pm25 = st.slider("Today's PM2.5 (ug/m3)", 3.0, 300.0, 120.0, 1.0)
        pm10 = st.slider("Today's PM10 (ug/m3)", 5.0, 500.0, 180.0, 1.0)
        no2 = st.slider("Today's NO2 (ug/m3)", 2.0, 120.0, 45.0, 1.0)

    if st.button("Forecast tomorrow"):
        doy = pd.Timestamp(day).dayofyear
        row = {"temperature": temperature, "humidity": humidity,
               "wind_speed": wind_speed, "pm25": pm25, "pm10": pm10, "no2": no2,
               "doy_sin": np.sin(2 * np.pi * doy / 365.0),
               "doy_cos": np.cos(2 * np.pi * doy / 365.0)}
        for c in forecasting.CITIES:
            row[f"city_{c}"] = int(c == city)
        features = pd.DataFrame([row])[forecasting.FORECAST_FEATURES]
        scaled = bundle["scaler"].transform(features)
        predicted = float(np.asarray(bundle["model"].predict(scaled, verbose=0)).flatten()[0])
        aqi = data_loader._pm25_to_aqi(predicted)
        category = aqi_to_category(aqi)
        color = category_to_zone_color(category)
        st.markdown(
            f"<div class='zone-card' style='background:{color};"
            f"text-align:center;padding:1.6rem;'>"
            f"<div style='font-size:1rem;'>Forecast PM2.5 for tomorrow</div>"
            f"<div style='font-size:2.4rem;'>{predicted:.1f} ug/m3</div>"
            f"<div style='font-size:1.1rem;'>Estimated AQI {aqi} - "
            f"{category}</div></div>",
            unsafe_allow_html=True)
        st.caption("Trained on synthetic data - a teaching model, not a real forecast.")


def page_about():
    """Render the About page: team, course details and syllabus mapping."""
    st.header("About AeroSense AI")
    st.markdown(
        "**AeroSense AI** is an end-to-end machine-learning system and "
        "dashboard built for the final lab project of **AI-2201 Programming "
        "for AI** at **DUET, Karachi**.")

    st.subheader("Team")
    st.markdown(
        "| Name | Roll No | Role |\n|------|---------|------|\n"
        "| Muhammad Haris | 24F-AI-130 | Lead |\n"
        "| Sapna Bai | 24F-AI-150 | Member |\n"
        "| Nimoon | 24F-AI-145 | Member |")

    st.subheader("Syllabus Mapping")
    st.markdown(
        "| Lab | Topic | Where used |\n|-----|-------|------------|\n"
        "| Lab 3 | OOP | City/Sensor/AQIRecord classes |\n"
        "| Lab 4 | Data Structures | lists/dicts/tuples in data layer |\n"
        "| Lab 5 | NumPy | statistics + normalization |\n"
        "| Lab 6 | Pandas | cleaning, filtering, groupby |\n"
        "| Lab 8 | Matplotlib | line/bar/hist/scatter |\n"
        "| Lab 9 | Seaborn | heatmap/box/violin/pairplot |\n"
        "| Lab 11 | Classification | KNN + Decision Tree (next-day category) |\n"
        "| Lab 12 | Clustering | KMeans + Elbow |\n"
        "| Lab 13 | Neural Network | Keras Sequential |")


# ===========================================================================
# Sidebar navigation + router
# ===========================================================================
def main():
    """Build the sidebar and route to the selected page."""
    st.sidebar.markdown(
        "<div class='sidebar-title'>AeroSense AI</div>"
        "<div class='sidebar-sub'>Air Quality Analyzer</div>",
        unsafe_allow_html=True)

    pages = {
        "Home": page_home,
        "Data Explorer": page_data_explorer,
        "Visualizations": page_visualizations,
        "Risk Zones": page_risk_zones,
        "Classification": page_classification,
        "Neural Network": page_neural_network,
        "About": page_about,
    }
    choice = st.sidebar.radio("Navigate", list(pages.keys()),
                              label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.caption("Team: Haris - Sapna - Nimoon\nDUET Karachi")

    # Load the (cached) dataset once and dispatch to the chosen page.
    df = get_data()
    if choice == "About":
        page_about()            # The About page needs no data
    else:
        pages[choice](df)


if __name__ == "__main__":
    main()
