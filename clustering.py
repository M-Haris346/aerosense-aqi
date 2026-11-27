"""
clustering.py
=============
Unsupervised risk-zone analysis: groups readings into Safe / Moderate /
Hazardous zones using KMeans and the Elbow Method.

Covers Lab 12 (KMeans + Elbow Method). Plots are themed and RETURN figures
so both the CLI and the Streamlit app can use them.

Author: Team AeroSense (Haris 24F-AI-130, Sapna 24F-AI-150, Nimoon 24F-AI-145)
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

import theme

PLOTS_DIR = os.path.join("outputs", "plots")
theme.apply_plot_theme()

# Risk zones ordered cleanest -> dirtiest (matches theme.RISK_COLORS keys).
RISK_ZONE_NAMES = ["Safe", "Moderate", "Hazardous"]


def find_optimal_k(X, k_range=range(1, 11), save=False):
    """Run the Elbow Method and return the chosen k plus its figure.

    Args:
        X (numpy.ndarray): Scaled feature matrix.
        k_range (range): Candidate k values to test.
        save (bool): Whether to save the elbow PNG.

    Returns:
        tuple: (optimal_k, elbow_figure).
    """
    inertias = []   # Within-cluster sum of squares for each k
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X)
        inertias.append(model.inertia_)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(k_range), inertias, "o-", color=theme.DEEP_NAVY,
            label="Inertia")
    ax.set_title("Elbow Method for Optimal k")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia")
    ax.legend()
    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        fig.savefig(os.path.join(PLOTS_DIR, "elbow_method.png"),
                    dpi=110, bbox_inches="tight")
        print(f"[clustering] Saved {os.path.join(PLOTS_DIR, 'elbow_method.png')}")

    # We want exactly three risk zones, so k is fixed at 3.
    optimal_k = 3
    print(f"[clustering] Using k = {optimal_k} (Safe/Moderate/Hazardous).")
    return optimal_k, fig


def apply_kmeans(X, k):
    """Fit KMeans and return cluster labels plus the fitted model.

    Args:
        X (numpy.ndarray): Scaled feature matrix.
        k (int): Number of clusters.

    Returns:
        tuple: (labels array, fitted KMeans model).
    """
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    print(f"[clustering] Assigned {len(labels)} points to {k} clusters.")
    return labels, model


def rank_clusters_by_severity(df, labels, severity_col="aqi"):
    """Rename arbitrary cluster ids to risk-zone names by average AQI.

    Args:
        df (pandas.DataFrame): Dataset (same order as labels).
        labels (numpy.ndarray): Cluster id per row.
        severity_col (str): Column used to rank clusters.

    Returns:
        dict: cluster id -> risk-zone name.
    """
    df = df.copy()
    df["_cluster"] = labels
    avg_severity = df.groupby("_cluster")[severity_col].mean().sort_values()
    # The lowest-AQI cluster becomes "Safe", and so on.
    return {cid: RISK_ZONE_NAMES[rank]
            for rank, cid in enumerate(avg_severity.index)}


def get_city_risk_zones(df, labels):
    """Determine the dominant risk zone for each city.

    Args:
        df (pandas.DataFrame): Dataset (same order as labels).
        labels (numpy.ndarray): Cluster id per row.

    Returns:
        dict: city name -> dominant risk-zone name.
    """
    zone_map = rank_clusters_by_severity(df, labels)
    df = df.copy()
    df["risk_zone"] = [zone_map[label] for label in labels]

    city_zones = {}
    for city in sorted(df["city"].unique()):
        # The most frequent zone for a city is its overall classification.
        city_zones[city] = df[df["city"] == city]["risk_zone"].mode()[0]
    return city_zones


def report_city_risk_zones(df, labels):
    """Print the dominant risk zone per city (CLI helper).

    Args:
        df (pandas.DataFrame): Dataset.
        labels (numpy.ndarray): Cluster id per row.

    Returns:
        dict: city -> risk zone.
    """
    city_zones = get_city_risk_zones(df, labels)
    print("\n[clustering] Dominant risk zone per city:")
    for city, zone in city_zones.items():
        print(f"   - {city:<12} -> {zone}")
    return city_zones


def visualize_clusters(X, labels, model, df=None,
                       feature_names=("PM2.5", "PM10"), save=False):
    """2-D scatter of clusters with centroids, themed by risk zone.

    Args:
        X (numpy.ndarray): Scaled feature matrix.
        labels (numpy.ndarray): Cluster id per row.
        model (KMeans): Fitted model (for centroids).
        df (pandas.DataFrame | None): Used to colour points by risk zone.
        feature_names (tuple): Axis labels for the two plotted dims.
        save (bool): Whether to save the PNG.

    Returns:
        matplotlib.figure.Figure: The cluster scatter figure.
    """
    fig, ax = plt.subplots(figsize=(9, 6))

    if df is not None:
        # Colour each point by its named risk zone for an intuitive view.
        zone_map = rank_clusters_by_severity(df, labels)
        point_colors = [theme.RISK_COLORS[zone_map[label]] for label in labels]
        ax.scatter(X[:, 0], X[:, 1], c=point_colors, alpha=0.5, s=20)
        # Build a manual legend mapping zone -> colour.
        handles = [plt.Line2D([0], [0], marker="o", linestyle="",
                              markerfacecolor=color, markeredgecolor="none",
                              markersize=9, label=zone)
                   for zone, color in theme.RISK_COLORS.items()]
        ax.legend(handles=handles, title="Risk zone")
    else:
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", alpha=0.5, s=20)

    # Centroids as bold navy X markers.
    centroids = model.cluster_centers_
    ax.scatter(centroids[:, 0], centroids[:, 1], c=theme.DEEP_NAVY,
               marker="X", s=240, edgecolor="white", linewidths=1.5,
               label="Centroids", zorder=5)
    ax.set_title("KMeans Risk-Zone Clusters")
    ax.set_xlabel(f"{feature_names[0]} (scaled)")
    ax.set_ylabel(f"{feature_names[1]} (scaled)")

    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        fig.savefig(os.path.join(PLOTS_DIR, "kmeans_clusters.png"),
                    dpi=110, bbox_inches="tight")
        print(f"[clustering] Saved {os.path.join(PLOTS_DIR, 'kmeans_clusters.png')}")
    return fig


# Quick self-test.
if __name__ == "__main__":
    from data_loader import load_data
    from preprocessor import clean_data
    from sklearn.preprocessing import StandardScaler

    data = clean_data(load_data())
    scaled = StandardScaler().fit_transform(
        data[["pm25", "pm10", "no2", "aqi"]].values)
    best_k, _ = find_optimal_k(scaled, save=True)
    lbls, km = apply_kmeans(scaled, best_k)
    report_city_risk_zones(data, lbls)
    visualize_clusters(scaled, lbls, km, df=data, save=True)
