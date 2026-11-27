"""
visualizer.py
=============
All Matplotlib (Lab 8) and Seaborn (Lab 9) charts, themed with the
AeroSense Atmospheric palette.

Design note
-----------
Every plotting function RETURNS its Matplotlib figure. This lets the
Streamlit dashboard render it with st.pyplot(fig), while the CLI pipeline
(main.py) can save the same figure to outputs/plots/. Pass save=True to also
write a PNG.

Author: Team AeroSense (Haris 24F-AI-130, Sapna 24F-AI-150, Nimoon 24F-AI-145)
"""

import os
import matplotlib
matplotlib.use("Agg")             # Headless backend: safe for servers/Streamlit
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

import theme   # Brand colours + apply_plot_theme()

PLOTS_DIR = os.path.join("outputs", "plots")
theme.apply_plot_theme()          # Apply the palette to every figure made here


def _maybe_save(fig, filename, save):
    """Optionally save a figure to outputs/plots/.

    Args:
        fig (matplotlib.figure.Figure): Figure to save.
        filename (str): Output PNG name.
        save (bool): Save only when True.
    """
    if not save:
        return
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(f"[visualizer] Saved {path}")


def plot_aqi_trend(df, city, save=False):
    """Line plot of AQI over time for one city (Lab 8: line plot).

    Args:
        df (pandas.DataFrame): Dataset with date/city/aqi.
        city (str): City to plot.
        save (bool): Whether to also save a PNG.

    Returns:
        matplotlib.figure.Figure: The trend figure.
    """
    city_df = df[df["city"] == city].copy()
    city_df["date"] = pd.to_datetime(city_df["date"])
    city_df = city_df.sort_values("date")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(city_df["date"], city_df["aqi"],
            color=theme.SKY_CYAN, linewidth=1.6, label=f"{city} AQI")
    ax.set_title(f"AQI Trend Over Time - {city}")
    ax.set_xlabel("Date")
    ax.set_ylabel("AQI (0-500)")
    ax.legend()
    _maybe_save(fig, f"aqi_trend_{city.lower()}.png", save)
    return fig


def plot_city_comparison(df, save=False):
    """Bar chart of average PM2.5 per city (Lab 8: bar chart).

    Returns:
        matplotlib.figure.Figure: The comparison figure.
    """
    avg_pm25 = df.groupby("city")["pm25"].mean().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(avg_pm25.index, avg_pm25.values,
                  color=theme.CITY_PALETTE, label="Average PM2.5")
    for bar in bars:   # Label each bar with its value
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{bar.get_height():.1f}", ha="center", fontsize=9,
                color=theme.CHARCOAL)
    ax.set_title("Average PM2.5 by City")
    ax.set_xlabel("City")
    ax.set_ylabel("Average PM2.5 (ug/m3)")
    ax.legend()
    _maybe_save(fig, "city_comparison_pm25.png", save)
    return fig


def plot_correlation_heatmap(df, save=False):
    """Seaborn heatmap of feature correlations (Lab 9).

    Returns:
        matplotlib.figure.Figure: The heatmap figure.
    """
    corr = df.select_dtypes(include="number").corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    # A cyan->coral diverging map fits the brand and reads clearly.
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                square=True, ax=ax, cbar_kws={"label": "Correlation"})
    ax.set_title("Correlation Heatmap")
    _maybe_save(fig, "correlation_heatmap.png", save)
    return fig


def plot_pollutant_distribution(df, column="pm25", save=False):
    """Histogram + KDE of a pollutant (Lab 8 histogram + Lab 9 KDE).

    Returns:
        matplotlib.figure.Figure: The distribution figure.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df[column], kde=True, color=theme.SKY_CYAN, bins=40, ax=ax,
                 label=f"{column} distribution")
    ax.set_title(f"Distribution of {column.upper()} (Histogram + KDE)")
    ax.set_xlabel(f"{column.upper()} value")
    ax.set_ylabel("Frequency")
    ax.legend()
    _maybe_save(fig, f"distribution_{column}.png", save)
    return fig


def plot_boxplot_by_city(df, column="pm25", save=False):
    """Seaborn boxplot of a pollutant grouped by city (Lab 9: boxplot).

    Returns:
        matplotlib.figure.Figure: The boxplot figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x="city", y=column, hue="city",
                palette=theme.CITY_PALETTE, legend=False, ax=ax)
    ax.set_title(f"{column.upper()} Spread by City (Boxplot)")
    ax.set_xlabel("City")
    ax.set_ylabel(f"{column.upper()} value")
    _maybe_save(fig, f"boxplot_{column}_by_city.png", save)
    return fig


def plot_violin_by_city(df, column="pm25", save=False):
    """Seaborn violin plot of a pollutant grouped by city (Lab 9: violin).

    Returns:
        matplotlib.figure.Figure: The violin figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.violinplot(data=df, x="city", y=column, hue="city",
                   palette=theme.CITY_PALETTE, legend=False, ax=ax)
    ax.set_title(f"{column.upper()} Density by City (Violin)")
    ax.set_xlabel("City")
    ax.set_ylabel(f"{column.upper()} value")
    _maybe_save(fig, f"violin_{column}_by_city.png", save)
    return fig


def plot_scatter(df, x="temperature", y="pm25", save=False):
    """Scatter plot of two numeric columns, coloured by city (Lab 8: scatter).

    Returns:
        matplotlib.figure.Figure: The scatter figure.
    """
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=df, x=x, y=y, hue="city",
                    palette=theme.CITY_PALETTE, alpha=0.6, s=25, ax=ax)
    ax.set_title(f"{y.upper()} vs {x.upper()}")
    ax.set_xlabel(x.replace("_", " ").title())
    ax.set_ylabel(y.upper())
    ax.legend(title="City", fontsize=8)
    _maybe_save(fig, f"scatter_{x}_vs_{y}.png", save)
    return fig


def plot_pairplot(df, save=False):
    """Seaborn pairplot of the main pollutants coloured by city (Lab 9).

    Returns:
        matplotlib.figure.Figure: The pairplot figure.
    """
    cols = ["pm25", "pm10", "no2", "aqi", "city"]
    sample_df = df[cols].sample(n=min(400, len(df)), random_state=42)
    grid = sns.pairplot(sample_df, hue="city", palette=theme.CITY_PALETTE,
                        corner=True, plot_kws={"alpha": 0.6, "s": 18})
    grid.figure.suptitle("Pairwise Relationships Between Pollutants", y=1.02)
    _maybe_save(grid.figure, "pairplot_pollutants.png", save)
    return grid.figure


def generate_all_plots(df):
    """Build and save every chart to disk (used by the CLI pipeline).

    Args:
        df (pandas.DataFrame): The cleaned dataset.
    """
    # Close each figure after saving to keep memory usage low in the CLI run.
    for fig in [
        plot_aqi_trend(df, "Lahore", save=True),
        plot_city_comparison(df, save=True),
        plot_correlation_heatmap(df, save=True),
        plot_pollutant_distribution(df, "pm25", save=True),
        plot_boxplot_by_city(df, "pm25", save=True),
        plot_violin_by_city(df, "pm25", save=True),
        plot_scatter(df, "temperature", "pm25", save=True),
        plot_pairplot(df, save=True),
    ]:
        plt.close(fig)


# Quick self-test.
if __name__ == "__main__":
    from data_loader import load_data
    from preprocessor import clean_data
    generate_all_plots(clean_data(load_data()))
