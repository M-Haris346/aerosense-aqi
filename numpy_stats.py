"""
numpy_stats.py
==============
Pure-NumPy statistics for the pollutant columns.

Covers Lab 5 (NumPy arrays, statistics, normalization).

Author: Team AeroSense (Haris 24F-AI-130, Sapna 24F-AI-150, Nimoon 24F-AI-145)
"""

import numpy as np


def compute_stats(arr):
    """Compute descriptive statistics for a 1-D numeric array.

    Args:
        arr (array-like): The numbers to summarise.

    Returns:
        dict: mean, median, std, var, min, max.
    """
    arr = np.asarray(arr, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "var": float(np.var(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def normalize(arr):
    """Min-max normalize an array to the 0-1 range.

    Returns zeros if every value is identical (avoids divide-by-zero).

    Args:
        arr (array-like): The numbers to normalize.

    Returns:
        numpy.ndarray: Normalized values in [0, 1].
    """
    arr = np.asarray(arr, dtype=float)
    spread = np.max(arr) - np.min(arr)
    if spread == 0:
        return np.zeros_like(arr)
    return (arr - np.min(arr)) / spread


def build_stats_table(df, pollutants=("pm25", "pm10", "no2", "aqi")):
    """Return a list of stat dicts (one per pollutant) for display/printing.

    Args:
        df (pandas.DataFrame): The dataset.
        pollutants (tuple[str]): Columns to summarise.

    Returns:
        list[dict]: Each dict has 'pollutant' plus the computed statistics.
    """
    table = []   # Lab 4: list of dicts, easy to render in Streamlit too
    for pollutant in pollutants:
        if pollutant in df.columns:
            stats = compute_stats(df[pollutant].values)
            stats["pollutant"] = pollutant
            table.append(stats)
    return table


def print_pollutant_stats(df, pollutants=("pm25", "pm10", "no2", "aqi")):
    """Print a neat statistics table for each pollutant.

    Args:
        df (pandas.DataFrame): The dataset.
        pollutants (tuple[str]): Columns to summarise.
    """
    print(f"{'Pollutant':<10}{'Mean':>10}{'Median':>10}{'Std':>10}"
          f"{'Min':>10}{'Max':>10}")
    print("-" * 60)
    for row in build_stats_table(df, pollutants):
        print(f"{row['pollutant']:<10}{row['mean']:>10.2f}{row['median']:>10.2f}"
              f"{row['std']:>10.2f}{row['min']:>10.2f}{row['max']:>10.2f}")


# Quick self-test.
if __name__ == "__main__":
    from data_loader import load_data
    from preprocessor import clean_data
    print_pollutant_stats(clean_data(load_data()))
