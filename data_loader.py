"""
data_loader.py
==============
Data layer for AeroSense AI.

Responsibilities
----------------
1. OOP building blocks (City, Sensor, AQIRecord)            -> Lab 3
2. Use of core data structures (lists, dicts, tuples)        -> Lab 4
3. Generate a realistic synthetic dataset with NumPy         -> Lab 5
4. Load the dataset into a Pandas DataFrame                  -> Lab 6

The dataset is saved to 'dataset/pakistan_aqi.csv' on first run.

Author: Team AeroSense (Haris 24F-AI-130, Sapna 24F-AI-150, Nimoon 24F-AI-145)
"""

import os
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET_DIR = "dataset"                              # Folder for the CSV
CSV_FILE = os.path.join(DATASET_DIR, "pakistan_aqi.csv")

# Lab 4 data structures: a list of tuples describing each city
# (name, province, population_in_millions).
PAKISTAN_CITIES = [
    ("Karachi",    "Sindh",              16.0),
    ("Lahore",     "Punjab",             13.0),
    ("Islamabad",  "Federal",             1.2),
    ("Faisalabad", "Punjab",              3.6),
    ("Peshawar",   "Khyber Pakhtunkhwa",  2.3),
]

# Lab 4 dictionaries: per-city pollution & temperature baselines.
CITY_BASE_PM25 = {
    "Karachi": 48.0,
    "Lahore": 82.0,
    "Islamabad": 34.0,
    "Faisalabad": 70.0,
    "Peshawar": 62.0,
}
CITY_BASE_TEMP = {
    "Karachi": 27.0,
    "Lahore": 24.0,
    "Islamabad": 21.0,
    "Faisalabad": 25.0,
    "Peshawar": 23.0,
}


# ===========================================================================
# OOP SECTION (Lab 3)
# ===========================================================================
class City:
    """A monitored Pakistani city.

    Attributes:
        name (str): City name, e.g. "Lahore".
        province (str): Province the city belongs to.
        population (float): Population in millions.

    Methods:
        __repr__: Readable text form used when printing.
    """

    def __init__(self, name, province, population):
        """Store the city's identity attributes."""
        self.name = name
        self.province = province
        self.population = population

    def __repr__(self):
        return f"City(name={self.name}, province={self.province})"


class Sensor:
    """A physical air-quality sensor installed in a city.

    Attributes:
        id (int): Unique sensor id.
        city (str): City where the sensor lives.
        installation_date (str): Date the sensor went live (YYYY-MM-DD).
    """

    def __init__(self, sensor_id, city, installation_date):
        """Store the sensor's identity and location."""
        self.id = sensor_id
        self.city = city
        self.installation_date = installation_date

    def __repr__(self):
        return f"Sensor(id={self.id}, city={self.city})"


class AQIRecord:
    """A single day's air-quality reading.

    Attributes:
        date (str): Reading date (YYYY-MM-DD).
        city (str): City name.
        pm25 (float): Fine particulate matter.
        pm10 (float): Coarse particulate matter.
        no2 (float): Nitrogen dioxide.
        aqi (int): Overall Air Quality Index (0-500).

    Methods:
        is_hazardous: True when the reading is in the hazardous range.
    """

    def __init__(self, date, city, pm25, pm10, no2, aqi):
        """Store one daily pollution record."""
        self.date = date
        self.city = city
        self.pm25 = pm25
        self.pm10 = pm10
        self.no2 = no2
        self.aqi = aqi

    def is_hazardous(self):
        """Return True if this record's AQI is above the hazardous limit."""
        return self.aqi > 300   # Matches the 'Hazardous' category boundary

    def __repr__(self):
        return f"AQIRecord(city={self.city}, date={self.date}, aqi={self.aqi})"


# ===========================================================================
# SYNTHETIC DATA GENERATION (Lab 5)
# ===========================================================================
def _pm25_to_aqi(pm25):
    """Convert a PM2.5 concentration into a US-EPA style AQI value.

    Args:
        pm25 (float): PM2.5 concentration in micrograms/m3.

    Returns:
        int: AQI value (0-500).
    """
    # (conc_low, conc_high, aqi_low, aqi_high) bands from the EPA standard.
    breakpoints = [
        (0.0,   12.0,   0,   50),
        (12.1,  35.4,   51,  100),
        (35.5,  55.4,   101, 150),
        (55.5,  150.4,  151, 200),
        (150.5, 250.4,  201, 300),
        (250.5, 350.4,  301, 400),
        (350.5, 500.4,  401, 500),
    ]
    pm25 = max(0.0, pm25)
    for conc_low, conc_high, aqi_low, aqi_high in breakpoints:
        if conc_low <= pm25 <= conc_high:
            # Linear interpolation within the matching band.
            aqi = ((aqi_high - aqi_low) / (conc_high - conc_low)) * \
                  (pm25 - conc_low) + aqi_low
            return int(round(aqi))
    return 500


def _aqi_to_category(aqi):
    """Map an AQI value to its category using the project's thresholds.

    Thresholds: Good 0-50, Moderate 51-150, Unhealthy 151-300, Hazardous 300+.

    Args:
        aqi (int): AQI value.

    Returns:
        str: Good / Moderate / Unhealthy / Hazardous.
    """
    if aqi <= 50:
        return "Good"
    elif aqi <= 150:
        return "Moderate"
    elif aqi <= 300:
        return "Unhealthy"
    else:
        return "Hazardous"


def generate_synthetic_dataset(days=365, seed=42):
    """Create one year of realistic synthetic AQI data and save it to CSV.

    Pollution follows a seasonal pattern (worse in winter, especially for
    Lahore and Faisalabad) plus random daily noise.

    Args:
        days (int): Days of data per city (365 -> ~1825 rows for 5 cities).
        seed (int): Random seed for reproducibility.

    Returns:
        pandas.DataFrame: The generated dataset.
    """
    print("[data_loader] CSV not found -> generating synthetic dataset...")
    np.random.seed(seed)   # Reproducible randomness

    date_range = pd.date_range(start="2023-01-01", periods=days, freq="D")
    rows = []   # Lab 4: a list that accumulates dict records

    for city_name, _province, _pop in PAKISTAN_CITIES:
        base_pm25 = CITY_BASE_PM25[city_name]
        base_temp = CITY_BASE_TEMP[city_name]

        for current_date in date_range:
            # Seasonal factor: ~1 in deep winter (Jan), ~0 in summer.
            day_of_year = current_date.dayofyear
            season = np.cos(2 * np.pi * (day_of_year - 1) / 365.0)
            winter_boost = (season + 1) / 2.0

            # PM2.5 climbs strongly in winter, then add daily noise.
            pm25 = base_pm25 * (1 + 1.0 * winter_boost) + np.random.normal(0, 9)
            pm25 = max(3.0, pm25)

            # PM10 is correlated with (and larger than) PM2.5.
            pm10 = pm25 * np.random.uniform(1.3, 1.8) + np.random.normal(0, 5)
            pm10 = max(5.0, pm10)

            # NO2 loosely scales with city traffic/pollution.
            no2 = np.random.normal(35, 10) + 0.1 * pm25
            no2 = max(2.0, no2)

            # Temperature: warm in summer, cool in winter.
            temperature = base_temp + 8 * (-season) + np.random.normal(0, 2)

            # Humidity: a little higher in winter; clamped to 10-100%.
            humidity = 50 + 20 * winter_boost + np.random.normal(0, 8)
            humidity = float(np.clip(humidity, 10, 100))

            # Wind speed: random; windier days disperse pollution.
            wind_speed = np.random.uniform(2, 18)

            aqi = _pm25_to_aqi(pm25)
            aqi_category = _aqi_to_category(aqi)

            rows.append({
                "city": city_name,
                "date": current_date.strftime("%Y-%m-%d"),
                "temperature": round(temperature, 1),
                "humidity": round(humidity, 1),
                "wind_speed": round(wind_speed, 1),
                "pm25": round(pm25, 1),
                "pm10": round(pm10, 1),
                "no2": round(no2, 1),
                "aqi": aqi,
                "aqi_category": aqi_category,
            })

    df = pd.DataFrame(rows)

    # Inject a few data-quality issues so the preprocessor has real work.
    missing_idx = np.random.choice(df.index, size=18, replace=False)
    df.loc[missing_idx, "humidity"] = np.nan
    missing_idx2 = np.random.choice(df.index, size=12, replace=False)
    df.loc[missing_idx2, "no2"] = np.nan
    df = pd.concat([df, df.iloc[:6]], ignore_index=True)   # 6 duplicate rows

    # Save the CSV (creating the dataset/ folder if needed).
    try:
        os.makedirs(DATASET_DIR, exist_ok=True)
        df.to_csv(CSV_FILE, index=False)
        print(f"[data_loader] Saved {len(df)} rows to '{CSV_FILE}'.")
    except Exception as error:
        print(f"[data_loader] WARNING: could not save CSV: {error}")

    return df


def load_data():
    """Load the dataset, generating it first if the CSV is missing.

    Returns:
        pandas.DataFrame: The air-quality dataset.
    """
    try:
        if not os.path.exists(CSV_FILE):
            return generate_synthetic_dataset()
        print(f"[data_loader] Loading existing dataset '{CSV_FILE}'...")
        df = pd.read_csv(CSV_FILE)
        print(f"[data_loader] Loaded {len(df)} rows successfully.")
        return df
    except Exception as error:
        print(f"[data_loader] ERROR loading data: {error}")
        print("[data_loader] Regenerating dataset as a fallback...")
        return generate_synthetic_dataset()


# Quick self-test.
if __name__ == "__main__":
    print(City("Lahore", "Punjab", 13.0), Sensor(1, "Lahore", "2023-01-01"))
    demo = load_data()
    print(demo.head())
    print("Category counts:\n", demo["aqi_category"].value_counts())
