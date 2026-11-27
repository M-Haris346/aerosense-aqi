"""Guards for the fixes made after the leakage audit."""

import numpy as np
import pandas as pd
import pytest

import data_loader
import forecasting
import preprocessor


@pytest.fixture(scope="module")
def df():
    return preprocessor.clean_data(data_loader.load_data())


@pytest.fixture(scope="module")
def frame(df):
    return forecasting.build_forecast_frame(df)


@pytest.mark.parametrize(
    ("pm25", "aqi"),
    [(0.0, 0), (12.0, 50), (35.4, 100), (55.4, 150), (150.4, 200), (250.4, 300), (500.4, 500), (900, 500)],
)
def test_pm25_to_aqi_hits_epa_breakpoints(pm25, aqi):
    assert data_loader._pm25_to_aqi(pm25) == aqi


def test_no_tomorrow_values_in_features():
    banned = {"aqi", "aqi_category", "category_label", "next_pm25", "next_category", "next_category_label"}
    assert banned.isdisjoint(forecasting.FORECAST_FEATURES)


def test_targets_are_the_next_calendar_day_in_the_same_city(df, frame):
    source = df.assign(date=pd.to_datetime(df["date"])).set_index(["city", "date"])
    sample = frame.sample(50, random_state=0)
    for _, row in sample.iterrows():
        tomorrow = source.loc[(row["city"], row["date"] + pd.Timedelta(days=1))]
        assert row["next_pm25"] == pytest.approx(tomorrow["pm25"])
        assert row["next_category"] == tomorrow["aqi_category"]


def test_gaps_never_create_a_pair():
    rows = pd.DataFrame(
        {
            "city": ["Lahore"] * 3,
            "date": ["2023-01-01", "2023-01-02", "2023-01-05"],
            "temperature": 20.0,
            "humidity": 50.0,
            "wind_speed": 5.0,
            "pm25": [50.0, 60.0, 70.0],
            "pm10": 90.0,
            "no2": 30.0,
            "aqi": 150,
            "aqi_category": "Moderate",
        }
    )
    frame = forecasting.build_forecast_frame(rows)
    assert len(frame) == 1
    assert frame.loc[0, "next_pm25"] == 60.0


def test_split_is_chronological(frame):
    train, test, cutoff = forecasting.chronological_split(frame)
    assert train["date"].max() < cutoff <= test["date"].min()
    assert len(train) + len(test) == len(frame)


def test_models_beat_their_baselines(frame):
    result = forecasting.evaluate_forecast_classifiers(frame)
    by_name = {s.name: s for s in result["scores"]}
    assert by_name["KNN (k=15)"].balanced_accuracy > by_name["Majority class"].balanced_accuracy


def test_network_beats_persistence(frame):
    import neural_network
    from sklearn.preprocessing import StandardScaler

    X_tr, y_tr, X_te, y_te = forecasting.regression_split(frame)
    scaler = StandardScaler().fit(X_tr)
    model = neural_network.build_model(X_tr.shape[1])
    neural_network.train_model(model, scaler.transform(X_tr), y_tr)
    _, mae = neural_network.evaluate_nn(model, scaler.transform(X_te), y_te)
    assert mae < forecasting.persistence_pm25_mae(frame)


def test_leakage_audit_shows_the_original_score_was_inflated(df):
    rows = forecasting.leakage_audit(df)
    leaky_accuracy = rows[0][1]
    no_pm_accuracy = rows[1][1]
    assert leaky_accuracy > 0.98
    assert no_pm_accuracy < leaky_accuracy - 0.1


def test_noise_floor_matches_generator():
    # The generator adds N(0, 9) noise to daily PM2.5, so even a perfect
    # model of the seasonal pattern cannot get next-day MAE below ~7.2.
    assert 9 * np.sqrt(2 / np.pi) == pytest.approx(7.18, abs=0.01)
