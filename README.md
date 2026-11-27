# AeroSense — air-quality forecasting with a leakage audit

[![CI](https://github.com/M-Haris346/aerosense-aqi/actions/workflows/ci.yml/badge.svg)](https://github.com/M-Haris346/aerosense-aqi/actions/workflows/ci.yml)

A Streamlit dashboard and Python pipeline that explores daily air quality for five Pakistani cities (Karachi,
Lahore, Islamabad, Faisalabad and Peshawar), groups the cities into risk zones, and forecasts **tomorrow's**
PM2.5 and AQI category.

> **The data is synthetic.** `data_loader.py` generates one year of daily readings with NumPy: a seasonal
> pattern (worse in winter) plus random noise. The project demonstrates method, not real Pakistani air quality.

Coursework for *AI-2201 Programming for AI* (Lab 14), DUET Karachi. Team: **Muhammad Haris** (lead), Sapna Bai,
Nimoon.

![Classification page: models compared with baselines](docs/dashboard-classification.png)

---

## The interesting part: our first result was wrong

The first version reported **99.5% accuracy** for a decision tree predicting the AQI category. That number was
meaningless. The AQI category is *calculated* from PM2.5 (US-EPA breakpoints), and PM2.5 was one of the inputs, so
the tree only had to learn the breakpoint table. This is **target leakage**.

The fix turned the task into a real forecast and changed how it is evaluated:

| Problem in v1 | Fix |
| --- | --- |
| Target computed from an input (PM2.5 → AQI → category) | Predict **tomorrow's** category and PM2.5 from **today's** readings |
| Random train/test split on daily time series | **Chronological split**: train before 19 Oct 2023, test after |
| Scaler fitted on all rows before splitting | Scaler fitted on training rows only (`Pipeline`) |
| Accuracy on a dataset that is ~80% "Unhealthy" | Balanced accuracy and macro F1, next to accuracy |
| No baselines | "Always the majority class" and **persistence** (tomorrow = today) |

`forecasting.leakage_audit()` re-runs the original setup next to the fixed one (`python main.py`,
`outputs/results.txt`):

| Setup (Decision Tree unless named) | Accuracy | Balanced acc. |
| --- | ---: | ---: |
| v1: today's category, PM2.5 in the inputs, random split | 0.995 | 0.666 |
| Today's category, PM2.5 and PM10 removed, random split | 0.825 | 0.365 |
| Fixed: tomorrow's category — majority-class baseline | 0.945 | 0.333 |
| Fixed: tomorrow's category — persistence baseline | 0.921 | 0.412 |
| Fixed: tomorrow's category — KNN (k = 15) | 0.948 | 0.527 |
| Fixed: tomorrow's category — Decision Tree (depth 4) | 0.948 | 0.369 |

**Tomorrow's PM2.5** (chronological split, scikit-learn network, `AEROSENSE_BACKEND=sklearn`):

| Model | Test MAE (µg/m³) |
| --- | ---: |
| Persistence (tomorrow = today) | 10.30 |
| Neural network (64 → 32, ReLU) | 7.74 |

### What these numbers do and don't say

- The network's error is **~25% lower than persistence**. It learned the seasonal pattern instead of copying today.
- The generator adds independent N(0, 9) noise to each day's PM2.5, so no model can get below
  **9·√(2/π) ≈ 7.2 µg/m³** MAE. 7.74 is close to that floor; more tuning would mostly fit noise.
- For the category, only KNN clearly beats the baselines on balanced accuracy. The test period
  (19 Oct – 31 Dec) is winter: 345 of 365 test days are "Unhealthy", 18 "Moderate", 2 "Hazardous". The models
  never correctly predict "Hazardous". All four accuracies are within 3 points of always saying
  "Unhealthy", which is why accuracy alone is the wrong metric here.
- Everything above is measured on synthetic data. On real sensor data the noise is not independent and the
  seasonal pattern is not this clean, so these exact numbers would not transfer.

---

## What's in it

| Module | What it does |
| --- | --- |
| `data_loader.py` | `City` / `Sensor` / `AQIRecord` classes, EPA PM2.5 → AQI conversion, synthetic data generator |
| `preprocessor.py` | Duplicate removal, mean imputation, label encoding |
| `forecasting.py` | Next-day pairing (same city, consecutive days only), chronological split, baselines, leakage audit |
| `clustering.py` | KMeans risk zones with the elbow method |
| `neural_network.py` | Keras Sequential regressor; scikit-learn `MLPRegressor` fallback |
| `visualizer.py`, `theme.py` | Matplotlib/Seaborn charts in one colour theme |
| `app.py` | 7-page Streamlit dashboard |
| `main.py` | Runs the whole pipeline and writes `outputs/` |
| `tests/` | 23 tests (pytest) |

The tests check, among other things, that:

- no feature comes from tomorrow;
- each target really is the same city's next calendar day, and a gap in dates never creates a pair;
- every training date is earlier than every test date;
- the network beats persistence and KNN beats the majority class;
- every dashboard page renders without an exception (Streamlit `AppTest`).

---

## Run it

Requires Python 3.10–3.12 for the Keras path. On 3.13+, TensorFlow is skipped and the scikit-learn network is
used automatically.

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements-dev.txt

streamlit run app.py             # dashboard at http://localhost:8501
python main.py                   # full pipeline -> outputs/plots + outputs/results.txt
pytest -q                        # tests
```

On Windows, `run_dashboard.bat` creates the venv on first run and starts the dashboard.

Set `AEROSENSE_BACKEND=sklearn` to force the scikit-learn network. CI does this so results are reproducible
without TensorFlow. Keras results are close but not identical between runs.

---

## Limitations

- Synthetic data, one year, five cities. There is no real sensor feed, and there is no deployment.
- The "Good" and "Hazardous" classes have 1 and 5 days in the whole dataset. The models cannot learn them.
- The AQI categories follow the course brief (Good ≤ 50, Moderate ≤ 150, Unhealthy ≤ 300, Hazardous > 300),
  which merges several official US-EPA bands.
- KMeans risk zones are descriptive groupings of the synthetic data, not a health assessment.

## How this was built

The team wrote v1 as coursework. Muhammad Haris later audited it and rebuilt the evaluation: the leakage
audit, the next-day task, the chronological split, the baselines, the tests and CI. He used Claude (Anthropic) as a
pair-programmer for that rework.

## License

MIT — see [LICENSE](LICENSE).
