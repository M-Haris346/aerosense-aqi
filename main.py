"""
main.py
=======
CLI pipeline runner for AeroSense AI (the alternative entry point to the
Streamlit dashboard in app.py).

Runs the whole project end-to-end and saves every plot + a results.txt:
    1. Load data            5. Clustering (KMeans + Elbow)
    2. Clean & preprocess   6. Leakage audit
    3. NumPy statistics     7. Tomorrow's AQI category (KNN, Decision Tree, baselines)
    4. Visualisations       8. Tomorrow's PM2.5 (neural network vs persistence)
                            9. Summary

Run with:  python main.py

Author: Team AeroSense (Haris 24F-AI-130, Sapna 24F-AI-150, Nimoon 24F-AI-145)
"""

from sklearn.preprocessing import StandardScaler

import data_loader
import preprocessor
import numpy_stats
import visualizer
import clustering
import forecasting
import neural_network
import evaluator


def banner(title):
    """Print a clearly visible step header.

    Args:
        title (str): The step description.
    """
    print("\n" + "=" * 60)
    print(f"===== {title} =====")
    print("=" * 60)


def main():
    """Run the complete AeroSense AI pipeline."""
    print("\n*** AeroSense AI - Pakistan Air Quality Analyzer (CLI) ***")
    evaluator.reset_results_file()

    banner("STEP 1: DATA LOADING")
    df = data_loader.load_data()
    print(f"Dataset: {df.shape[0]} rows x {df.shape[1]} columns")

    banner("STEP 2: CLEANING & PREPROCESSING")
    df = preprocessor.clean_data(df)
    df = preprocessor.encode_categories(df)

    banner("STEP 3: NUMPY STATISTICS")
    numpy_stats.print_pollutant_stats(df)

    banner("STEP 4: VISUALISATION")
    visualizer.generate_all_plots(df)

    banner("STEP 5: KMEANS CLUSTERING (RISK ZONES)")
    cluster_scaled = StandardScaler().fit_transform(
        df[["pm25", "pm10", "no2", "aqi"]].values)
    best_k, _ = clustering.find_optimal_k(cluster_scaled, save=True)
    cluster_labels, kmeans_model = clustering.apply_kmeans(cluster_scaled, best_k)
    clustering.report_city_risk_zones(df, cluster_labels)
    clustering.visualize_clusters(cluster_scaled, cluster_labels,
                                  kmeans_model, df=df, save=True)

    banner("STEP 6: LEAKAGE AUDIT")
    # Why the first version's 99% was meaningless: the category is computed
    # from PM2.5, and PM2.5 was an input. See forecasting.py for details.
    audit = forecasting.leakage_audit(df)
    evaluator.save_leakage_audit(audit)

    banner("STEP 7: CLASSIFICATION - TOMORROW'S AQI CATEGORY")
    frame = forecasting.build_forecast_frame(df)
    cls = forecasting.evaluate_forecast_classifiers(frame)
    print(f"Chronological split: train < {cls['cutoff']:%Y-%m-%d} <= test")
    evaluator.save_forecast_scores(cls["scores"])
    for name in ["KNN (k=15)", "Decision Tree (depth 4)"]:
        evaluator.classification_report_full(cls["y_test"], cls["predictions"][name], name)
        evaluator.plot_confusion_matrix(cls["y_test"], cls["predictions"][name], name, save=True)

    banner("STEP 8: NEURAL NETWORK - TOMORROW'S PM2.5")
    Xr_tr, yr_tr, Xr_te, yr_te = forecasting.regression_split(frame)
    scaler = StandardScaler().fit(Xr_tr)          # fitted on training rows only
    nn_model = neural_network.build_model(Xr_tr.shape[1])
    history = neural_network.train_model(nn_model, scaler.transform(Xr_tr), yr_tr, epochs=60)
    mse, mae = neural_network.evaluate_nn(nn_model, scaler.transform(Xr_te), yr_te)
    neural_network.plot_loss_curve(history, save=True)
    persistence_mae = forecasting.persistence_pm25_mae(frame)
    evaluator.save_regression_results(mse, mae, persistence_mae)

    banner("STEP 9: FINAL SUMMARY")
    print(f"Records analysed       : {len(df)}")
    for score in cls["scores"]:
        print(f"{score.name:<32}: accuracy {score.accuracy:.3f} | "
              f"balanced {score.balanced_accuracy:.3f} | macro-F1 {score.macro_f1:.3f}")
    print(f"Next-day PM2.5 MAE     : NN {mae:.2f} vs persistence {persistence_mae:.2f} ug/m3")
    print("Plots saved to         : outputs/plots/")
    print("Results saved to       : outputs/results.txt")
    print("\nPipeline finished successfully! Run 'streamlit run app.py' "
          "for the dashboard.")


if __name__ == "__main__":
    main()
