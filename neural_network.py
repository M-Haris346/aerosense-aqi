"""
neural_network.py
=================
Neural network that predicts the exact PM2.5 value (regression) from weather
and other pollutant readings.

Covers Lab 13 (Keras Sequential model).

PRIMARY path  : Keras/TensorFlow Sequential model (used when TensorFlow is
                installed, e.g. Python 3.10 - 3.12).
FALLBACK path : scikit-learn MLPRegressor (also an allowed library) used
                automatically when TensorFlow is unavailable, so the app and
                CLI always run.

Author: Team AeroSense (Haris 24F-AI-130, Sapna 24F-AI-150, Nimoon 24F-AI-145)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import theme

# Silence TensorFlow's C++ logging before importing it.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
try:
    # AEROSENSE_BACKEND=sklearn forces the scikit-learn path (used by CI and
    # the tests so results are reproducible without TensorFlow).
    if os.environ.get("AEROSENSE_BACKEND", "").lower() == "sklearn":
        raise ImportError("scikit-learn backend requested")
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
    print("[neural_network] TensorFlow detected -> using Keras Sequential model.")
except Exception:
    from sklearn.neural_network import MLPRegressor
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    TF_AVAILABLE = False
    print("[neural_network] TensorFlow not available -> using scikit-learn "
          "MLPRegressor fallback.")

PLOTS_DIR = os.path.join("outputs", "plots")
theme.apply_plot_theme()


class _SimpleHistory:
    """Minimal stand-in for Keras' History (fallback path).

    Attributes:
        history (dict): Holds the per-iteration 'loss' list.
    """

    def __init__(self, history_dict):
        self.history = history_dict


class _SklearnNetWrapper:
    """Wrap an MLPRegressor so it behaves like a Keras model.

    Provides a predict() that tolerates (and ignores) a 'verbose' keyword,
    matching how Keras models are called elsewhere.
    """

    def __init__(self, model):
        self._model = model

    def predict(self, X, **_ignored):
        """Return predictions as a NumPy array."""
        return np.asarray(self._model.predict(X))

    @property
    def sklearn_model(self):
        """Expose the underlying regressor for evaluation."""
        return self._model


def build_model(input_shape):
    """Build a 2-hidden-layer network for PM2.5 regression.

    Architecture: Input -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1).

    Args:
        input_shape (int): Number of input features.

    Returns:
        A compiled Keras model, or an MLPRegressor wrapper on the fallback.
    """
    if TF_AVAILABLE:
        model = keras.Sequential([
            keras.Input(shape=(input_shape,)),
            layers.Dense(64, activation="relu"),
            layers.Dense(32, activation="relu"),
            layers.Dense(1, activation="linear"),
        ])
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        print("[neural_network] Built Keras Sequential model.")
        return model

    regressor = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                             solver="adam", max_iter=800, early_stopping=True,
                             random_state=42)
    print("[neural_network] Built MLPRegressor (64 -> 32, ReLU).")
    return _SklearnNetWrapper(regressor)


def train_model(model, X_train, y_train, epochs=60, batch_size=32):
    """Train the network and return a history object.

    Args:
        model: Output of build_model().
        X_train (array-like): Scaled training features.
        y_train (array-like): True PM2.5 training values.
        epochs (int): Training epochs (Keras path).
        batch_size (int): Batch size (Keras path).

    Returns:
        A Keras History or a _SimpleHistory.
    """
    if TF_AVAILABLE:
        history = model.fit(X_train, y_train, epochs=epochs,
                            batch_size=batch_size, validation_split=0.15,
                            verbose=0)
        print(f"[neural_network] Final loss (MSE): "
              f"{history.history['loss'][-1]:.3f}")
        return history

    regressor = model.sklearn_model
    regressor.fit(X_train, y_train)
    loss_curve = list(getattr(regressor, "loss_curve_", []))
    print(f"[neural_network] Final loss (MSE): {loss_curve[-1]:.3f}")
    return _SimpleHistory({"loss": loss_curve})


def evaluate_nn(model, X_test, y_test):
    """Evaluate the network on the test set.

    Args:
        model: The trained model.
        X_test (array-like): Scaled test features.
        y_test (array-like): True PM2.5 test values.

    Returns:
        tuple: (mse, mae).
    """
    if TF_AVAILABLE:
        mse, mae = model.evaluate(X_test, y_test, verbose=0)
    else:
        predictions = model.predict(X_test)
        mse = mean_squared_error(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
    print(f"[neural_network] Test MSE: {mse:.3f} | Test MAE: {mae:.3f}")
    return mse, mae


def plot_loss_curve(history, save=False):
    """Plot the training (and validation, if present) loss curve.

    Args:
        history: Output of train_model().
        save (bool): Whether to save the PNG.

    Returns:
        matplotlib.figure.Figure: The loss-curve figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.history["loss"], label="Training loss",
            color=theme.DEEP_NAVY)
    if "val_loss" in history.history:
        ax.plot(history.history["val_loss"], label="Validation loss",
                color=theme.SKY_CYAN)
    ax.set_title("Neural Network Training Loss")
    ax.set_xlabel("Epoch / iteration")
    ax.set_ylabel("Loss (MSE)")
    ax.legend()
    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        fig.savefig(os.path.join(PLOTS_DIR, "nn_loss_curve.png"),
                    dpi=110, bbox_inches="tight")
        print(f"[neural_network] Saved {os.path.join(PLOTS_DIR, 'nn_loss_curve.png')}")
    return fig


# Quick self-test.
if __name__ == "__main__":
    from data_loader import load_data
    from preprocessor import clean_data, feature_target_split
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    data = clean_data(load_data())
    X, y = feature_target_split(
        data, "pm25",
        feature_cols=["temperature", "humidity", "wind_speed", "pm10", "no2"])
    X = StandardScaler().fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                              random_state=42)
    net = build_model(X_tr.shape[1])
    hist = train_model(net, X_tr, y_tr, epochs=40)
    evaluate_nn(net, X_te, y_te)
    plot_loss_curve(hist, save=True)
