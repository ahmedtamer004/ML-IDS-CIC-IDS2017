import numpy as np


def calculate_mean(values):
    """Compute sample mean."""
    arr = np.asarray(values, dtype=float)
    return float(np.nanmean(arr))


def calculate_deviations(values):
    """Compute centered values (x - mean)."""
    arr = np.asarray(values, dtype=float)
    mean_val = calculate_mean(arr)
    return arr - mean_val, mean_val


def fit_linear_trend(x, y):
    """Fit slope (m) and intercept (b) using ordinary least squares."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    valid = ~np.isnan(x_arr) & ~np.isnan(y_arr)
    x_arr, y_arr = x_arr[valid], y_arr[valid]
    assert len(x_arr) >= 2, "At least two valid samples are required."

    x_dev, x_mean = calculate_deviations(x_arr)
    y_dev, y_mean = calculate_deviations(y_arr)

    denom = float(np.sum(x_dev ** 2))
    slope = 0.0 if denom == 0 else float(np.sum(x_dev * y_dev) / denom)
    intercept = float(y_mean - slope * x_mean)
    return slope, intercept, x_mean, y_mean


def predict_linear(x, slope, intercept):
    """Predict values using y_hat = slope * x + intercept."""
    x_arr = np.asarray(x, dtype=float)
    return slope * x_arr + intercept


def evaluate_residuals(y_true, y_pred):
    """Compute residuals and error metrics (MAE, MSE, R2)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    residuals = y_t - y_p

    mae = float(np.mean(np.abs(residuals)))
    mse = float(np.mean(residuals ** 2))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = 0.0 if ss_tot == 0 else float(1.0 - (ss_res / ss_tot))

    return {"residuals": residuals, "mae": mae, "mse": mse, "r2": r2}