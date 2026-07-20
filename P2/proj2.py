import time
import base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_dataset(path="dataset.csv"):
    df = pd.read_csv(path)
    feature_columns = [col for col in df.columns if col != "b"]
    A = df[feature_columns].to_numpy(dtype=np.float64)
    b = df["b"].to_numpy(dtype=np.float64)
    return A, b


def add_bias(A):
    bias = np.ones((A.shape[0], 1))
    return np.hstack([bias, A])


def standardize_features(A):
    mean = A.mean(axis=0)
    std = A.std(axis=0)
    A_scaled = (A - mean) / std
    return add_bias(A_scaled)


def solve_least_squares(A, b):
    start = time.perf_counter()
    AtA = A.T @ A
    Atb = A.T @ b
    x = np.linalg.solve(AtA, Atb)
    elapsed = time.perf_counter() - start
    return x, elapsed


def solve_regression(A, b, max_iterations=200000, tolerance=1e-12):
    start = time.perf_counter()
    AtA = A.T @ A
    Atb = A.T @ b
    learning_rate = 1.0 / np.linalg.eigvalsh(AtA)[-1]
    x = np.zeros(A.shape[1])
    for _ in range(max_iterations):
        gradient = AtA @ x - Atb
        x_new = x - learning_rate * gradient
        if np.linalg.norm(x_new - x) < tolerance:
            x = x_new
            break
        x = x_new
    elapsed = time.perf_counter() - start
    return x, elapsed


def compute_metrics(A, b, x):
    prediction = A @ x
    residual = b - prediction
    residual_norm = np.linalg.norm(residual)
    mse = np.mean(residual ** 2)
    return prediction, residual_norm, mse


def run_scenario(A, b):
    x_least_squares, time_least_squares = solve_least_squares(A, b)
    x_regression, time_regression = solve_regression(A, b)

    pred_least_squares, residual_least_squares, mse_least_squares = compute_metrics(A, b, x_least_squares)
    pred_regression, residual_regression, mse_regression = compute_metrics(A, b, x_regression)

    return {
        "x_least_squares": x_least_squares,
        "x_regression": x_regression,
        "time_least_squares": time_least_squares,
        "time_regression": time_regression,
        "pred_least_squares": pred_least_squares,
        "pred_regression": pred_regression,
        "residual_least_squares": residual_least_squares,
        "residual_regression": residual_regression,
        "mse_least_squares": mse_least_squares,
        "mse_regression": mse_regression,
    }


def plot_scenario(ax_scatter, ax_time, b, result, title):
    ax_scatter.scatter(b, result["pred_least_squares"], alpha=0.6, label="Least Squares")
    ax_scatter.scatter(b, result["pred_regression"], alpha=0.6, label="Regression")
    ax_scatter.plot([b.min(), b.max()], [b.min(), b.max()], "k--", linewidth=1)
    ax_scatter.set_xlabel("Actual b")
    ax_scatter.set_ylabel("Predicted b")
    ax_scatter.set_title(f"{title} - Predicted vs Actual")
    ax_scatter.legend()

    methods = ["Least Squares", "Regression"]
    times = [result["time_least_squares"], result["time_regression"]]
    ax_time.bar(methods, times, color=["#4C72B0", "#DD8452"])
    ax_time.set_ylabel("Execution Time (seconds)")
    ax_time.set_title(f"{title} - Execution Time")


def plot_results(b, result_unscaled, result_scaled, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    plot_scenario(axes[0, 0], axes[0, 1], b, result_unscaled, "Without Standardization")
    plot_scenario(axes[1, 0], axes[1, 1], b, result_scaled, "With Standardization")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def build_coefficient_table(result):
    x_least_squares = result["x_least_squares"]
    x_regression = result["x_regression"]

    rows = ""
    for i in range(len(x_least_squares)):
        diff = abs(x_least_squares[i] - x_regression[i])
        rows += (
            f"<tr><td>{i}</td><td>{x_least_squares[i]:.6f}</td>"
            f"<td>{x_regression[i]:.6f}</td><td>{diff:.2e}</td></tr>\n"
        )

    return f"""<table>
<tr><th>Index</th><th>Least Squares</th><th>Regression</th><th>Difference</th></tr>
{rows}
</table>"""


def build_metrics_table(result):
    return f"""<table>
<tr><th>Metric</th><th>Least Squares</th><th>Regression</th></tr>
<tr><td>Residual Norm</td><td>{result['residual_least_squares']:.6f}</td><td>{result['residual_regression']:.6f}</td></tr>
<tr><td>Mean Squared Error</td><td>{result['mse_least_squares']:.6f}</td><td>{result['mse_regression']:.6f}</td></tr>
<tr><td>Execution Time (s)</td><td>{result['time_least_squares']:.8f}</td><td>{result['time_regression']:.8f}</td></tr>
</table>"""


def build_html_report(result_unscaled, result_scaled, image_path, output_path):
    with open(image_path, "rb") as f:
        encoded_image = base64.b64encode(f.read()).decode("utf-8")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Least Squares vs Regression Comparison</title>
<style>
body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 40px; color: #1a1a1a; background: #fafafa; }}
h1 {{ font-size: 26px; border-bottom: 2px solid #4C72B0; padding-bottom: 10px; }}
h2 {{ font-size: 20px; margin-top: 32px; color: #333; }}
table {{ border-collapse: collapse; width: 100%; margin: 16px 0; background: #fff; }}
th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: center; font-size: 14px; }}
th {{ background: #4C72B0; color: #fff; }}
tr:nth-child(even) {{ background: #f4f6fa; }}
img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 6px; margin-top: 16px; }}
</style>
</head>
<body>
<h1>Least Squares vs Regression Comparison for Ax = b</h1>

<h2>Without Standardization</h2>
{build_coefficient_table(result_unscaled)}
{build_metrics_table(result_unscaled)}

<h2>With Standardization</h2>
{build_coefficient_table(result_scaled)}
{build_metrics_table(result_scaled)}

<h2>Result Visualization</h2>
<img src="data:image/png;base64,{encoded_image}" alt="Comparison Plot">

</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    A_raw, b = load_dataset("dataset.csv")
    A_unscaled = add_bias(A_raw)
    A_scaled = standardize_features(A_raw)

    result_unscaled = run_scenario(A_unscaled, b)
    result_scaled = run_scenario(A_scaled, b)

    plot_results(b, result_unscaled, result_scaled, "../comparison_plot.png")
    build_html_report(result_unscaled, result_scaled, "../comparison_plot.png", "report.html")


if __name__ == "__main__":
    main()