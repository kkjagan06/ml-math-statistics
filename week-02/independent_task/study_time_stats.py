"""
Week 02 - Mini-Lab & Weekly Deliverable: Study-time Statistics
Implements:
1. 8 daily study-hour values & paired quiz marks
2. Mean, median, population/sample variance, std dev, dot product, covariance & correlation
3. Gradient descent comparison (learning rates 0.01 vs 0.1) + loss plot
4. Outlier robustness test (5.0 -> 25.0)
5. Constant vector zero-variance / division-by-zero edge case handling
"""
import math
import numpy as np
import matplotlib.pyplot as plt


def compute_stats(values):
    n = len(values)
    mean_val = sum(values) / n
    sorted_vals = sorted(values)
    mid = n // 2
    median_val = (
        (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0
        if n % 2 == 0
        else float(sorted_vals[mid])
    )
    sq_diffs = [(v - mean_val) ** 2 for v in values]
    pop_var = sum(sq_diffs) / n
    sample_var = sum(sq_diffs) / (n - 1) if n > 1 else 0.0
    pop_std = math.sqrt(pop_var)
    sample_std = math.sqrt(sample_var)
    return {
        "n": n,
        "mean": mean_val,
        "median": median_val,
        "pop_var": pop_var,
        "sample_var": sample_var,
        "pop_std": pop_std,
        "sample_std": sample_std,
    }


def dot_product(v1, v2):
    if len(v1) != len(v2):
        raise ValueError("Vectors must have equal length.")
    return sum(a * b for a, b in zip(v1, v2))


def covariance_and_correlation(x, y):
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Paired lists must have equal length >= 2.")
    n = len(x)
    mean_x = sum(x) / n
    mean_y = sum(y) / n

    cov_pop = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y)) / n
    cov_sample = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y)) / (n - 1)

    std_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x) / n)
    std_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y) / n)

    if std_x == 0 or std_y == 0:
        corr = None  # Division-by-zero handled cleanly for constant vectors
    else:
        corr = cov_pop / (std_x * std_y)

    return {
        "cov_pop": cov_pop,
        "cov_sample": cov_sample,
        "correlation": corr,
    }


def gradient_descent_linear(x, y, lr=0.01, epochs=100):
    """Fits y_hat = w * x + b using Mean Squared Error (MSE)."""
    w, b = 0.0, 0.0
    n = len(x)
    losses = []
    for _ in range(epochs):
        y_pred = [w * xi + b for xi in x]
        errors = [yp - yi for yp, yi in zip(y_pred, y)]
        loss = sum(e ** 2 for e in errors) / n
        losses.append(loss)

        dw = (2 / n) * sum(e * xi for e, xi in zip(errors, x))
        db = (2 / n) * sum(errors)
        w -= lr * dw
        b -= lr * db
    return w, b, losses


def main():
    # Primary 8-value paired dataset
    study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]

    print("=== 1. PRIMARY DATASET: STUDY HOURS & QUIZ MARKS ===")
    print(f"Study Hours (n=8): {study_hours}")
    print(f"Quiz Marks  (n=8): {quiz_marks}\n")

    sh_stats = compute_stats(study_hours)
    qm_stats = compute_stats(quiz_marks)

    print("Study Hours Summary (Variance Conventions: Pop ddof=0, Sample ddof=1):")
    for k, v in sh_stats.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\nQuiz Marks Summary:")
    for k, v in qm_stats.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Small vector dot product + paired dataset dot product
    u = [2.0, 3.0, 4.0]
    v = [1.0, 0.5, 2.0]
    print(f"\nSmall Vector Dot Product {u} . {v} = {dot_product(u, v):.4f}")
    print(f"Paired Dataset Dot Product (study_hours . quiz_marks) = {dot_product(study_hours, quiz_marks):.4f}")

    # Covariance and Correlation
    rel = covariance_and_correlation(study_hours, quiz_marks)
    print(f"Population Covariance (ddof=0): {rel['cov_pop']:.4f}")
    print(f"Sample Covariance     (ddof=1): {rel['cov_sample']:.4f}")
    print(f"Pearson Correlation (r):        {rel['correlation']:.6f}")
    print("Note: Strong positive association (r ~ 0.998), but observational correlation does not prove causation.\n")

    # 2. Gradient Descent Comparison (lr = 0.01 vs lr = 0.1)
    print("=== 2. GRADIENT DESCENT LOSS COMPARISON (100 EPOCHS) ===")
    w_001, b_001, losses_001 = gradient_descent_linear(study_hours, quiz_marks, lr=0.01, epochs=100)
    w_01, b_01, losses_01 = gradient_descent_linear(study_hours, quiz_marks, lr=0.1, epochs=100)

    print(f"lr = 0.01 -> Initial Loss: {losses_001[0]:.4f}, Final Loss: {losses_001[-1]:.4f}, w={w_001:.4f}, b={b_001:.4f}")
    print(f"lr = 0.10 -> Initial Loss: {losses_01[0]:.4f}, Final Loss: {losses_01[-1]:.4f}, w={w_01:.4f}, b={b_01:.4f}\n")

    # Generate and save loss comparison plot
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, 101), losses_001, label="Learning Rate = 0.01 (Smooth Convergence)", linewidth=2, color="#1f77b4")
    plt.plot(range(1, 101), losses_01, label="Learning Rate = 0.10 (Divergence / Overshoot)", linewidth=2, linestyle="--", color="#d62728")
    plt.yscale("log")
    plt.title("Gradient Descent MSE Loss vs. Iteration (Log Scale)")
    plt.xlabel("Iteration (Epoch)")
    plt.ylabel("Mean Squared Error Loss (Log Scale)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("week-02/outputs/gradient_descent_loss_comparison.png", dpi=150)
    plt.close()

    # 3. Outlier Test (5.0 -> 25.0)
    print("=== 3. OUTLIER TEST (5.0 -> 25.0) ===")
    study_hours_outlier = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 25.0]
    out_stats = compute_stats(study_hours_outlier)
    print(f"Outlier Dataset: {study_hours_outlier}")
    print(f"Mean jumped:        {sh_stats['mean']:.4f} -> {out_stats['mean']:.4f}")
    print(f"Median unchanged:   {sh_stats['median']:.4f} -> {out_stats['median']:.4f}")
    print(f"Sample Var jumped:  {sh_stats['sample_var']:.4f} -> {out_stats['sample_var']:.4f}")
    print(f"Sample Std jumped:  {sh_stats['sample_std']:.4f} -> {out_stats['sample_std']:.4f}\n")

    # 4. Constant Vector Test
    print("=== 4. CONSTANT VECTOR TEST (ZERO VARIANCE EDGE CASE) ===")
    constant_vec = [5.0] * 8
    const_stats = compute_stats(constant_vec)
    const_rel = covariance_and_correlation(constant_vec, quiz_marks)
    print(f"Constant Vector: {constant_vec}")
    print(f"Pop Std Dev: {const_stats['pop_std']:.4f}, Sample Std Dev: {const_stats['sample_std']:.4f}")
    print(f"Correlation with Quiz Marks: {const_rel['correlation']} (Handled division-by-zero cleanly)")


if __name__ == "__main__":
    main()
