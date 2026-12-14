# Week 02 – Practical Assignment: Study-time Statistics

## Overview
This repository folder (`week-02/`) contains the complete implementation for **Week 02 – Mathematics & Statistics for Machine Learning: Study-time Statistics**, covering both the Sheet 3 walkthrough reproduction and the Sheet 5 independent mini-lab deliverable.

## Folder Structure
```text
week-02/
├── README.md
├── walkthrough/
│   └── walkthrough.py
├── independent_task/
│   └── study_time_stats.py
└── outputs/
    ├── actual_execution_output.txt
    └── gradient_descent_loss_comparison.png
```

## Data Provenance & Statistical Conventions
- **Data Provenance:** Self-created synthetic paired dataset of $n = 8$ daily study-hour observations (`study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`) and corresponding quiz scores (`quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`), plus a 3-element vector pair for standalone dot-product verification and synthetic stress-test vectors for outlier and constant-value edge cases.
- **Variance & Covariance Conventions:** Both population (`ddof=0`, dividing by $N$) and sample (`ddof=1`, Bessel's correction, dividing by $N-1$) conventions are explicitly computed and labeled.
- **Correlation vs. Causation:** Although `study_hours` and `quiz_marks` exhibit a strong positive Pearson correlation ($r = 0.9950$), correlation measures linear association only and does **not** establish that extra study hours alone caused higher marks (unobserved confounders such as prior subject familiarity or test-taking fatigue may contribute).

## Dependencies & Execution Instructions
- **Requirements:** Python 3.9+, `numpy`, `matplotlib`
- **Install dependencies:**
  ```bash
  pip install numpy matplotlib
  ```
- **Run the Walkthrough Reproduction:**
  ```bash
  python3 week-02/walkthrough/walkthrough.py
  ```
- **Run the Independent Study-time Statistics Script:**
  ```bash
  python3 week-02/independent_task/study_time_stats.py
  ```

## Key Observations & Edge-Case Analysis
1. **Learning Rate Sensitivity in Gradient Descent (`lr = 0.01` vs. `lr = 0.1`):**
   - At `lr = 0.01`, MSE loss decreases smoothly from `4417.7500` to `59.7711` over 100 epochs (`w = 17.5818, b = 12.4877`).
   - At `lr = 0.10`, the step size exceeds the stability threshold determined by the largest eigenvalue of the feature Hessian ($\frac{2}{n}\sum x_i^2 = 18.875$), causing gradient updates to overshoot and diverge exponentially (`loss = 8.54 × 10^8` by epoch 100).
2. **Outlier Sensitivity (`5.0` $\rightarrow$ `25.0` study hours):**
   - Replacing the maximum value `5.0` with `25.0` increases the sample mean by **88.9%** (`2.8125` $\rightarrow$ `5.3125`) and inflates sample variance more than **36-fold** (`1.7812` $\rightarrow$ `64.2812`) due to squared deviations from the mean.
   - Meanwhile, the median remains completely unchanged at `2.7500` because order statistics depend only on the middle two ranked observations (`2.5` and `3.0`).
3. **Constant Vector Edge Case (`[5.0, 5.0, ..., 5.0]`):**
   - A constant vector has zero spread ($\sigma = 0$), which would cause a `ZeroDivisionError` in the Pearson correlation denominator $\sigma_x \sigma_y$. The implementation explicitly checks for $\sigma_x = 0$ or $\sigma_y = 0$ and returns `None` cleanly.
