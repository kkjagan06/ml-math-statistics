"""
Week 02 - Sheet 3 Hands-On Code Walkthrough Reproduction
Covers descriptive statistics, dot product, correlation, and basic gradient descent.
"""
import numpy as np

# Sample inputs from walkthrough
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y = np.array([2.0, 4.0, 5.0, 4.0, 5.0])

mean_x = np.mean(x)
median_x = np.median(x)
pop_var_x = np.var(x, ddof=0)
sample_var_x = np.var(x, ddof=1)
dot_xy = np.dot(x, y)
corr_xy = np.corrcoef(x, y)[0, 1]

print("=== Walkthrough Output ===")
print(f"x: {x.tolist()}")
print(f"y: {y.tolist()}")
print(f"Mean(x): {mean_x:.4f}, Median(x): {median_x:.4f}")
print(f"Population Variance (ddof=0): {pop_var_x:.4f}")
print(f"Sample Variance (ddof=1): {sample_var_x:.4f}")
print(f"Dot Product (x . y): {dot_xy:.4f}")
print(f"Pearson Correlation (r): {corr_xy:.4f}")

# Simple Gradient Descent on f(w) = (w - 3)^2
w = 0.0
lr = 0.1
for step in range(1, 11):
    grad = 2 * (w - 3.0)
    w = w - lr * grad
    loss = (w - 3.0) ** 2
print(f"Gradient Descent after 10 steps (lr=0.1): w={w:.4f}, loss={loss:.6f}")
