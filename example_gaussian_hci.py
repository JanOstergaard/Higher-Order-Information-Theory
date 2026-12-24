"""Compare original and ISIT 2027 Gaussian HCI across correlations and source counts.

Run: python example_gaussian_hci.py
Requires NumPy and Matplotlib. All information values are in bits.
"""

import csv
from itertools import combinations
from math import comb

import matplotlib.pyplot as plt
import numpy as np

from gaussian_vector_hci import gaussian_vector_hci

N = 3000  # samples per setting
RHO_VALUES = [-0.45, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9]
SEED = 42


def gaussian_sources(samples, rho, rng, n=3):
    """Draw samples from an equicorrelated n-dimensional Gaussian."""
    if not -1 / (n - 1) < rho < 1:
        raise ValueError("Equicorrelation requires -1/(n-1) < rho < 1.")
    covariance = np.full((n, n), rho, dtype=float)
    np.fill_diagonal(covariance, 1.0)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    transform = eigenvectors @ np.diag(np.sqrt(eigenvalues))
    return rng.standard_normal((samples, n)) @ transform.T


def gaussian_theory(rho, n):
    """Return original HCI, ISIT 2027 HCI and signed CI for scalar or array rho."""
    # The original bottleneck doubles the exponent at each additional source.
    # The ISIT path has n-1 transitions, each contributing one factor of rho.
    original = -0.5 * np.log1p(-rho**(2**(n-1))) / np.log(2)
    revised = -0.5 * np.log1p(-rho**(2*(n-1))) / np.log(2)
    # Every k-source principal submatrix has the same two eigenvalues.
    ci = 0.0
    for k in range(2, n+1):
        log_det = (k-1)*np.log1p(-rho) + np.log1p((k-1)*rho)
        ci += (-1)**(k+1) * comb(n, k) * log_det / (2*np.log(2))
    return original, revised, ci


def estimate_ci_bits(corr):
    """Signed co-information from the alternating sum of Gaussian entropies."""
    # Constants cancel, and singletons have unit variance.
    n = len(corr)
    ci = 0.0
    for k in range(2, n+1):
        for subset in combinations(range(n), k):
            lower = np.linalg.cholesky(corr[np.ix_(subset, subset)])
            ci += (-1)**(k+1) * np.log2(np.diag(lower)).sum()
    return float(ci)


def plot_hci_vs_n():
    """Plot the two population formulas at fixed rho, in bits on a log scale."""
    rho = 0.5
    counts = range(2, 9)
    original, revised, _ = zip(*(gaussian_theory(rho, n) for n in counts))
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.semilogy(counts, original, "o-", color="#b64c18", label="Original HCI",
                lw=2, ms=8, markerfacecolor="white", markeredgewidth=1.6)
    ax.semilogy(counts, revised, "x--", color="#15599b", label="ISIT 2027 HCI",
                lw=2, ms=6, markeredgewidth=1.8)
    ax.set(title=f"Equicorrelated Gaussian sources (ρ = {rho})",
           xlabel="Number of sources n", ylabel="HCI (bits, log scale)",
           xticks=list(counts), ylim=(1e-40, 1))
    ax.set_yticks([10.0**k for k in range(-40, 1, 5)])
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", frameon=False)
    fig.savefig("gaussian_hci_vs_n.png", dpi=180)


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex="col",
                             constrained_layout=True)
    fig.suptitle("Gaussian sources  •  Theory (lines) and sample estimates (markers)")
    print("All values in bits. Each pair of estimates uses the same samples.")
    print(" n    rho    Original    ISIT 2027    Difference       CI")
    for col, n in enumerate((3, 4)):
        # In particular, rho=-0.45 is valid for three sources only.
        rhos = [r for r in RHO_VALUES if -1/(n-1) < r < 1]
        estimates = []
        for rho in rhos:
            x = gaussian_sources(N, rho, rng, n)
            x = (x - x.mean(axis=0)) / x.std(axis=0)
            _, original = gaussian_vector_hci(x.T, method="original", ridge=0.0)
            _, revised = gaussian_vector_hci(x.T, method="isit2027", ridge=0.0)
            ci = estimate_ci_bits(np.corrcoef(x, rowvar=False))
            estimates.append((original, revised, ci))
            old_th, new_th, ci_th = gaussian_theory(rho, n)
            rows.append((n, rho, original, revised, revised-original, ci,
                         old_th, new_th, new_th-old_th, ci_th))
            print(f"{n:2d}  {rho:+.2f}  {original:10.6f}  {revised:11.6f}"
                  f"  {revised-original:+12.6f}  {ci:9.6f}")

        grid = np.linspace(min(rhos), max(rhos), 401)
        theory = gaussian_theory(grid, n)
        hci_ax, ci_ax = axes[:, col]
        hci_ax.set_title(f"{n} sources")
        hci_ax.set_ylabel("HCI (bits)")
        ci_ax.set_ylabel("Signed CI (bits)")
        ci_ax.set_xlabel("Pairwise correlation ρ")
        for ax in (hci_ax, ci_ax):
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        for j, (ax, label, color, line, marker) in enumerate([
            (hci_ax, "Original", "#b64c18", "-", "o"),
            (hci_ax, "ISIT 2027", "#15599b", "--", "x"),
            (ci_ax, "Co-information", "#087865", "-", "o"),
        ]):
            ax.plot(grid, theory[j], line, color=color, label=label, lw=2)
            ax.plot(rhos, np.asarray(estimates)[:, j], marker, color=color,
                    markerfacecolor="none", markersize=7, markeredgewidth=1.5)
        hci_ax.legend(loc="upper left", frameon=False)

    fig.savefig("gaussian_hci_example.png", dpi=180)
    columns = ["n", "rho", "original_est", "isit2027_est", "difference_est",
               "ci_est", "original_theory", "isit2027_theory", "difference_theory",
               "ci_theory"]
    with open("gaussian_hci_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
    print("Saved gaussian_hci_results.csv and gaussian_hci_example.png")
    plot_hci_vs_n()
    print("Saved gaussian_hci_vs_n.png")
    plt.show()


if __name__ == "__main__":
    main()
