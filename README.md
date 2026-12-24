# Higher-Order-Information-Theory

**Version:** 1.0.1

Python implementations of Higher Order Common Information and Co-information.

This Python version is an AI conversion (ChatGPT-6) of the original Matlab implementation made by Jan Østergaard. 

Run `python example_gaussian_hci.py` with NumPy and Matplotlib to compare
original and ISIT 2027 Gaussian HCI on the same samples for three and four
sources. The lower panels show signed Gaussian co-information.

![Original and ISIT 2027 Gaussian HCI and signed CI](gaussian_hci_example.png)

For three equicorrelated sources both theoretical curves coincide. Sample
estimates can differ because empirical correlations are unequal. For four
sources at rho = 0.5 the original and revised values are 0.002823 and
0.011360 bits, respectively. The example skips rho = -0.45 for four
sources because positive definiteness requires rho > -1/3.

The script writes `gaussian_hci_example.png` and `gaussian_hci_results.csv`.
The CSV includes the source count, separate estimates and theoretical
values for each method, and their differences (ISIT 2027 minus original).

The example also saves `gaussian_hci_vs_n.png`. At fixed ρ = 0.5, the two
population formulas agree for n = 2 and 3. From n = 4 onward, the
original HCI decays doubly exponentially while ISIT 2027 HCI decays
exponentially. The vertical axis is logarithmic.

![Gaussian HCI for two through eight sources at fixed correlation](gaussian_hci_vs_n.png)

Only the separate kNN estimator in `hci_v3.py` requires
[IDTxl](https://pwollstadt.github.io/IDTxl/html/index.html) and Java.

## Per-signal time delays

`compute_R2_R3`, `R3_approx_mi_fast`, and `R4_approx_mi_fast` accept
`delays=None` (default) or one integer sample delay per input column.
Existing calls keep their zero-lag behavior.

```python
import numpy as np
from hci_v3 import compute_R2_R3

# All signals must have the same sampling rate and original time origin.
X = np.column_stack([audio, eeg_left, eeg_right])
r2, r3 = compute_R2_R3(
    X, target_idx=0, x1_idx=1, x2_idx=2,
    delays=[14, 0, 0],  # audio[t] paired with both EEG signals at t+14
    knn=6, repeats=10, aggregation="median",
)
```

The convention is `aligned[t, c] = X[t - delays[c], c]`: positive delays
delay a signal; negative delays advance it. Thus `[14, 0, 0]` and
`[0, -14, -14]` are equivalent. At 64 Hz, 14 samples correspond to
218.75 ms. To pair EEG with earlier audio, delay the audio or advance the EEG.
For independently chosen EEG latencies, use e.g. `[0, -10, -14]`.
Convert milliseconds to samples explicitly, for example
`lag_samples = int(round(lag_ms * sfreq / 1000))`.

All columns are trimmed to one common overlap before any MI estimates or
auxiliaries are computed. No samples wrap around and no zeros are inserted.
The retained sample count is `N - (max(delays) - min(delays))`; unused columns
also participate in this trimming. Delays are indexed by the original columns,
not by the order of the `i, j, k, l` arguments. Delays leaving no overlap raise
`ValueError`; very short overlaps remain subject to the estimator's sample
requirements. Apply this separately within each trial to avoid crossing trial
boundaries. Different delays can give different sample counts in a lag sweep.

For consistent alignment of externally computed CI, use
`aligned = align_signals(X, delays)` and pass `aligned` to all measures with
their delay options omitted. Do not apply the same delays twice.

The estimator still computes MI between aligned observations. This option
changes their relative time alignment; it does not add temporal embeddings or
compute transfer entropy. Auxiliaries inherit the aligned source's time
reference, so their MI matching constraint is evaluated without another delay.

Run the alignment and integration tests with:
`python -m unittest discover -s tests -v`.
The integration tests use a deterministic Gaussian MI stand-in to check the
alignment plumbing without requiring IDTxl or a JVM.

If you use the toolbox in your research then please cite the following document: 

J. Ostergaard, "Higher-order Common Information". Available at https://arxiv.org/abs/2406.02001.

@misc{ostergaard2026higherordercommoninformation,
      title={Higher-order Common Information}, 
      author="Jan {\O}stergaard",
      year={2026},
      eprint={2406.02001},
      archivePrefix={arXiv},
      primaryClass={cs.IT},
      url={https://arxiv.org/abs/2406.02001}, 
}

## HCI Estimation Parameters

The following parameters control the numerical estimation of Higher-Order Common Information (HCI):

```python
repeats = 10
aggregation = "median"
max_itr = 10
threshold = 0.1
```

### 1. `repeats = 10`

For each ordering of the sources, the algorithm constructs 10 independent realizations of the auxiliary variable:

```text
T = X_i + s * Z
```

where:

- `X_i` is the reference source.
- `Z` is standard Gaussian noise.
- `s` is the noise amplitude, determined numerically by the algorithm.

Each realization produces an estimate of the mutual information `I(T; X_k)`.

Increasing `repeats` provides more realizations over which to aggregate, but also increases computation time.

**Recommended value:** Between 10 and 20 for typical applications.

### 2. `aggregation = "median"`

This parameter specifies how the estimates obtained from the repeated realizations are combined.

The implementation supports three alternatives:

- `"mean"`: Average of all estimates.
- `"median"`: Median of all estimates, providing greater robustness to outliers.
- `"max"`: Maximum estimated value.

**Recommended value:** `"median"` for robust estimation.

### 3. `max_itr = 10`

This parameter controls the maximum number of iterations in the bisection search used to determine the Gaussian noise amplitude `s`.

The algorithm seeks an auxiliary variable:

```text
T = X_i + s * Z
```

that approximately satisfies the mutual information constraint:

```text
I(T; X_i) = I(X_i; X_j)
```

The search starts with the interval:

```text
s in [1e-8, 10]
```

The noise amplitude `s` is iteratively adjusted to match the two mutual information quantities.

With `max_itr = 10`, at most 10 bisection iterations are performed per realization.

Increasing `max_itr` allows more accurate matching of the mutual information constraint, at the cost of additional computation.

### 4. `threshold = 0.1`

This parameter specifies the relative tolerance for matching the mutual information constraint.

The bisection search stops when:

```text
abs(I(T; X_i) - I(X_i; X_j))
-------------------------------- < threshold
          abs(I(X_i; X_j))
```

Thus, `threshold = 0.1` permits a relative mismatch of 10%.

**Example:**

Suppose the mutual information between two sources is:

```text
I(X_i; X_j) = 0.2 bits
```

With `threshold = 0.1`, the algorithm stops when:

```text
abs(I(T; X_i) - 0.2) < 0.02 bits
```

Equivalently, the estimated mutual information must satisfy:

```text
0.18 < I(T; X_i) < 0.22 bits
```

The search also stops when `max_itr` is reached, even if the specified tolerance has not been satisfied.

**Recommended value:** `0.1` for initial experiments. Smaller values, such as `0.01`, can be used when more accurate matching is required, preferably together with a larger `max_itr`.

### Suggested Settings

| Parameter | Fast testing | More accurate estimation |
|---|---|---|
| `repeats` | 10 | 20–40 |
| `aggregation` | `"median"` | `"median"` |
| `max_itr` | 10 | 25 |
| `threshold` | 0.1 | 0.01 |

Increasing the number of repetitions or iterations does not necessarily guarantee more accurate HCI estimates. The results also depend on the accuracy of the underlying mutual information estimator and the available sample size.


## Covariance-based Gaussian vector HCI

The function returns `(R2, Rn)` in bits. R2 is the minimum pairwise
Gaussian mutual information. **The scalar default changed from PA to
ISIT 2027.** For reproducibility, select the method explicitly.

| Method | Scalar sources | Vector or mixed sources |
| --- | --- | --- |
| `auto` (default) | ISIT 2027 | PA (previous default) |
| `isit2027` | Revised HCI Rs, Theorem 2 | Raises ValueError |
| `path` | Same as ISIT 2027 | Gaussian R_path, an upper bound on Rs |
| `pa` | Previous partially anchored estimator | Previous partially anchored estimator |
| `original` | Original sequential bottleneck | Original sequential bottleneck |

The choice is made **after** embedding. A single column per source
(including `embedding_dim=1`) is scalar. For larger embeddings, request
`method="path"` explicitly to compute vector path information. Keep
`gaussian_vector_hci.py`, `_gaussian_path.py` and `_gaussian_pa.py` together.
Only NumPy is required. The kNN estimator in `hci_v3.py` is unchanged.

### Successive stochastic reconstruction paths (ISIT 2027)

For each reference and ordering, consider every nonempty subsequence of
the remaining sources in that order. For scalar sources, multiply absolute
successive correlations along the path from the reference. Minimize this
product over paths, maximize over orderings, then minimize over references
to obtain `rho_star`. Theorem 2 gives
`Rs = R_delta = R_path = -0.5*log2(1-rho_star**2)`.
For equicorrelation rho, `rho_star = abs(rho)**(n-1)`.

```python
import numpy as np
from gaussian_vector_hci import gaussian_vector_hci

# Centered data with exactly the correlation matrix of Model 1, n=4.
L = np.linalg.cholesky((np.eye(4) + 1) / 2)
sources = np.vstack([L.T, -L.T]).T
for method in ("isit2027", "pa", "original"):
    r2, rn = gaussian_vector_hci(sources, method=method, ridge=0)
    print(method, round(r2, 6), round(rn, 6))
# isit2027 0.207519 0.01136
# pa       0.207519 0.178974
# original 0.207519 0.002823
```

For vectors, multiply whitened cross-covariance matrices along each
path and compute MI from the singular values of the product. Different
paths can preserve different directions, so the scalar equality with Rs
does not generally follow. The search prunes orderings using upper bounds.
Worst-case time grows factorially with source count, and vector paths
also enumerate subsequences. Use small source groups.

Sources may have unequal dimensions but must share sample rows. The
default relative diagonal ridge is `1e-9`. PA and path methods collapse
identical sample matrices before regularization. All-identical nonconstant
Gaussian observations give infinite self-information. Near copies remain
distinct. Path methods require positive variances and invertible individual
source covariance blocks. PA requires a positive definite joint covariance
of the distinct sources. For non-Gaussian inputs the result is a covariance
surrogate. Report method, ridge, embedding and normalization with results.

### What the PA estimator computes

For each reference, the preferred target is called A and its match B.
The posterior observation V is a fresh draw of the **original reference**
given B. The code integrates over this draw analytically. Each transition
from T to S requires `I(S; A,V) <= I(T; A)`. An optimal Gaussian witness
from the reference's sufficient subspace for A places simultaneous upper
bounds on the information S retains about A, B and their joint observation.
The same terminal channel must be attainable for every introduction order.
We maximize over preferences and minimize over references.

- **Two sources** return their Gaussian MI twice.
- **Scalar sources** use the Gaussian chain formula. Preferring the stronger
  absolute correlation optimizes each orientation. A subset recursion checks
  the worst introduction order. For n equicorrelated sources with positive
  correlation rho, `w2 = (1-rho**4)/(1+rho**2-2*rho**3)` and
  `Rn = -0.5*log2(1-rho**2*w2**(n-2))`. At rho=0.8 this gives 0.685548
  bits for three sources and 0.639485 for four. A scalar Gaussian Markov
  chain gives the endpoint MI.
- **Three sources with vector inputs** use a numerical matrix optimization
  for both target orientations of every reference. A RuntimeWarning reports
  failure to reach the witness tolerance. Check convergence before using
  the result.
- **Four or more distinct sources including vectors** use a restricted
  Gaussian approximation. In each trial, all channels after the initial
  reference have a common matrix shape G scaled by a nonincreasing factor.
  We try the identity and each normalized witness matrix, enforce all three
  profile bounds, and maximize over preference rankings. This can miss
  better channels with changing eigendirections. Full vector optimality,
  general near-copy continuity and monotonicity of this numerical search
  are unproved. Prefer small source counts. The inner dynamic program
  costs exponential time in source count and the vector case also searches
  factorially many preference orders.

### Vector witness calculation

Whiten each source separately. For a representation S of the whitened
reference X, write `G = I - Cov(X | S)`. For any Gaussian observation Y
conditionally independent of S given X, take `K = Cov(E[X | Y])`.
Twice the MI in nats is `-log det(I - G K)`. The code uses the full
cross-covariances, including the correlation between A and V.

On the range of the target regression Gram A, let O be the regression
Gram for the joint observation of the target and V, restricted to that
same subspace. Set `H = A (I-A)^(-1)` and
`J = (I-A)^(-1/2) (O-A) (I-A)^(-1/2)`. Change variables by setting
`(I - sqrt(A) G sqrt(A))^(-1) - I = sqrt(H) Z sqrt(H)`.
This maps the matrix interval from zero to identity onto itself.
The target relevance becomes `f = log det(I + H Z)` and the joint cost
is `f - log det(I - J Z)`. With budget `B = -log det(I-A)`, the solver
maximizes the smaller of f and `B + log det(I - J Z)`. Both are concave.
The optimum lies at equal values since scaling toward zero or moving
toward identity reaches equality without lowering the smaller value.
The projected solver checks a supporting-plane upper bound. These formulas
use twice the information in nats internally and return bits publicly.

Run the suite with `python -m unittest discover -s tests -v`.

### Delay embedding and optional normalization

For **any positive integer** `d`, set `embedding_dim=d` to convert
each scalar length-`N` time series into overlapping `d`-dimensional vectors.
The default sample spacing is one; `embedding_lag` can change the spacing.

```python
from gaussian_vector_hci import gaussian_vector_hci, delay_embed_sources

# x1, x2, x3 are scalar time series with the same length N.
d = 20  # May be ANY positive integer, provided enough samples remain.

# Direct use: construct vectors and report bits per block sample.
r2_per_sample, r3_per_sample = gaussian_vector_hci(
    [x1, x2, x3], embedding_dim=d, normalize=True
)

# Equivalent explicit construction:
blocks = delay_embed_sources([x1, x2, x3], dimension=d)
r2_total, r3_total = gaussian_vector_hci(blocks)
assert abs(r3_per_sample - r3_total / d) < 1e-10
```

Each embedded row is `[x[t], x[t+lag], ..., x[t+(d-1)*lag]]`.
With `lag=1`, each matrix has shape `(N-d+1, d)`; in general,
the shape is `(N-(d-1)*lag, d)`. The procedure does **not** zero-pad,
wrap, or concatenate across trials. For `d=1`, the input is simply
converted to `(N,1)`; `embedding_dim=None` (default) preserves the
existing scalar/vector input behavior. A `ValueError` is raised when
the series is too short to provide at least three embedded observations.

`normalize=False` is the **backward-compatible default**, and returns
total information for each block. `normalize=True` divides both R2 and
Rn by `d`, reporting **bits per block sample** (or per vector component).
For already-vectorized inputs, normalization uses the common column count.
If input vector dimensions are unequal, normalization is rejected rather
than assigning an ambiguous divisor. The option does not change the
Gaussian optimization itself.

**Interpretation:** Due to overlapping windows and temporal dependencies,
`Rn(d)/d` is a normalized block information quantity, **not necessarily
an information rate**. Arbitrary non-Gaussian time series remain permitted,
but results retain the Gaussian covariance-surrogate limitation described
above. For trials, embed **each trial separately**, then analyze/aggregate
as appropriate; do not allow windows to cross trial boundaries.
