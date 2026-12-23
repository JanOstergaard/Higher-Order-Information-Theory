"""ISIT 2027 scalar Gaussian HCI and Gaussian vector path information."""
from __future__ import annotations

import numpy as np


def _bits(s):
    """Gaussian MI for canonical correlations s (possibly scalar)."""
    if np.any(s >= 1):
        return np.inf
    return float(-0.5 * np.log1p(-s*s).sum() / np.log(2))


def _scalar(r):
    n = len(r)
    edges = r[np.triu_indices(n, 1)]
    weakest = float(edges.min())
    if weakest == 0 or n == 2:
        return _bits(weakest)
    if np.all(edges == weakest):
        return _bits(weakest ** (n - 1))

    # For each unplaced j, keep the smallest product along any subsequence
    # of the current prefix followed by j. Extending paths multiplies by a
    # nonnegative scalar, so only the minimum to each endpoint is needed.
    result = weakest
    for i in range(n):
        best = 0.0

        def visit(pending, score):
            nonlocal best
            if score <= best or best >= result:
                return
            if not pending:
                best = score
                return
            for j, p in pending.items():
                rest = {k: min(q, p * r[j, k])
                        for k, q in pending.items() if k != j}
                # Each remaining endpoint is reachable even if all later
                # vertices are skipped. Its current value bounds the score.
                visit(rest, min(score, p, min(rest.values(), default=1.0)))

        visit({j: r[i, j] for j in range(n) if j != i}, result)
        result = min(result, best)
        if result == 0:
            break
    return _bits(result)


def _vector(cross, n, pair_min):
    # Different paths can preserve different directions. Keep every matrix
    # product ending in the prefix, even if its current MI is larger.
    result = pair_min
    for i in range(n):
        best = 0.0

        def visit(remaining, paths, score):
            nonlocal best
            if score <= best or best >= result:
                return
            if not remaining:
                best = score
                return
            for j in remaining:
                extended = [(j, cross[i, j])]
                extended.extend((j, p @ cross[k, j]) for k, p in paths)
                bound = score
                for _, product in extended:
                    bound = min(bound, _bits(np.linalg.svd(product, compute_uv=False)))
                    if bound <= best:
                        break
                if bound > best:
                    visit(remaining - {j}, paths + extended, bound)

        visit(set(range(n)) - {i}, [], result)
        result = min(result, best)
        if result == 0:
            break
    return result


def gaussian_path(cov, blocks):
    """Return minimum pair MI and min-reference max-order min-path MI."""
    if not np.isfinite(cov).all() or np.any(np.diag(cov) <= 0):
        raise ValueError("Gaussian sources require finite positive variances.")
    n = len(blocks)
    if n == 1:  # identical observations after duplicate removal
        return np.inf, np.inf
    if len(cov) == n:
        sd = np.sqrt(np.diag(cov))
        r = np.minimum(1.0, np.abs(cov) / np.outer(sd, sd))
        return _bits(r[np.triu_indices(n, 1)].min()), _scalar(r)

    try:
        lower = [np.linalg.cholesky(cov[b, b]) for b in blocks]
    except np.linalg.LinAlgError as exc:
        raise ValueError("Singular source covariance; increase ridge.") from exc
    cross = {}
    pair_min = np.inf
    for i, a in enumerate(blocks):
        for j in range(i):
            left = np.linalg.solve(lower[i], cov[a, blocks[j]])
            c = np.linalg.solve(lower[j], left.T).T
            cross[i, j], cross[j, i] = c, c.T
            pair_min = min(pair_min, _bits(np.linalg.svd(c, compute_uv=False)))
    if n == 2 or pair_min == 0:
        return pair_min, pair_min
    return pair_min, _vector(cross, n, pair_min)
