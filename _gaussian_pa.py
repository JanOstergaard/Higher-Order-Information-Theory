"""Penalty-free partially anchored HCI in whitened Gaussian coordinates.

All internal rates use twice the information in nats. A channel from a
whitened reference X is represented by G = I - Cov(X | channel), 0 <= G <= I.
For any observation with K = Cov(E[X | observation]), its relevance is
-log det(I - G K). The scalar path and the three-source vector path do not
require a search over intermediate vector channels.
"""
from functools import lru_cache
from itertools import permutations
import warnings

import numpy as np


_BITS = 2 * np.log(2.0)


def _sym(a):
    return (a + a.T) / 2


def _spectrum(a):
    return np.clip(np.linalg.eigvalsh(_sym(a)), 0, 1)


def _rate(spectrum, scale=1.0):
    with np.errstate(divide="ignore"):
        return -np.log1p(-scale * spectrum).sum()


def _inverse(spectrum, budget):
    """Largest scale in [0,1] whose rate fits the budget."""
    if _rate(spectrum) <= budget:
        return 1.0
    if budget <= 0:
        return 0.0
    if spectrum.size == 1:
        return min(1.0, -np.expm1(-budget) / spectrum[0])
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if _rate(spectrum, mid) <= budget:
            lo = mid
        else:
            hi = mid
    return lo


def _observations(cross, i, a, b):
    """Return regression Grams for a, (a, posterior draw from b), (a,b)."""
    x, y, z = cross[i, a], cross[i, b], cross[a, b]
    base = x @ x.T
    residual = y - x @ z
    # In whitened coordinates V = y X_b + independent noise, Cov(V) = I.
    v = residual @ y.T
    h = z @ y.T
    anchored = base + v @ np.linalg.solve(np.eye(h.shape[1]) - h.T @ h, v.T)
    joint = base + residual @ np.linalg.solve(
        np.eye(z.shape[1]) - z.T @ z, residual.T
    )
    return base, _sym(anchored), _sym(joint)


def _balanced(h, j, candidate, budget):
    """Move toward 0 or I until relevance + additional cost equals budget."""
    eye = np.eye(len(h))

    def slack(z):
        plus = np.linalg.slogdet(eye + h @ z @ h.T)[1]
        minus = np.linalg.slogdet(eye - j @ z @ j.T)[1]
        return budget - plus + minus

    # Along a line in the positive cone, the total cost is increasing.
    low, high = (candidate, eye) if slack(candidate) >= 0 else (
        np.zeros_like(eye), candidate
    )
    for _ in range(50):
        mid = (low + high) / 2
        if slack(mid) >= 0:
            low = mid
        else:
            high = mid
    return low


def _optimize(h, j, budget):
    """Maximize min(f,g) on 0 <= Z <= I using projected ascent.

    f = log det(I + h Z h'), g = budget + log det(I - j Z j').
    At f=g, choose a convex combination of gradients giving a projected
    step tangent to f=g. Concavity gives an upper bound from this gradient.
    """
    eye = np.eye(len(h))
    z = _balanced(h, j, eye, budget)
    step = 1.0
    tol = 2e-8 * max(budget, 1e-5)
    for _ in range(160):
        plus = eye + h @ z @ h.T
        minus = eye - j @ z @ j.T
        f = np.linalg.slogdet(plus)[1]
        df = _sym(h.T @ np.linalg.solve(plus, h))
        dg = -_sym(j.T @ np.linalg.solve(minus, j))
        # Projection onto the matrix interval clips eigenvalues, not entries.
        lo, hi = 0.0, 1.0
        for _ in range(40):
            weight = (lo + hi) / 2
            grad = dg + weight * (df - dg)
            vals, u = np.linalg.eigh(z + step * grad)
            trial = (u * np.clip(vals, 0, 1)) @ u.T
            if np.sum((trial - z) * (df - dg)) < 0:
                lo = weight
            else:
                hi = weight
        gap = np.maximum(0, np.linalg.eigvalsh(grad)).sum() - np.sum(grad * z)
        if gap <= tol:
            return z
        trial = _balanced(h, j, trial, budget)
        if np.linalg.slogdet(eye + h @ trial @ h.T)[1] > f:
            z = trial
            step *= 1.5
        else:
            step *= 0.4
    warnings.warn(f"PA witness did not converge (gap {gap / _BITS:.3g} bits)",
                  RuntimeWarning, stacklevel=3)
    return z


def _witness(a, o):
    """Gaussian witness using only the sufficient subspace for target a."""
    lam, u = np.linalg.eigh(_sym(a))
    keep = lam > 1e-13 * lam[-1]
    lam, u = lam[keep], u[:, keep]
    if not len(lam):
        return np.zeros_like(a)
    if len(lam) == 1:
        return (u @ u.T) * min(1.0, lam[0] / (u.T @ o @ u).item())

    # On the sufficient subspace A=diag(lam). Let H=A/(I-A) and
    # R=(I-sqrt(A) G sqrt(A))^-1-I = sqrt(H) Z sqrt(H).
    # Then 0<=Z<=I and J=(I-A)^(-1/2)(O-A)(I-A)^(-1/2).
    # The matrix determinant lemma gives cost=f(Z)+budget-g(Z).
    if lam[-1] >= 1:
        raise ValueError("Ill-conditioned target covariance; increase ridge.")
    d = 1 / np.sqrt(1 - lam)
    extra = _sym((u.T @ (o - a) @ u) * np.outer(d, d))
    h = np.diag(np.sqrt(lam) * d)
    vals, v = np.linalg.eigh(extra)
    if vals[-1] <= 0:
        return u @ u.T
    if vals[-1] >= 1:
        raise ValueError("Ill-conditioned posterior covariance; increase ridge.")
    j = np.sqrt(np.clip(vals, 0, 1))[:, None] * v.T
    z = _optimize(h, j, _rate(lam))
    # Invert the transformation without dividing by small target eigenvalues.
    g = np.linalg.solve(np.eye(len(lam)) + z @ (h @ h), z)
    return _sym((u * d) @ g @ (u * d).T)


def _worst_sequence(order, advance):
    """Minimum over introductions for a fixed preference ranking.

    For a subset ending in b, every earlier a can be its match. The best
    transition is monotone in the incoming scale, so the worst prefix can
    be taken before maximizing over matches. No enumeration of n! sequences.
    """
    rank = {a: idx for idx, a in enumerate(order)}

    def match(a, b, scale, first):
        if rank[a] > rank[b]:
            a, b = b, a
        return advance(a, b, scale, first)

    @lru_cache(None)
    def worst(group):
        if len(group) == 1:
            return 1.0
        value = 1.0
        for b in group:
            prefix = group - {b}
            scale = worst(prefix)
            best = max(match(a, b, scale, len(prefix) == 1) for a in prefix)
            value = min(value, best)
        return value

    result = worst(frozenset(order))
    worst.cache_clear()
    return result


def _scalar(cross, i, targets):
    """Exact Gaussian chain with a scalar reference and scalar targets."""
    r = {a: abs(cross[i, a].item()) for a in targets}
    # For |x| >= |y|, (y-x*z)^2 <= (x-y*z)^2. The remaining factors
    # y^2/x^2 and 1/(1-y^2*z^2) also favor the stronger target.
    order = sorted(targets, key=r.get, reverse=True)
    factors = {}
    for idx, a in enumerate(order):
        for b in order[idx + 1:]:
            x, y, z = (cross[pair].item() for pair in [(i, a), (i, b), (a, b)])
            extra = (y * (y - x*z))**2 / (1 - (y*z)**2)
            factors[a, b] = x*x / (x*x + extra)
    # Avoid exponential work for the equicorrelated population case.
    if max(factors.values()) - min(factors.values()) <= 8 * np.finfo(float).eps:
        q2 = min(factors.values()) ** (len(order) - 1)
    else:
        q2 = _worst_sequence(order, lambda a, b, t, first: t * factors[a, b])
    return -np.log1p(-q2 * min(r.values())**2)


def _root(g):
    vals, u = np.linalg.eigh(_sym(g))
    return np.sqrt(np.clip(vals, 0, 1))[:, None] * u.T


def _vector(cross, i, targets):
    """Solve three-source Gaussian witnesses, restrict rays for n >= 4."""
    individual = {a: cross[i, a] @ cross[i, a].T for a in targets}
    pair = {}
    shapes = [np.eye(next(iter(individual.values())).shape[0])]
    for a, b in permutations(targets, 2):
        base, anchored, joint = _observations(cross, i, a, b)
        witness = _witness(base, anchored)
        root = _root(witness)
        profile = [_rate(_spectrum(root @ k @ root.T))
                   for k in (base, individual[b], joint)]
        pair[a, b] = (anchored, joint, profile)
        if len(targets) > 2:
            largest = np.linalg.eigvalsh(witness)[-1]
            if largest > 0:
                shape = witness / largest
                if not any(np.allclose(shape, g, rtol=0, atol=1e-12) for g in shapes):
                    shapes.append(shape)
    if len(targets) == 2:
        # Either oriented witness itself realizes the three-source optimum.
        return max(min(profile[:2]) for _, _, profile in pair.values())

    # Restrict all noninitial channels to G=t*shape within a trial.
    # This makes the common terminal channel explicit across all sequences.
    best = 0.0
    initial = {a: _rate(_spectrum(k)) for a, k in individual.items()}
    for shape in shapes:
        root = _root(shape)

        def spec(k):
            return _spectrum(root @ k @ root.T)

        single = {a: spec(k) for a, k in individual.items()}
        if min(_rate(s) for s in single.values()) <= best:
            continue
        limits = {}
        for (a, b), (anchored, joint, profile) in pair.items():
            cap = min(_inverse(s, bound) for s, bound in zip(
                (single[a], single[b], spec(joint)), profile
            ))
            limits[a, b] = (cap, spec(anchored))

        @lru_cache(None)
        def advance(a, b, t, first):
            cap, cost = limits[a, b]
            budget = initial[a] if first else _rate(single[a], t)
            if _rate(cost, min(t, cap)) <= budget:
                return min(t, cap)
            return min(t, cap, _inverse(cost, budget))

        scale = max(_worst_sequence(order, advance) for order in permutations(targets))
        best = max(best, min(_rate(s, scale) for s in single.values()))
    return best


def partially_anchored(cov, blocks):
    """Return minimum pair MI and PA score in total bits."""
    if not np.all(np.isfinite(cov)):
        raise ValueError("Covariance must be finite.")
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Singular joint covariance; check data or ridge.") from exc
    white = []
    for sl in blocks:
        lower = np.linalg.cholesky(cov[sl, sl])
        white.append(np.linalg.inv(lower))
    cross = {}
    rates = []
    for i, a in enumerate(blocks):
        for j in range(i):
            c = white[i] @ cov[a, blocks[j]] @ white[j].T
            cross[i, j], cross[j, i] = c, c.T
            s = np.linalg.svd(c, compute_uv=False)
            if s[0] >= 1:
                raise ValueError("Singular pair covariance; check data or ridge.")
            rates.append(_rate(s*s))
    if not rates:
        return np.inf, np.inf
    r2 = min(rates)
    if len(blocks) == 2 or r2 == 0:
        return float(r2 / _BITS), float(r2 / _BITS)
    scalar = all(len(w) == 1 for w in white)
    score = r2
    for i in range(len(blocks)):
        targets = tuple(j for j in range(len(blocks)) if j != i)
        score = min(score, (_scalar if scalar else _vector)(cross, i, targets))
        if score == 0:
            break
    return float(r2 / _BITS), float(score / _BITS)
