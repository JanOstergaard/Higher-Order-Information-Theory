"""Regression cases for partially anchored Gaussian information matching."""
from itertools import permutations
import unittest
from functools import partial

import numpy as np

from gaussian_vector_hci import compute_gaussian_vector_hci, gaussian_vector_hci
from _gaussian_pa import _witness

# Pin the legacy method independently of the public default.
gaussian_vector_hci = partial(gaussian_vector_hci, method="pa")
compute_gaussian_vector_hci = partial(compute_gaussian_vector_hci, method="pa")


def samples(cov, dims):
    """Deterministic centered samples with the requested sample covariance."""
    n = len(cov)
    data = np.vstack((np.eye(n), -np.eye(n))) @ np.linalg.cholesky(cov).T
    return np.split(data * np.sqrt((2*n - 1)/2), np.cumsum(dims)[:-1], axis=1)


def equicorrelated(n, d, rho):
    cov = np.kron((1-rho)*np.eye(n) + rho, np.eye(d))
    return samples(cov, [d]*n)


def g(r):
    return -0.5 * np.log2(1-r*r)


def scalar_brute(c):
    """Enumerate both orders, without the implementation's ordering shortcuts."""
    scores = []
    for i in range(len(c)):
        targets = set(range(len(c))) - {i}
        def factor(a, b):
            x, y, z = c[i, a], c[i, b], c[a, b]
            r = np.array([x, y*y])
            gamma = np.sqrt(r @ np.linalg.solve([[1, y*z], [y*z, 1]], r))
            return abs(x)/gamma

        def trial(order, sequence):
            q = 1.
            for k, b in enumerate(sequence[1:], 1):
                q *= max(factor(*sorted((a,b), key=order.index))
                         for a in sequence[:k])
            return q

        q = max(min(trial(p,s) for s in permutations(targets))
                for p in permutations(targets))
        scores.append(g(q*min(abs(c[i,j]) for j in targets)))
    return min(scores)


class TestPartiallyAnchored(unittest.TestCase):
    def test_population_values(self):
        for n, d in [(3,1), (3,3), (4,2), (5,1), (6,1)]:
            for rho in (.1, .8):
                with self.subTest(n=n, d=d, rho=rho):
                    sources = equicorrelated(n, d, rho)
                    w2 = (1-rho**4)/(1+rho**2-2*rho**3)
                    result = gaussian_vector_hci(sources, ridge=0)
                    np.testing.assert_allclose(result, [
                        d*g(rho), d*g(rho*w2**((n-2)/2))
                    ], atol=1e-10)

    def test_signed_scalar_orders_and_monotonicity(self):
        rng = np.random.default_rng(2026)
        for _ in range(5):
            m = rng.normal(size=(4, 6))
            c = np.corrcoef(m)
            x = samples(c, [1]*4)
            r2, r4 = gaussian_vector_hci(x, ridge=0)
            self.assertAlmostEqual(r4, scalar_brute(c), places=11)
            for k in range(4):
                _, r3 = gaussian_vector_hci(x[:k] + x[k+1:], ridge=0)
                self.assertLessEqual(r4, r3+1e-12)

    def test_markov_chain(self):
        for n in (3,4,6):
            idx = np.arange(n)
            c = (-.8)**np.abs(idx[:,None]-idx)
            r2, rn = gaussian_vector_hci(samples(c, [1]*n), ridge=0)
            self.assertAlmostEqual(rn, g(.8**(n-1)))
            self.assertAlmostEqual(r2, rn)

    def test_duplicates_and_near_copy(self):
        for d in (1, 2):
            x = equicorrelated(3, d, .65)
            for ridge in (0, 1e-6):
                expected = gaussian_vector_hci(x, ridge=ridge)
                actual = gaussian_vector_hci([x[1].copy(), *x, x[0]], ridge=ridge)
                np.testing.assert_allclose(actual, expected, atol=1e-8)
        x, y, noise = samples(np.eye(3), [1]*3)
        y = .6*x + .8*y
        _, r3 = gaussian_vector_hci([x, y, y+1e-4*noise], ridge=0)
        self.assertAlmostEqual(r3, g(.6), places=7)
        self.assertTrue(np.isinf(gaussian_vector_hci([x, x])[1]))

    def test_private_modes(self):
        # Each pair shares a different noisy component. A preferred target
        # can only use its own mode of the reference.
        a, b, c, u, v, w = samples(np.eye(6), [1]*6)
        x = [np.hstack(pair) for pair in [(a,b), (a+u,c), (b+v,c+w)]]
        r2, r3 = gaussian_vector_hci(x, ridge=0)
        self.assertAlmostEqual(r2, .5)
        self.assertAlmostEqual(r3, 0)

    def test_unequal_dimensions_and_rotations(self):
        rng = np.random.default_rng(63)
        a = rng.normal(size=(6, 8))
        x = samples(a @ a.T, [2,3,1])
        original = gaussian_vector_hci(x, ridge=0)
        rotated = [x[2], x[0] @ [[1,2],[-1,1]], x[1]]
        np.testing.assert_allclose(
            compute_gaussian_vector_hci(rotated, ridge=0), original, atol=1e-7
        )
        self.assertGreater(original[1], 0)
        self.assertLessEqual(original[1], original[0])

    def test_vector_chain(self):
        rng = np.random.default_rng(91)
        m = rng.normal(size=(7, 10))
        x = samples(m @ m.T, [2,1,2,2])
        result = gaussian_vector_hci(x, ridge=0)
        self.assertGreater(result[1], 0)
        self.assertLessEqual(result[1], result[0])
        np.testing.assert_allclose(gaussian_vector_hci(x[::-1], ridge=0),
                                   result, atol=1e-7)

    def test_noncommuting_witness(self):
        # Compare the optimized relevance against a dense independent
        # search over rank-one directions and test the original budget.
        a = np.array([[.07029907,-.17253344],[-.17253344,.70060472]])
        o = np.array([[.09050803,-.15071595],[-.15071595,.85564082]])
        gram = _witness(a, o)
        self.assertGreaterEqual(np.linalg.eigvalsh(gram)[0], -1e-10)
        self.assertLessEqual(np.linalg.eigvalsh(gram)[1], 1+1e-10)
        d = np.linalg.det(np.eye(2)-a)
        self.assertAlmostEqual(np.linalg.det(np.eye(2)-gram@o), d, places=8)
        theta = np.linspace(0, np.pi, 200000)
        v = np.stack((np.sin(theta), np.cos(theta)))
        strength = np.minimum(1, (1-d)/np.sum(v*(o@v), axis=0))
        best = np.max(strength*np.sum(v*(a@v), axis=0))
        self.assertAlmostEqual(np.linalg.det(np.eye(2)-gram@a), 1-best, delta=5e-6)

    def test_validation(self):
        x = np.arange(10.)
        with self.assertRaises(ValueError):
            gaussian_vector_hci([x, x], method="other")
        with self.assertRaises(ValueError):
            gaussian_vector_hci([x, np.ones(10)])
