"""Check the public estimator against Theorem 2 and exhaustive paths."""
from itertools import combinations, permutations
import unittest

import numpy as np

from gaussian_vector_hci import gaussian_vector_hci as estimate


def samples(cov, dims):
    lower = np.linalg.cholesky(cov)
    data = np.vstack([lower.T, -lower.T])
    return np.split(data, np.cumsum(dims)[:-1], axis=1)


def exhaustive(cov, dims):
    # Independent oracle in raw coordinates using the conditional covariance
    # determinant. Enumerate every order and every nonempty subsequence.
    blocks = np.split(np.arange(len(cov)), np.cumsum(dims)[:-1])

    def block(i, j):
        return cov[np.ix_(blocks[i], blocks[j])]

    def mi(i, path):
        cross = block(i, path[0])
        for a, b in zip(path, path[1:]):
            cross = cross @ np.linalg.solve(block(a, a), block(a, b))
        y = path[-1]
        cond = block(i, i) - cross @ np.linalg.solve(block(y, y), cross.T)
        return 0.5 * np.log2(np.linalg.det(block(i, i)) / np.linalg.det(cond))

    indices = set(range(len(dims)))
    return min(max(min(mi(i, p) for k in range(1, len(dims))
                       for p in combinations(order, k))
                   for order in permutations(indices - {i}))
               for i in indices)


class GaussianPathTests(unittest.TestCase):
    def test_paper(self):
        for n in range(2, 6):
            x = samples((np.eye(n) + 1)/2, [1]*n)
            expected = -0.5*np.log2([0.75, 1-0.5**(2*n-2)])
            for method in ('auto', 'isit2027', 'path'):
                np.testing.assert_allclose(estimate(x, method=method, ridge=0), expected)
            np.testing.assert_allclose(estimate(x, ridge=0), expected)

    def test_all_subsequences(self):
        rng = np.random.default_rng(413)
        for dims in ([1]*5, [2, 3, 1, 2], [2]*4):
            for _ in range(4):
                a = rng.normal(size=(sum(dims), sum(dims)))
                cov = a @ a.T + np.eye(len(a))
                x = samples(cov, dims)
                expected = exhaustive(cov, dims)
                for sources in (x, x[::-1], x + [x[0]]):
                    r2, rn = estimate(sources, method='path', ridge=0)
                    self.assertLessEqual(rn, r2)
                    self.assertAlmostEqual(rn, expected, places=12)

    def test_vectors_and_embedding(self):
        x = samples(np.kron((np.eye(3)+1)/2, np.eye(2)), [2]*3)
        np.testing.assert_allclose(estimate(x), estimate(x, method='pa'))
        with self.assertRaisesRegex(ValueError, 'scalar'):
            estimate(x, method='isit2027')
        result = estimate(x, method='path', normalize=True, ridge=0)
        np.testing.assert_allclose(result, -0.5*np.log2([0.75, 1-0.5**4]))
        series = np.random.default_rng(70).normal(size=(3, 100))
        with self.assertRaisesRegex(ValueError, 'scalar'):
            estimate(series, method='isit2027', embedding_dim=2)
        np.testing.assert_allclose(estimate(series, embedding_dim=1),
                                   estimate(series, method='isit2027'))

    def test_zero_duplicates_and_validation(self):
        x = samples(np.eye(3), [1]*3)
        self.assertEqual(estimate(x), (0., 0.))
        self.assertEqual(estimate([x[0]]*3), (np.inf, np.inf))
        with self.assertRaises(ValueError):
            estimate([x[0], np.ones_like(x[0])])
