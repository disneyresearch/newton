# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the RedundantRowProjection class from linalg/redundancy_projection.py"""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.kamino._src.linalg import RedundantRowProjection, RedundantRowShift
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.kamino.test_kamino_linalg_redundancy import RedundantProblem
from newton.tests.unittest_utils import NewtonTestCase


def regularize_and_factorize(
    problem: RedundantProblem, eta: float, perms: list[np.ndarray] | None = None, padded: bool = False
):
    """
    Adds ``eta`` times the diagonal to the matrices of ``problem`` in-place, and returns the flat lower Cholesky
    factors of the matrices, or of the matrices permuted by ``perms``, with the inverse flat permutations.
    The factors have a row stride of their dimension, or of the largest dimension with NaN padding if ``padded``.
    """
    maxdim = max(problem.dims)
    D = problem.D.numpy()
    L = np.full_like(D, np.nan) if padded else np.zeros_like(D)
    inverse = np.zeros(len(problem.dims) * maxdim, dtype=np.int32)
    for w, n in enumerate(problem.dims):
        K = D[w, : n * n].reshape(n, n).astype(np.float64)
        K += eta * np.diag(np.diag(K))
        D[w, : n * n] = K.ravel()
        p = np.arange(n) if perms is None else perms[w]
        factor = np.linalg.cholesky(K[np.ix_(p, p)])
        if padded:
            L[w].reshape(maxdim, maxdim)[:n, :n] = factor
        else:
            L[w, : n * n] = factor.ravel()
        inverse[w * maxdim + p] = np.arange(n)
    problem.D.assign(D)
    device = problem.D.device
    return wp.array(L, dtype=wp.float32, device=device), wp.array(inverse, dtype=wp.int32, device=device)


class TestRedundantRowProjection(NewtonTestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.device = test_context.device

        setup_test_output(self)

    def test_00_removes_null_part(self):
        """Check that the projection subtracts the orthogonal null part of the block of a scaled source."""
        num_redundant = [3, 20, 0]
        rng = np.random.default_rng(5)
        for method in ("solve", "factor", "permuted_factor"):
            problem = RedundantProblem(
                dims=[16, 60, 12],
                offsets=[2, 4, 1],
                num_rows=[10, 50, 6],
                num_redundant=num_redundant,
                device=self.device,
            )
            shift = RedundantRowShift(len(problem.dims), problem.max_rows, threshold=1e-5, device=self.device)
            problem.detect(shift)
            num_worlds, maxdim = len(problem.dims), max(problem.dims)
            vio = wp.array(np.arange(num_worlds) * maxdim, dtype=wp.int32, device=self.device)
            size = num_worlds * maxdim
            projection = RedundantRowProjection(
                num_worlds, problem.max_rows, max_columns=24, max_dim=maxdim, vector_size=size, device=self.device
            )
            rows = (vio, problem.row_offset, problem.rows)

            # Compute the basis with solves on the host, or with the factors of the slightly regularized matrices
            with self.subTest(method=method):
                if method == "solve":

                    def solve(rhs: wp.array, x: wp.array, problem=problem, maxdim=maxdim):
                        b = rhs.numpy()
                        out = np.zeros_like(b)
                        for w, n in enumerate(problem.dims):
                            block = slice(w * maxdim, w * maxdim + n)
                            out[block] = np.linalg.solve(problem.shifted_matrix(w).astype(np.float64), b[block])
                        x.assign(out)

                    projection.compute_basis_from_solve(problem.dim, *rows, shift.shifts, solve)
                else:
                    perms = None
                    if method == "permuted_factor":
                        perms = [rng.permutation(n) for n in problem.dims]
                    L, inverse = regularize_and_factorize(problem, 1e-7, perms, padded=True)
                    ld = wp.full(num_worlds, maxdim, dtype=wp.int32, device=self.device)
                    projection.compute_basis_from_factor(
                        problem.dim, *rows, shift.shifts, L, ld, inverse if perms is not None else None
                    )

                for scaled in (False, True):
                    source = rng.standard_normal(size).astype(np.float32)
                    target = rng.standard_normal(size).astype(np.float32)
                    scale = rng.uniform(0.5, 2.0, size).astype(np.float32)
                    target_wp = wp.array(target, dtype=wp.float32, device=self.device)
                    projection.project(
                        *rows,
                        source=wp.array(source, dtype=wp.float32, device=self.device),
                        target=target_wp,
                        scale=wp.array(scale, dtype=wp.float32, device=self.device) if scaled else None,
                    )

                    # Compare with the orthogonal projection onto the null space of the block
                    expected = target.astype(np.float64)
                    b = source * (scale if scaled else 1.0)
                    for w, (D, redundant) in enumerate(zip(problem.matrices, num_redundant, strict=True)):
                        offset, num_rows = problem.offsets[w], problem.num_rows[w]
                        block = slice(w * maxdim + offset, w * maxdim + offset + num_rows)
                        A = D[offset : offset + num_rows, offset : offset + num_rows].astype(np.float64)
                        null = np.linalg.eigh(A)[1][:, :redundant]
                        expected[block] -= null @ (null.T @ b[block])
                    np.testing.assert_allclose(target_wp.numpy(), expected, rtol=0.0, atol=1e-4 * np.abs(b).max())

    def test_01_ignores_extra_shifted_rows(self):
        """Check that the shifted rows beyond the number of columns are left out, and the basis stays finite."""
        problem = RedundantProblem(dims=[20], offsets=[0], num_rows=[16], num_redundant=[5], device=self.device)
        shift = RedundantRowShift(1, problem.max_rows, threshold=1e-5, device=self.device)
        problem.detect(shift)
        vio = wp.zeros(1, dtype=wp.int32, device=self.device)
        projection = RedundantRowProjection(1, 16, max_columns=2, max_dim=20, vector_size=20, device=self.device)
        L, _ = regularize_and_factorize(problem, 1e-7)
        ld = wp.full(1, 20, dtype=wp.int32, device=self.device)
        rows = (vio, problem.row_offset, problem.rows)
        projection.compute_basis_from_factor(problem.dim, *rows, shift.shifts, L, ld)
        self.assertEqual(int(projection._num_columns.numpy()[0]), 2)
        target = wp.array(np.ones(20, dtype=np.float32), dtype=wp.float32, device=self.device)
        projection.project(*rows, source=target, target=target)
        self.assertTrue(np.all(np.isfinite(target.numpy())))


if __name__ == "__main__":
    newton.utils.setup_console_logging()
    setup_tests()
    unittest.main(verbosity=2)
