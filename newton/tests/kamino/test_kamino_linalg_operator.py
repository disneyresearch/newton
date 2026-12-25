# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the linear operators in linalg/operator.py"""

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

from newton._src.solvers.kamino._src.linalg import (
    BlockSparseOperator,
    CallbackOperator,
    ConjugateResidualSolver,
    DenseOperator,
    DiagonalOperator,
    LinearOperatorInfo,
)
from newton._src.solvers.kamino._src.linalg.sparse_matrix import BlockDType, BlockSparseMatrices
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.kamino.utils.make import make_dense_matrix_storage
from newton.tests.unittest_utils import NewtonTestCase, get_test_devices

BLOCK_SIZE = 3
DIMS = [6, 3, 9]
MAX_DIMS = [6, 6, 9]  # The second world has inactive rows
MASK = [True, True, False]


class TestLinearOperators(NewtonTestCase):
    """Compares the products and diagonal of each operator with explicit matrices."""

    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        setup_test_output(self, verbose=test_context.verbose)
        self.rng = np.random.default_rng(7)

    def _make_info(self, device) -> LinearOperatorInfo:
        info = LinearOperatorInfo()
        info.finalize(dimensions=MAX_DIMS, dtype=wp.float32, device=device)
        info.dim = wp.array(DIMS, dtype=wp.int32, device=device)
        return info

    def _make_operators(self, device):
        """Yields the name, operator and reference matrices of each kind of operator."""
        info = self._make_info(device)
        # Nonsymmetric matrices, so that a transposed product is detected
        matrices = [self.rng.standard_normal((n, n)).astype(np.float32) for n in DIMS]

        dense = DenseOperator(
            info, wp.array(make_dense_matrix_storage(info, matrices), dtype=wp.float32, device=device)
        )
        yield "dense", dense, matrices

        diag = self.rng.standard_normal(info.total_vec_size).astype(np.float32)
        diag_matrices = [np.diag(diag[o : o + n]) for o, n in zip(info.vio.numpy(), DIMS, strict=True)]
        yield "diagonal", DiagonalOperator(info, wp.array(diag, dtype=wp.float32, device=device)), diag_matrices

        bsm = BlockSparseMatrices()
        bsm.finalize(
            max_dims=[(n, n) for n in MAX_DIMS],
            capacities=[(n // BLOCK_SIZE) ** 2 for n in MAX_DIMS],
            nzb_dtype=BlockDType(wp.float32, (BLOCK_SIZE, BLOCK_SIZE)),
            device=device,
        )
        coords = np.zeros((bsm.sum_of_num_nzb, 2), dtype=np.int32)
        for start, n in zip(bsm.nzb_start.numpy(), DIMS, strict=True):
            rows_cols = np.stack(np.meshgrid(range(0, n, BLOCK_SIZE), range(0, n, BLOCK_SIZE), indexing="ij"), axis=-1)
            coords[start : start + (n // BLOCK_SIZE) ** 2] = rows_cols.reshape(-1, 2)
        bsm.dims.assign(np.array([(n, n) for n in DIMS], dtype=np.int32))
        bsm.num_nzb.assign(np.array([(n // BLOCK_SIZE) ** 2 for n in DIMS], dtype=np.int32))
        bsm.nzb_coords.assign(coords)
        bsm.assign(matrices)
        yield "block_sparse", BlockSparseOperator(info, bsm), matrices

        yield "callback", CallbackOperator(info, dense.gemv, dense.matvec), matrices
        yield "callback_gemv_only", CallbackOperator(info, dense.gemv), matrices

    def _check_product(self, operator, matrices, x, y0, y, alpha, beta):
        for world, matrix in enumerate(matrices):
            start = int(operator.info.vio.numpy()[world])
            if MASK[world]:
                rows = slice(start, start + DIMS[world])
                np.testing.assert_allclose(y[rows], alpha * matrix @ x[rows] + beta * y0[rows], atol=1e-5, rtol=1e-5)
            else:
                rows = slice(start, start + MAX_DIMS[world])
                np.testing.assert_array_equal(y[rows], y0[rows])

    def test_products(self):
        for device in get_test_devices():
            for name, operator, matrices in self._make_operators(device):
                size = operator.info.total_vec_size
                x = self.rng.standard_normal(size).astype(np.float32)
                y0 = self.rng.standard_normal(size).astype(np.float32)
                x_wp = wp.array(x, dtype=wp.float32, device=device)
                mask = wp.array(MASK, dtype=wp.bool, device=device)

                for alpha, beta in [(1.0, 0.0), (-1.0, 1.0), (0.5, -2.0)]:
                    with self.subTest(device=str(device), operator=name, alpha=alpha, beta=beta):
                        y_wp = wp.array(y0, dtype=wp.float32, device=device)
                        operator.gemv(x_wp, y_wp, mask, alpha=alpha, beta=beta)
                        self._check_product(operator, matrices, x, y0, y_wp.numpy(), alpha, beta)

                with self.subTest(device=str(device), operator=name, product="matvec"):
                    y_wp = wp.array(y0, dtype=wp.float32, device=device)
                    operator.matvec(x_wp, y_wp, mask)
                    self._check_product(operator, matrices, x, y0, y_wp.numpy(), 1.0, 0.0)

    def test_diagonal(self):
        for device in get_test_devices():
            for name, operator, matrices in self._make_operators(device):
                with self.subTest(device=str(device), operator=name):
                    out = wp.zeros(operator.info.total_vec_size, dtype=wp.float32, device=device)
                    if name not in ("dense", "diagonal"):
                        with self.assertRaises(NotImplementedError):
                            operator.diagonal(out)
                        continue
                    operator.diagonal(out)
                    for start, matrix in zip(operator.info.vio.numpy(), matrices, strict=True):
                        np.testing.assert_array_equal(out.numpy()[start : start + len(matrix)], np.diag(matrix))

    def test_iterative_solver_operator_checks(self):
        device = wp.get_device("cpu")
        info = self._make_info(device)
        with self.assertRaises(ValueError):
            ConjugateResidualSolver(operator=SimpleNamespace(info=info), device=device)

        # Only dense operators accept matrix data
        operator = DiagonalOperator(info, wp.ones(info.total_vec_size, dtype=wp.float32, device=device))
        solver = ConjugateResidualSolver(operator=operator, device=device, preconditioner="jacobi")
        self.assertIs(solver.operator, operator)
        with self.assertRaises(ValueError):
            solver.compute(wp.zeros(info.matrix_shape, dtype=wp.float32, device=device))


if __name__ == "__main__":
    unittest.main(verbosity=2)
