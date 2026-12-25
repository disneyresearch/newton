# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
KAMINO: Linear Algebra: Core types and utilities for sparse multi-world linear systems

This module provides data structures and utilities for managing multiple
independent linear systems, including rectangular and square systems.
"""

from typing import Any, Generic

import warp as wp

from .blas import (
    block_sparse_gemv,
    block_sparse_matvec,
    block_sparse_transpose_gemv,
    block_sparse_transpose_matvec,
)
from .sparse_matrix import BlockSparseMatrices
from .types import IndexType, ScalarType

###
# Module interface
###

__all__ = [
    "BlockSparseLinearOperators",
]


class BlockSparseLinearOperators(Generic[ScalarType, IndexType]):
    """
    A Block-Sparse Linear Operator container for representing
    and operating on multiple independent sparse linear systems.
    """

    def __init__(self, bsm: BlockSparseMatrices[ScalarType, IndexType, Any] | None = None):
        self.bsm = bsm

    ###
    # On-device Data
    ###

    bsm: BlockSparseMatrices[ScalarType, IndexType, Any] | None = None
    """
    The underlying block-sparse matrix used by this operator.
    """

    ###
    # Properties
    ###

    @property
    def num_matrices(self) -> int:
        return self.bsm.num_matrices

    @property
    def max_of_max_dims(self) -> tuple[int, int]:
        return self.bsm.max_of_max_dims

    @property
    def dtype(self) -> type[ScalarType]:
        return self.bsm.nzb_dtype.dtype

    @property
    def device(self) -> wp.DeviceLike:
        return self.bsm.device

    ###
    # Operations
    ###

    def clear(self):
        """Clears all variable sub-blocks."""
        self.bsm.clear()

    def zero(self):
        """Sets all sub-block data to zero."""
        self.bsm.zero()

    def matvec(self, x: wp.array[ScalarType], y: wp.array[ScalarType], matrix_mask: wp.array[wp.bool]):
        """Performs the sparse matrix-vector product `y = A @ x`."""
        block_sparse_matvec(self.bsm, x, y, matrix_mask)

    def matvec_transpose(self, y: wp.array[ScalarType], x: wp.array[ScalarType], matrix_mask: wp.array[wp.bool]):
        """Performs the sparse matrix-transpose-vector product `x = A^T @ y`."""
        block_sparse_transpose_matvec(self.bsm, y, x, matrix_mask)

    def gemv(
        self,
        x: wp.array[ScalarType],
        y: wp.array[ScalarType],
        matrix_mask: wp.array[wp.bool],
        alpha: ScalarType = 1.0,
        beta: ScalarType = 0.0,
    ):
        """Performs a BLAS-like generalized sparse matrix-vector product `y = alpha * A @ x + beta * y`."""
        block_sparse_gemv(self.bsm, x, y, alpha, beta, matrix_mask)

    def gemv_transpose(
        self,
        y: wp.array[ScalarType],
        x: wp.array[ScalarType],
        matrix_mask: wp.array[wp.bool],
        alpha: ScalarType = 1.0,
        beta: ScalarType = 0.0,
    ):
        """Performs a BLAS-like generalized sparse matrix-transpose-vector product `x = alpha * A^T @ y + beta * x`."""
        block_sparse_transpose_gemv(self.bsm, y, x, alpha, beta, matrix_mask)
