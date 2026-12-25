# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
KAMINO: Linear Algebra: Batched square linear operators

Solvers that only need products with a matrix work on the :class:`LinearOperator` interface,
independently of whether the matrix is stored densely, sparsely, or not at all.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Generic

import warp as wp

from .....core.types import override
from . import blas
from .core import LinearOperatorInfo
from .sparse_matrix import BlockSparseMatrices
from .types import IndexType, ScalarType

###
# Module interface
###

__all__ = [
    "BlockSparseOperator",
    "CallbackOperator",
    "DenseOperator",
    "DiagonalOperator",
    "LinearOperator",
]


###
# Interface
###


class LinearOperator(ABC, Generic[ScalarType, IndexType]):
    """A batch of independent square linear operators, one per world.

    Vectors are flat arrays holding all worlds, with the offsets given by ``info.vio``. Products only
    touch the active rows (``info.dim``) of the worlds selected by the mask.
    """

    info: LinearOperatorInfo[ScalarType, IndexType]
    """Dimensions and vector offsets of the operators."""

    @abstractmethod
    def gemv(
        self,
        x: wp.array[ScalarType],
        y: wp.array[ScalarType],
        world_mask: wp.array[wp.bool],
        alpha: float = 1.0,
        beta: float = 0.0,
    ) -> None:
        """Computes ``y = alpha * A @ x + beta * y`` for the selected worlds."""

    def matvec(self, x: wp.array[ScalarType], y: wp.array[ScalarType], world_mask: wp.array[wp.bool]) -> None:
        """Computes ``y = A @ x`` for the selected worlds."""
        self.gemv(x, y, world_mask, alpha=1.0, beta=0.0)

    def diagonal(self, out: wp.array[ScalarType]) -> None:
        """Writes the diagonal of the operator that :meth:`gemv` applies to the active rows of ``out``."""
        raise NotImplementedError(f"{type(self).__name__} does not provide its diagonal.")


###
# Implementations
###


class DenseOperator(LinearOperator[ScalarType, IndexType]):
    """Dense matrices, stored in one aligned row per world."""

    def __init__(self, info: LinearOperatorInfo[ScalarType, IndexType], mat: wp.array2d[ScalarType] | None = None):
        """
        Args:
            info: Dimensions and vector offsets of the matrices, held by reference.
            mat: Matrix storage. May be omitted for solvers that only need ``info``
                because they assemble the matrix into their own storage.
        """
        self.info = info
        self.mat = mat

    @override
    def gemv(self, x, y, world_mask, alpha=1.0, beta=0.0) -> None:
        info = self.info
        blas.dense_gemv(self.mat, x, y, info.dim, world_mask, alpha, beta, info.max_dimension, info.vio)

    @override
    def diagonal(self, out: wp.array[ScalarType]) -> None:
        blas.dense_diagonal(self.mat, out, self.info.dim, self.info.vio, self.info.max_dimension)


class DiagonalOperator(LinearOperator[ScalarType, IndexType]):
    """Diagonal matrices, stored as a flat vector."""

    def __init__(self, info: LinearOperatorInfo[ScalarType, IndexType], diag: wp.array[ScalarType]):
        self.info = info
        self.diag = diag

    @override
    def gemv(self, x, y, world_mask, alpha=1.0, beta=0.0) -> None:
        info = self.info
        blas.diag_gemv(self.diag, x, y, info.dim, world_mask, info.vio, alpha, beta, info.max_dimension)

    @override
    def diagonal(self, out: wp.array[ScalarType]) -> None:
        wp.copy(out, self.diag)


class BlockSparseOperator(LinearOperator[ScalarType, IndexType]):
    """Square block-sparse matrices.

    Products use the row and column offsets of the matrices, which must match ``info.vio``.
    """

    def __init__(
        self, info: LinearOperatorInfo[ScalarType, IndexType], bsm: BlockSparseMatrices[ScalarType, IndexType, Any]
    ):
        self.info = info
        self.bsm = bsm

    @override
    def gemv(self, x, y, world_mask, alpha=1.0, beta=0.0) -> None:
        blas.block_sparse_gemv(self.bsm, x, y, alpha, beta, world_mask)

    @override
    def matvec(self, x, y, world_mask) -> None:
        blas.block_sparse_matvec(self.bsm, x, y, world_mask)


class CallbackOperator(LinearOperator[ScalarType, IndexType]):
    """Operator whose products are computed by functions."""

    def __init__(
        self,
        info: LinearOperatorInfo[ScalarType, IndexType],
        gemv_fn: Callable[..., None],
        matvec_fn: Callable[..., None] | None = None,
    ):
        """
        Args:
            info: Dimensions and vector offsets of the operators.
            gemv_fn: Function called as ``gemv_fn(x, y, world_mask, alpha, beta)``.
            matvec_fn: Optional function called as ``matvec_fn(x, y, world_mask)``. Defaults to ``gemv_fn``.
        """
        self.info = info
        self._gemv_fn = gemv_fn
        self._matvec_fn = matvec_fn

    @override
    def gemv(self, x, y, world_mask, alpha=1.0, beta=0.0) -> None:
        self._gemv_fn(x, y, world_mask, alpha, beta)

    @override
    def matvec(self, x, y, world_mask) -> None:
        if self._matvec_fn is not None:
            self._matvec_fn(x, y, world_mask)
        else:
            super().matvec(x, y, world_mask)
