# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
KAMINO: Projection of batched vectors onto the range of a diagonal block with shifted redundant rows
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import warp as wp

from .factorize._array_ptr import get_float32_array_offset_ptr

###
# Module interface
###

__all__ = ["RedundantRowProjection"]

###
# Module configs
###

wp.set_module_options({"enable_backward": False})

###
# Constants
###

_TILE = 32
"""Tile size of the triangular solves of the null basis."""

_COLUMNS = 16
"""Number of null basis columns solved together."""

_BLOCK_DIM = 128
"""Number of threads per world of the triangular solves of the null basis."""

###
# Functions
###


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncthreads();
#endif
""")
def _sync_threads(): ...


@cache
def _make_triangular_solves():
    """Create the in-place tiled solves with a lower Cholesky factor and its transpose."""
    tile = _TILE
    columns = _COLUMNS

    @wp.func
    def forward(L_i: wp.array2d[wp.float32], X_i: wp.array2d[wp.float32], n: wp.int32, tid: wp.int32):
        """Solve ``L Y = X`` in place."""
        threads = wp.block_dim()
        padded = ((n + tile - 1) // tile) * tile
        for i in range(0, padded, tile):
            rhs = wp.tile_load(X_i, shape=(tile, columns), offset=(i, 0))
            L_diag = wp.tile_load(L_i, shape=(tile, tile), offset=(i, i))

            # Pad the diagonal tile beyond the matrix dimension with the identity
            if i + tile > n:
                for k in range((tile * tile + threads - 1) // threads):
                    index = (tid + k * threads) % (tile * tile)
                    row = index // tile
                    col = index - row * tile
                    value = L_diag[row, col]
                    if i + row >= n or i + col >= n:
                        value = wp.where(row == col, wp.float32(1.0), wp.float32(0.0))
                    L_diag[row, col] = value

            for j in range(0, i, tile):
                L_block = wp.tile_load(L_i, shape=(tile, tile), offset=(i, j))
                X_block = wp.tile_load(X_i, shape=(tile, columns), offset=(j, 0))
                wp.tile_matmul(L_block, X_block, rhs, alpha=-1.0)
            wp.tile_lower_solve_inplace(L_diag, rhs)
            wp.tile_store(X_i, rhs, offset=(i, 0))

    @wp.func
    def backward(L_i: wp.array2d[wp.float32], X_i: wp.array2d[wp.float32], n: wp.int32, tid: wp.int32):
        """Solve ``L^T Y = X`` in place."""
        threads = wp.block_dim()
        padded = ((n + tile - 1) // tile) * tile
        for i in range(padded - tile, -1, -tile):
            rhs = wp.tile_load(X_i, shape=(tile, columns), offset=(i, 0))
            L_diag = wp.tile_load(L_i, shape=(tile, tile), offset=(i, i))

            # Pad the diagonal tile beyond the matrix dimension with the identity
            if i + tile > n:
                for k in range((tile * tile + threads - 1) // threads):
                    index = (tid + k * threads) % (tile * tile)
                    row = index // tile
                    col = index - row * tile
                    value = L_diag[row, col]
                    if i + row >= n or i + col >= n:
                        value = wp.where(row == col, wp.float32(1.0), wp.float32(0.0))
                    L_diag[row, col] = value

            for j in range(i + tile, padded, tile):
                L_block = wp.tile_load(L_i, shape=(tile, tile), offset=(j, i))
                X_block = wp.tile_load(X_i, shape=(tile, columns), offset=(j, 0))
                wp.tile_matmul(wp.tile_transpose(L_block), X_block, rhs, alpha=-1.0)
            wp.tile_upper_solve_inplace(wp.tile_transpose(L_diag), rhs)
            wp.tile_store(X_i, rhs, offset=(i, 0))

    return forward, backward


###
# Kernels
###


@wp.kernel
def _collect_shifted_columns(
    # Inputs:
    num_rows: wp.array[wp.int32],
    shifts: wp.array2d[wp.float32],
    # Outputs:
    column_rows: wp.array2d[wp.int32],
    num_columns: wp.array[wp.int32],
):
    """Collect the shifted rows of each block, up to the number of columns of the null basis."""
    wid = wp.tid()
    max_columns = column_rows.shape[1]
    m = wp.int32(0)
    for i in range(num_rows[wid]):
        if shifts[wid, i] != 0.0 and m < max_columns:
            column_rows[wid, m] = i
            m += 1
    num_columns[wid] = m


@cache
def _make_null_basis_kernel(permuted: bool):
    """
    Create the kernel solving for the null basis columns of each world with the Cholesky factor ``L`` of its
    shifted matrix, stored with the row stride ``ld`` and permuted by ``perm`` if ``permuted``.
    """
    tile = _TILE
    columns = _COLUMNS
    forward, backward = _make_triangular_solves()

    @wp.func
    def factor_row(inverse_perm: wp.array[wp.int32], vstart: wp.int32, row: wp.int32) -> wp.int32:
        if wp.static(permuted):
            return inverse_perm[vstart + row]
        return row

    @wp.kernel(module="unique", enable_backward=False)
    def _solve_null_basis_on_factor(
        # Inputs:
        dim: wp.array[wp.int32],
        vio: wp.array[wp.int32],
        row_offset: wp.array[wp.int32],
        num_rows: wp.array[wp.int32],
        ld: wp.array[wp.int32],
        inverse_perm: wp.array[wp.int32],
        L: wp.array2d[wp.float32],
        shifts: wp.array2d[wp.float32],
        column_rows: wp.array2d[wp.int32],
        num_columns: wp.array[wp.int32],
        # Scratch:
        X: wp.array3d[wp.float32],
        # Outputs:
        basis: wp.array3d[wp.float32],
    ):
        wid, tid = wp.tid()
        threads = wp.block_dim()
        n = dim[wid]
        m = num_columns[wid]
        if m == 0:
            return
        offset = row_offset[wid]
        rows = num_rows[wid]
        vstart = vio[wid]
        padded = ((n + tile - 1) // tile) * tile
        # NOTE: The rows beyond the dimension are out of bounds, and loaded as zeros by the triangular solves
        L_i = wp.array(ptr=get_float32_array_offset_ptr(L[wid], 0), shape=(n, ld[wid]), dtype=wp.float32)
        X_i = X[wid]

        # Solve for the columns by chunks, with the shift of each column's row as right-hand side
        for p in range((m + columns - 1) // columns):
            for k in range(tid, padded * columns, threads):
                h = k // columns
                X_i[h, k - h * columns] = 0.0
            _sync_threads()
            for c in range(tid, columns, threads):
                column = p * columns + c
                if column < m:
                    row = column_rows[wid, column]
                    X_i[factor_row(inverse_perm, vstart, offset + row), c] = shifts[wid, row]
            _sync_threads()
            forward(L_i, X_i, n, tid)
            backward(L_i, X_i, n, tid)
            _sync_threads()

            # Store the block rows of the solved columns
            for k in range(tid, rows * columns, threads):
                i = k // columns
                c = k - i * columns
                column = p * columns + c
                if column < m:
                    basis[wid, column, i] = X_i[factor_row(inverse_perm, vstart, offset + i), c]
            _sync_threads()

    return _solve_null_basis_on_factor


@wp.kernel
def _build_null_column_rhs(
    # Inputs:
    column: wp.int32,
    dim: wp.array[wp.int32],
    vio: wp.array[wp.int32],
    row_offset: wp.array[wp.int32],
    shifts: wp.array2d[wp.float32],
    column_rows: wp.array2d[wp.int32],
    num_columns: wp.array[wp.int32],
    # Outputs:
    rhs: wp.array[wp.float32],
):
    """Set the right-hand side of a null basis column to the shift of its row, and to zero elsewhere."""
    wid, tid = wp.tid()
    if tid >= dim[wid]:
        return
    value = wp.float32(0.0)
    if column < num_columns[wid]:
        row = column_rows[wid, column]
        if tid == row_offset[wid] + row:
            value = shifts[wid, row]
    rhs[vio[wid] + tid] = value


@wp.kernel
def _store_null_column(
    # Inputs:
    column: wp.int32,
    vio: wp.array[wp.int32],
    row_offset: wp.array[wp.int32],
    num_rows: wp.array[wp.int32],
    x: wp.array[wp.float32],
    # Outputs:
    basis: wp.array3d[wp.float32],
):
    """Store the block part of a solved null basis column."""
    wid, i = wp.tid()
    if i >= num_rows[wid]:
        return
    basis[wid, column, i] = x[vio[wid] + row_offset[wid] + i]


@wp.kernel
def _form_null_gram(
    # Inputs:
    vio: wp.array[wp.int32],
    row_offset: wp.array[wp.int32],
    num_rows: wp.array[wp.int32],
    num_columns: wp.array[wp.int32],
    basis: wp.array3d[wp.float32],
    source: wp.array[wp.float32],
    scale: wp.array[wp.float32],
    use_scale: wp.int32,
    # Outputs:
    gram: wp.array3d[wp.float64],
    coefficients: wp.array2d[wp.float64],
):
    """Form the Gram matrix ``N^T N`` of the null basis, and the products ``N^T b`` with the scaled source ``b``."""
    wid, a, b = wp.tid()
    m = num_columns[wid]
    if a >= m or b > a + 1:
        return
    start = vio[wid] + row_offset[wid]
    total = wp.float64(0.0)
    if b <= a:
        for i in range(num_rows[wid]):
            total += wp.float64(basis[wid, a, i]) * wp.float64(basis[wid, b, i])
        gram[wid, a, b] = total
    else:
        for i in range(num_rows[wid]):
            value = source[start + i]
            if use_scale != 0:
                value *= scale[start + i]
            total += wp.float64(basis[wid, a, i]) * wp.float64(value)
        coefficients[wid, a] = total


@wp.kernel
def _solve_null_gram(
    # Inputs:
    num_columns: wp.array[wp.int32],
    # Outputs:
    gram: wp.array3d[wp.float64],
    coefficients: wp.array2d[wp.float64],
):
    """Solve ``N^T N y = N^T b`` in-place, with a Cholesky factorization of the lower triangle of the Gram matrix."""
    wid = wp.tid()
    m = num_columns[wid]

    # Factorize the Gram matrix
    for j in range(m):
        d = gram[wid, j, j]
        for p in range(j):
            d -= gram[wid, j, p] * gram[wid, j, p]
        d = wp.sqrt(wp.max(d, wp.float64(1.0e-300)))
        gram[wid, j, j] = d
        for i in range(j + 1, m):
            t = gram[wid, i, j]
            for p in range(j):
                t -= gram[wid, i, p] * gram[wid, j, p]
            gram[wid, i, j] = t / d

    # Solve with the factor and its transpose
    for i in range(m):
        t = coefficients[wid, i]
        for p in range(i):
            t -= gram[wid, i, p] * coefficients[wid, p]
        coefficients[wid, i] = t / gram[wid, i, i]
    for ii in range(m):
        i = m - 1 - ii
        t = coefficients[wid, i]
        for p in range(i + 1, m):
            t -= gram[wid, p, i] * coefficients[wid, p]
        coefficients[wid, i] = t / gram[wid, i, i]


@wp.kernel
def _subtract_null_part(
    # Inputs:
    vio: wp.array[wp.int32],
    row_offset: wp.array[wp.int32],
    num_rows: wp.array[wp.int32],
    num_columns: wp.array[wp.int32],
    basis: wp.array3d[wp.float32],
    coefficients: wp.array2d[wp.float64],
    # Outputs:
    target: wp.array[wp.float32],
):
    """Subtract the null part ``N y`` from the block rows of the target."""
    wid, i = wp.tid()
    if i >= num_rows[wid]:
        return
    total = wp.float64(0.0)
    for c in range(num_columns[wid]):
        total += wp.float64(basis[wid, c, i]) * coefficients[wid, c]
    target[vio[wid] + row_offset[wid] + i] -= wp.float32(total)


###
# Interfaces
###


class RedundantRowProjection:
    """
    Removes the null part of the block rows of batched vectors, for matrices whose block has shifted redundant rows.

    With the shifts ``S`` of the redundant rows of a diagonal block ``A`` of a matrix ``D``, e.g. as stored
    by :class:`RedundantRowShift`, the columns ``n_c = (D + S)^-1 S e_c`` of the shifted rows ``c`` span the
    null space of ``A``, up to the redundancy tolerance. Each column equals ``e_c`` on its own row, minus the
    coefficients of that row in the span of the kept rows elsewhere, and is zero outside the block. A
    regularization of ``D + S`` only perturbs the columns. :meth:`project` subtracts the orthogonal projection
    ``N (N^T N)^-1 N^T b`` of the block part of a source ``b`` onto the columns ``N`` from a target.

    The columns are computed either from the Cholesky factor of ``D + S`` with :meth:`compute_basis_from_factor`,
    by tiled triangular solves of up to 16 columns at once with one thread block per world, or with
    :meth:`compute_basis_from_solve`, by one solve of ``D + S`` per column.

    Args:
        num_worlds: The number of worlds.
        max_rows: The largest number of rows of the block across worlds.
        max_columns: The largest number of shifted rows of the block, beyond which the shifted rows are ignored.
        max_dim: The largest dimension of the matrices.
        vector_size: The size of the batched vectors passed to the solve of :meth:`compute_basis_from_solve`.
        device: The device on which to allocate the scratch memory.
    """

    def __init__(
        self,
        num_worlds: int,
        max_rows: int,
        max_columns: int,
        max_dim: int,
        vector_size: int,
        device: wp.DeviceLike = None,
    ):
        self.num_worlds = num_worlds
        self.max_rows = max(max_rows, 1)
        self.max_columns = max(min(max_columns, max_rows), 1)
        self.max_dim = max_dim
        self._device = wp.get_device(device)

        # Allocate the null basis and its normal equations
        self._column_rows = wp.zeros((num_worlds, self.max_columns), dtype=wp.int32, device=device)
        self._num_columns = wp.zeros(num_worlds, dtype=wp.int32, device=device)
        self._basis = wp.zeros((num_worlds, self.max_columns, self.max_rows), dtype=wp.float32, device=device)
        self._gram = wp.zeros((num_worlds, self.max_columns, self.max_columns), dtype=wp.float64, device=device)
        self._coefficients = wp.zeros((num_worlds, self.max_columns), dtype=wp.float64, device=device)
        self._no_scale = wp.zeros(1, dtype=wp.float32, device=device)

        # Allocate the scratch of the basis computations
        padded = ((max(max_dim, 1) + _TILE - 1) // _TILE) * _TILE
        self._X = wp.zeros((num_worlds, padded, _COLUMNS), dtype=wp.float32, device=device)
        self._rhs = wp.zeros(vector_size, dtype=wp.float32, device=device)
        self._x = wp.zeros(vector_size, dtype=wp.float32, device=device)

    def _collect(self, num_rows: wp.array[wp.int32], shifts: wp.array2d[wp.float32]):
        wp.launch(
            _collect_shifted_columns,
            dim=self.num_worlds,
            inputs=[num_rows, shifts],
            outputs=[self._column_rows, self._num_columns],
            device=self._device,
        )

    def compute_basis_from_factor(
        self,
        dim: wp.array[wp.int32],
        vio: wp.array[wp.int32],
        row_offset: wp.array[wp.int32],
        num_rows: wp.array[wp.int32],
        shifts: wp.array2d[wp.float32],
        L: wp.array2d[wp.float32],
        ld: wp.array[wp.int32],
        inverse_perm: wp.array[wp.int32] | None = None,
    ):
        """
        Computes the null basis of the shifted rows from the Cholesky factors of the shifted matrices.

        Args:
            dim: The dimension of each matrix, of shape ``(num_worlds,)``.
            vio: The index offset of the rows of each matrix in ``inverse_perm``, of shape ``(num_worlds,)``.
            row_offset: The first row of the block in each matrix, of shape ``(num_worlds,)``.
            num_rows: The number of rows of the block in each matrix, of shape ``(num_worlds,)``.
            shifts: The diagonal shift of the rows of each block, of shape ``(num_worlds, max_rows)``.
            L: The lower Cholesky factors of the shifted matrices, one per row.
            ld: The row stride of each factor in ``L``, of shape ``(num_worlds,)``.
            inverse_perm: The row of the factors of each original row, if they factorize permuted matrices.
        """
        self._collect(num_rows, shifts)
        permuted = inverse_perm is not None

        # The permutation is not read by the unpermuted kernel
        wp.launch_tiled(
            _make_null_basis_kernel(permuted),
            dim=self.num_worlds,
            inputs=[
                dim,
                vio,
                row_offset,
                num_rows,
                ld,
                inverse_perm if permuted else dim,
                L,
                shifts,
                self._column_rows,
                self._num_columns,
                self._X,
            ],
            outputs=[self._basis],
            block_dim=_BLOCK_DIM,
            device=self._device,
        )

    def compute_basis_from_solve(
        self,
        dim: wp.array[wp.int32],
        vio: wp.array[wp.int32],
        row_offset: wp.array[wp.int32],
        num_rows: wp.array[wp.int32],
        shifts: wp.array2d[wp.float32],
        solve: Callable[[wp.array[wp.float32], wp.array[wp.float32]], None],
    ):
        """
        Computes the null basis of the shifted rows with one solve of the shifted matrices per column.

        Args:
            dim: The dimension of each matrix, of shape ``(num_worlds,)``.
            vio: The start of the rows of each world in the batched vectors, of shape ``(num_worlds,)``.
            row_offset: The first row of the block in each matrix, of shape ``(num_worlds,)``.
            num_rows: The number of rows of the block in each matrix, of shape ``(num_worlds,)``.
            shifts: The diagonal shift of the rows of each block, of shape ``(num_worlds, max_rows)``.
            solve: Solves the shifted matrices for a batched right-hand side, called as ``solve(rhs, x)``.
        """
        self._collect(num_rows, shifts)
        for column in range(self.max_columns):
            wp.launch(
                _build_null_column_rhs,
                dim=(self.num_worlds, self.max_dim),
                inputs=[column, dim, vio, row_offset, shifts, self._column_rows, self._num_columns],
                outputs=[self._rhs],
                device=self._device,
            )
            solve(self._rhs, self._x)
            wp.launch(
                _store_null_column,
                dim=(self.num_worlds, self.max_rows),
                inputs=[column, vio, row_offset, num_rows, self._x],
                outputs=[self._basis],
                device=self._device,
            )

    def project(
        self,
        vio: wp.array[wp.int32],
        row_offset: wp.array[wp.int32],
        num_rows: wp.array[wp.int32],
        source: wp.array[wp.float32],
        target: wp.array[wp.float32],
        scale: wp.array[wp.float32] | None = None,
    ):
        """
        Subtracts the null part of the source from the target, with the null basis of the last computation.

        Args:
            vio: The start of the rows of each world in the batched vectors, of shape ``(num_worlds,)``.
            row_offset: The first row of the block in each matrix, of shape ``(num_worlds,)``.
            num_rows: The number of rows of the block in each matrix, of shape ``(num_worlds,)``.
            source: The batched vector whose null part is removed.
            target: The batched vector from which the null part of the source is subtracted in-place.
                It may be the source itself.
            scale: The batched diagonal scaling of the source, or ``None`` for the identity.
        """
        wp.launch(
            _form_null_gram,
            dim=(self.num_worlds, self.max_columns, self.max_columns + 1),
            inputs=[
                vio,
                row_offset,
                num_rows,
                self._num_columns,
                self._basis,
                source,
                self._no_scale if scale is None else scale,
                int(scale is not None),
            ],
            outputs=[self._gram, self._coefficients],
            device=self._device,
        )
        wp.launch(
            _solve_null_gram,
            dim=self.num_worlds,
            inputs=[self._num_columns],
            outputs=[self._gram, self._coefficients],
            device=self._device,
        )
        wp.launch(
            _subtract_null_part,
            dim=(self.num_worlds, self.max_rows),
            inputs=[vio, row_offset, num_rows, self._num_columns, self._basis, self._coefficients],
            outputs=[target],
            device=self._device,
        )
