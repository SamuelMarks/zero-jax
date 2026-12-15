"""Linear algebra decompositions and matrix solver proxy operations."""

from __future__ import annotations

import ml_switcheroo_compiler.ops as _original_ops
from ml_switcheroo_compiler.core.tensor import Tensor

from zero_jax._proxy import _pure_linalg
from zero_jax._proxy._binder import (
    BoundRegisteredOp,
    Tuple2BoundRegisteredOp,
    Tuple3BoundRegisteredOp,
    VariadicTupleBoundRegisteredOp,
    bind_op,
    bind_tuple2_op,
    bind_tuple3_op,
    bind_tuple_op,
)
from zero_jax._proxy._canonical import c_matmul, c_swapaxes
from zero_jax._types import TensorOrScalar


def matrix_transpose(x: TensorOrScalar) -> Tensor:
    """Transpose the last two dimensions of a matrix or stack of matrices via canonical ``Transpose``.

    Args:
        x: Input matrix or tensor of rank >= 2.

    Returns:
        Tensor: Matrix-transposed tensor.
    """
    xt = x if isinstance(x, Tensor) else _original_ops.array(x)
    return c_swapaxes(xt, -1, -2)


cholesky_solve = _original_ops.cholesky_solve
corrcoef = _original_ops.corrcoef
cov = _original_ops.cov
cross = _pure_linalg.cross
dot = _original_ops.dot
dot_general = _original_ops.dot_general
eigh_tridiagonal = _original_ops.eigh_tridiagonal
einsum = _original_ops.einsum
expm = _pure_linalg.expm
inner = _original_ops.inner
lstsq = _pure_linalg.lstsq
lu = _pure_linalg.lu
lu_matrix_inverse = _original_ops.lu_matrix_inverse
lu_reconstruct = _original_ops.lu_reconstruct
lu_solve = _original_ops.lu_solve
matmul = c_matmul
matrix_norm = _pure_linalg.matrix_norm
matrix_rank = _original_ops.matrix_rank
multi_dot = _original_ops.multi_dot
norm = _original_ops.norm
outer = _original_ops.outer
polar = _pure_linalg.polar
sqrtm = _original_ops.sqrtm
svdvals = _original_ops.svdvals
tensordot = _original_ops.tensordot
tensorinv = _original_ops.tensorinv
tensorsolve = _original_ops.tensorsolve
trace = _original_ops.trace
triangular_solve = _original_ops.triangular_solve
tridiagonal_solve = _original_ops.tridiagonal_solve
vdot = _original_ops.vdot
vecdot = _original_ops.vecdot
vector_norm = _original_ops.vector_norm

block_diag: BoundRegisteredOp = bind_op("BlockDiag")
cholesky: BoundRegisteredOp = bind_op("Cholesky")
det: BoundRegisteredOp = bind_op("Det")
eig: Tuple2BoundRegisteredOp = bind_tuple2_op("Eig")
eigh: Tuple2BoundRegisteredOp = bind_tuple2_op("Eigh")
eigvals: BoundRegisteredOp = bind_op("Eigvals")
eigvalsh: BoundRegisteredOp = bind_op("Eigvalsh")
hessenberg = _pure_linalg.hessenberg
householder_product: BoundRegisteredOp = bind_op("HouseholderProduct")
inv: BoundRegisteredOp = bind_op("Inv")
lu_factor = _pure_linalg.lu_factor
lu_pivots_to_permutation: BoundRegisteredOp = bind_op("LuPivotsToPermutation")
matrix_power: BoundRegisteredOp = bind_op("MatrixPower")
pinv: BoundRegisteredOp = bind_op("Pinv")
qdwh: VariadicTupleBoundRegisteredOp = bind_tuple_op("Qdwh")
qr: VariadicTupleBoundRegisteredOp = bind_tuple_op("Qr")
schur = _pure_linalg.schur
slogdet: Tuple2BoundRegisteredOp = bind_tuple2_op("Slogdet")
solve: BoundRegisteredOp = bind_op("Solve")
svd: VariadicTupleBoundRegisteredOp = bind_tuple_op("Svd")
tridiagonal: Tuple3BoundRegisteredOp = bind_tuple3_op("Tridiagonal")

__all__ = [
    "block_diag",
    "cholesky",
    "cholesky_solve",
    "corrcoef",
    "cov",
    "cross",
    "det",
    "dot",
    "dot_general",
    "eig",
    "eigh",
    "eigh_tridiagonal",
    "eigvals",
    "eigvalsh",
    "einsum",
    "expm",
    "hessenberg",
    "householder_product",
    "inner",
    "inv",
    "lstsq",
    "lu",
    "lu_factor",
    "lu_matrix_inverse",
    "lu_pivots_to_permutation",
    "lu_reconstruct",
    "lu_solve",
    "matmul",
    "matrix_norm",
    "matrix_power",
    "matrix_rank",
    "matrix_transpose",
    "multi_dot",
    "norm",
    "outer",
    "pinv",
    "polar",
    "qdwh",
    "qr",
    "schur",
    "slogdet",
    "solve",
    "sqrtm",
    "svd",
    "svdvals",
    "tensordot",
    "tensorinv",
    "tensorsolve",
    "trace",
    "triangular_solve",
    "tridiagonal",
    "tridiagonal_solve",
    "vdot",
    "vecdot",
    "vector_norm",
]
