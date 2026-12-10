"""Linear algebra decompositions and matrix solver proxy operations."""

from __future__ import annotations

import ml_switcheroo_compiler.ops as _original_ops

from zero_jax._proxy._binder import BoundRegisteredOp, bind_op

cholesky_solve = _original_ops.cholesky_solve
corrcoef = _original_ops.corrcoef
cov = _original_ops.cov
cross = _original_ops.cross
dot = _original_ops.dot
dot_general = _original_ops.dot_general
eigh_tridiagonal = _original_ops.eigh_tridiagonal
einsum = _original_ops.einsum
expm = _original_ops.expm
inner = _original_ops.inner
lstsq = _original_ops.lstsq
lu = _original_ops.lu
lu_matrix_inverse = _original_ops.lu_matrix_inverse
lu_reconstruct = _original_ops.lu_reconstruct
lu_solve = _original_ops.lu_solve
matmul = _original_ops.matmul
matrix_norm = _original_ops.matrix_norm
matrix_rank = _original_ops.matrix_rank
matrix_transpose = _original_ops.matrix_transpose
multi_dot = _original_ops.multi_dot
norm = _original_ops.norm
outer = _original_ops.outer
polar = _original_ops.polar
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
eig: BoundRegisteredOp = bind_op("Eig")
eigh: BoundRegisteredOp = bind_op("Eigh")
eigvals: BoundRegisteredOp = bind_op("Eigvals")
eigvalsh: BoundRegisteredOp = bind_op("Eigvalsh")
hessenberg: BoundRegisteredOp = bind_op("Hessenberg")
householder_product: BoundRegisteredOp = bind_op("HouseholderProduct")
inv: BoundRegisteredOp = bind_op("Inv")
lu_factor: BoundRegisteredOp = bind_op("LuFactor")
lu_pivots_to_permutation: BoundRegisteredOp = bind_op("LuPivotsToPermutation")
matrix_power: BoundRegisteredOp = bind_op("MatrixPower")
pinv: BoundRegisteredOp = bind_op("Pinv")
qdwh: BoundRegisteredOp = bind_op("Qdwh")
qr: BoundRegisteredOp = bind_op("Qr")
schur: BoundRegisteredOp = bind_op("Schur")
slogdet: BoundRegisteredOp = bind_op("Slogdet")
solve: BoundRegisteredOp = bind_op("Solve")
svd: BoundRegisteredOp = bind_op("Svd")
tridiagonal: BoundRegisteredOp = bind_op("Tridiagonal")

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
