"""SciPy special, FFT, signal, integration, and spatial proxy operations."""

from __future__ import annotations

import ml_switcheroo_compiler.ops as _original_ops
from ml_switcheroo_compiler.core.tensor import Tensor

from zero_jax._proxy import _pure_special
from zero_jax._proxy._binder import BoundRegisteredOp, bind_op
from zero_jax._proxy._canonical import c_sub
from zero_jax._types import TensorOrScalar


def erfc(x: TensorOrScalar) -> Tensor:
    """Compute complementary error function ``1 - erf(x)`` via canonical ``Sub`` and ``Erf``.

    Args:
        x: Input tensor or scalar.

    Returns:
        Tensor: Complementary error function tensor.
    """
    return c_sub(1.0, _original_ops.erf(x))


bessel_i0e = _pure_special.bessel_i0e
bessel_i1e = _pure_special.bessel_i1e
betainc = _pure_special.betainc
chebyshev_polynomial_t = _original_ops.chebyshev_polynomial_t
chebyshev_polynomial_u = _original_ops.chebyshev_polynomial_u
convolve = _original_ops.convolve
convolve2d = _original_ops.convolve2d
correlate = _original_ops.correlate
digamma = _pure_special.digamma
erf = _original_ops.erf
erf_inv = _pure_special.erf_inv
erfinv = _pure_special.erfinv
fftconvolve = _original_ops.fftconvolve
fftn = _original_ops.fftn
fftshift = _original_ops.fftshift
hermite_polynomial_h = _original_ops.hermite_polynomial_h
hermite_polynomial_he = _original_ops.hermite_polynomial_he
hfft = _original_ops.hfft
ifft = _original_ops.ifft
ifft2 = _original_ops.ifft2
ifftn = _original_ops.ifftn
ifftshift = _original_ops.ifftshift
igamma = _pure_special.igamma
igammac = _pure_special.igammac
irfft2 = _original_ops.irfft2
irfftn = _original_ops.irfftn
istft = _original_ops.istft
laguerre_polynomial_l = _original_ops.laguerre_polynomial_l
legendre_polynomial_p = _original_ops.legendre_polynomial_p
lgamma = _pure_special.lgamma
logit = _original_ops.logit
logsumexp = _original_ops.logsumexp
map_coordinates = _original_ops.map_coordinates
modified_bessel_i0 = _pure_special.modified_bessel_i0
modified_bessel_i1 = _pure_special.modified_bessel_i1
modified_bessel_k0 = _original_ops.modified_bessel_k0
modified_bessel_k1 = _original_ops.modified_bessel_k1
ndtri = _pure_special.ndtri
polygamma = _pure_special.polygamma
rfft2 = _original_ops.rfft2
rfftfreq = _original_ops.rfftfreq
rfftn = _original_ops.rfftn
shifted_chebyshev_polynomial_t = _original_ops.shifted_chebyshev_polynomial_t
shifted_chebyshev_polynomial_u = _original_ops.shifted_chebyshev_polynomial_u
shifted_chebyshev_polynomial_v = _original_ops.shifted_chebyshev_polynomial_v
shifted_chebyshev_polynomial_w = _original_ops.shifted_chebyshev_polynomial_w
stft = _original_ops.stft
welch = _original_ops.welch
xlog1py = _original_ops.xlog1py
xlogy = _original_ops.xlogy
zeta = _pure_special.zeta

bessel_jn = _pure_special.bessel_jn
fft: BoundRegisteredOp = bind_op("Fft")
fft2: BoundRegisteredOp = bind_op("Fft2")
fftfreq: BoundRegisteredOp = bind_op("Fftfreq")
igamma_grad_a: BoundRegisteredOp = bind_op("IgammaGradA")
ihfft: BoundRegisteredOp = bind_op("Ihfft")
irfft: BoundRegisteredOp = bind_op("Irfft")
rfft: BoundRegisteredOp = bind_op("Rfft")
spence = _pure_special.spence

__all__ = [
    "bessel_i0e",
    "bessel_i1e",
    "bessel_jn",
    "betainc",
    "chebyshev_polynomial_t",
    "chebyshev_polynomial_u",
    "convolve",
    "convolve2d",
    "correlate",
    "digamma",
    "erf",
    "erf_inv",
    "erfc",
    "erfinv",
    "fft",
    "fft2",
    "fftconvolve",
    "fftfreq",
    "fftn",
    "fftshift",
    "hermite_polynomial_h",
    "hermite_polynomial_he",
    "hfft",
    "ifft",
    "ifft2",
    "ifftn",
    "ifftshift",
    "igamma",
    "igamma_grad_a",
    "igammac",
    "ihfft",
    "irfft",
    "irfft2",
    "irfftn",
    "istft",
    "laguerre_polynomial_l",
    "legendre_polynomial_p",
    "lgamma",
    "logit",
    "logsumexp",
    "map_coordinates",
    "modified_bessel_i0",
    "modified_bessel_i1",
    "modified_bessel_k0",
    "modified_bessel_k1",
    "ndtri",
    "polygamma",
    "rfft",
    "rfft2",
    "rfftfreq",
    "rfftn",
    "shifted_chebyshev_polynomial_t",
    "shifted_chebyshev_polynomial_u",
    "shifted_chebyshev_polynomial_v",
    "shifted_chebyshev_polynomial_w",
    "spence",
    "stft",
    "welch",
    "xlog1py",
    "xlogy",
    "zeta",
]
