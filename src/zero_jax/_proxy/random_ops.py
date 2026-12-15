"""Random number generation and probability distribution proxy operations."""

from __future__ import annotations

from zero_jax._proxy import _pure_random
from zero_jax._proxy._binder import BoundRegisteredOp, bind_op

ball: BoundRegisteredOp = bind_op("Ball")
bernoulli = _pure_random.bernoulli
beta: BoundRegisteredOp = bind_op("Beta")
binomial: BoundRegisteredOp = bind_op("Binomial")
bits: BoundRegisteredOp = bind_op("Bits")
cauchy: BoundRegisteredOp = bind_op("Cauchy")
chisquare: BoundRegisteredOp = bind_op("Chisquare")
clone: BoundRegisteredOp = bind_op("Clone")
dirichlet: BoundRegisteredOp = bind_op("Dirichlet")
double_sided_maxwell: BoundRegisteredOp = bind_op("DoubleSidedMaxwell")
exponential: BoundRegisteredOp = bind_op("Exponential")
f: BoundRegisteredOp = bind_op("F")
gamma: BoundRegisteredOp = bind_op("Gamma")
generalized_normal: BoundRegisteredOp = bind_op("GeneralizedNormal")
geometric: BoundRegisteredOp = bind_op("Geometric")
gumbel: BoundRegisteredOp = bind_op("Gumbel")
key: BoundRegisteredOp = bind_op("Key")
key_data: BoundRegisteredOp = bind_op("KeyData")
key_impl: BoundRegisteredOp = bind_op("KeyImpl")
laplace: BoundRegisteredOp = bind_op("Laplace")
loggamma: BoundRegisteredOp = bind_op("Loggamma")
lognormal: BoundRegisteredOp = bind_op("Lognormal")
maxwell: BoundRegisteredOp = bind_op("Maxwell")
multivariate_normal: BoundRegisteredOp = bind_op("MultivariateNormal")
orthogonal: BoundRegisteredOp = bind_op("Orthogonal")
pareto: BoundRegisteredOp = bind_op("Pareto")
poisson: BoundRegisteredOp = bind_op("Poisson")
random_gamma_grad: BoundRegisteredOp = bind_op("RandomGammaGrad")
rayleigh: BoundRegisteredOp = bind_op("Rayleigh")
t: BoundRegisteredOp = bind_op("T")
triangular: BoundRegisteredOp = bind_op("Triangular")
wald: BoundRegisteredOp = bind_op("Wald")
weibull_min: BoundRegisteredOp = bind_op("WeibullMin")
wrap_key_data: BoundRegisteredOp = bind_op("WrapKeyData")

__all__ = [
    "ball",
    "bernoulli",
    "beta",
    "binomial",
    "bits",
    "cauchy",
    "chisquare",
    "clone",
    "dirichlet",
    "double_sided_maxwell",
    "exponential",
    "f",
    "gamma",
    "generalized_normal",
    "geometric",
    "gumbel",
    "key",
    "key_data",
    "key_impl",
    "laplace",
    "loggamma",
    "lognormal",
    "maxwell",
    "multivariate_normal",
    "orthogonal",
    "pareto",
    "poisson",
    "random_gamma_grad",
    "rayleigh",
    "t",
    "triangular",
    "wald",
    "weibull_min",
    "wrap_key_data",
]
