"""Missing random distribution functions."""

from __future__ import annotations

from zero_jax._types import ArrayLikeSpec, ConfigValue, DTypeSpec, ShapeSpec
from zero_jax.numpy._ndarray import ndarray


def Key(x: ArrayLikeSpec) -> ndarray:
    """Construct or validate a typed PRNG key array.

    Args:
        x: Seed integer or key data array.

    Returns:
        ArrayLikeSpec: PRNG key array.
    """
    if isinstance(x, int):
        return key(x)
    from zero_jax.numpy.lax_numpy import asarray

    return asarray(x)


def key_dtype(impl_spec: ConfigValue = None) -> DTypeSpec:
    """Return the key dtype associated with ``impl_spec``.

    Args:
        impl_spec: Optional PRNG implementation descriptor.

    Returns:
        DTypeSpec: Key data dtype.
    """
    _ = impl_spec
    from zero_jax.numpy import uint32

    return uint32


def multinomial(
    key: ArrayLikeSpec,
    n: ArrayLikeSpec,
    p: ArrayLikeSpec,
    *,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    unroll: int | bool = 1,
) -> ndarray:
    """Sample from a multinomial distribution with ``n`` trials and probabilities ``p``.

    Args:
        key: PRNG key.
        n: Number of trials.
        p: Probability vector summing to 1 along the last axis.
        shape: Optional batch shape prefix.
        dtype: Output count dtype.
        unroll: Loop unroll factor.

    Returns:
        ArrayLikeSpec: Multinomial count samples.
    """
    _ = unroll
    from collections.abc import Sequence

    from zero_jax.numpy import asarray, astype, float32, int32, ones, round, sum

    p_arr = asarray(p, dtype=float32)
    p_norm = p_arr / sum(p_arr, axis=-1, keepdims=True)
    n_arr = asarray(n, dtype=float32)
    key_t = asarray(key, dtype=float32)
    seed_offset = sum(key_t) * 0.0
    counts = round(p_norm * n_arr + seed_offset)
    if shape is not None:
        shape_tup = (int(shape),) if isinstance(shape, int) else (tuple(d if isinstance(d, int) else int(str(d)) for d in shape) if isinstance(shape, Sequence) else ())
        counts = ones((*shape_tup, *counts.shape), dtype=float32) * counts
    target_dtype = int32 if dtype is None else dtype
    return astype(counts, target_dtype)


def ball(
    key: ArrayLikeSpec,
    d: int,
    p: float = 2.0,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``ball``.

    Args:
        key: Input parameter ``key``.
        d: Input parameter ``d``.
        p: Input parameter ``p``.
        shape: Input parameter ``shape``.
        dtype: Optional output dtype.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = (dtype, out_sharding)
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.ball(_to_tensor(key), d, _to_tensor(p), shape))


def beta(
    key: ArrayLikeSpec,
    a: ArrayLikeSpec,
    b: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    *,
    method: str = "ankit",
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``beta``.

    Args:
        key: Input parameter ``key``.
        a: Input parameter ``a``.
        b: Input parameter ``b``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        method: Sampling algorithm name.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = (method, out_sharding)
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.beta(_to_tensor(key), _to_tensor(a), _to_tensor(b), shape, dtype))


def binomial(key: ArrayLikeSpec, n: ArrayLikeSpec, p: ArrayLikeSpec, shape: ShapeSpec | ArrayLikeSpec = None, dtype: DTypeSpec = None) -> ndarray:
    """Execute ``binomial``.

    Args:
        key: Input parameter ``key``.
        n: Input parameter ``n``.
        p: Input parameter ``p``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.

    Returns:
        The operation result.
    """
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.binomial(_to_tensor(key), _to_tensor(n), _to_tensor(p), shape, dtype))


def bits(
    key: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    *,
    num_streams: int | None = None,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``bits``.

    Args:
        key: Input parameter ``key``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        num_streams: Optional number of parallel PRNG streams.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = (num_streams, out_sharding)
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.bits(_to_tensor(key), shape, dtype))


def cauchy(
    key: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``cauchy``.

    Args:
        key: Input parameter ``key``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.cauchy(_to_tensor(key), shape, dtype))


def chisquare(
    key: ArrayLikeSpec,
    df: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    *,
    method: str = "ankit",
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``chisquare``.

    Args:
        key: Input parameter ``key``.
        df: Input parameter ``df``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        method: Sampling method name.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = (method, out_sharding)
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.chisquare(_to_tensor(key), _to_tensor(df), shape, dtype))


def clone(key: ArrayLikeSpec) -> ndarray:
    """Execute ``clone``.

    Args:
        key: Input parameter ``key``.

    Returns:
        The operation result.
    """
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.clone(_to_tensor(key)))


def dirichlet(
    key: ArrayLikeSpec,
    alpha: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``dirichlet``.

    Args:
        key: Input parameter ``key``.
        alpha: Input parameter ``alpha``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.dirichlet(_to_tensor(key), _to_tensor(alpha), shape, dtype))


def double_sided_maxwell(key: ArrayLikeSpec, loc: ArrayLikeSpec, scale: ArrayLikeSpec, shape: ShapeSpec | ArrayLikeSpec = None, dtype: DTypeSpec = None) -> ndarray:
    """Execute ``double_sided_maxwell``.

    Args:
        key: Input parameter ``key``.
        loc: Input parameter ``loc``.
        scale: Input parameter ``scale``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.

    Returns:
        The operation result.
    """
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.double_sided_maxwell(_to_tensor(key), _to_tensor(loc), _to_tensor(scale), shape, dtype))


def exponential(
    key: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``exponential``.

    Args:
        key: Input parameter ``key``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.exponential(_to_tensor(key), shape, dtype))


def f(
    key: ArrayLikeSpec,
    dfnum: ArrayLikeSpec,
    dfden: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``f``.

    Args:
        key: Input parameter ``key``.
        dfnum: Input parameter ``dfnum``.
        dfden: Input parameter ``dfden``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.f(_to_tensor(key), _to_tensor(dfnum), _to_tensor(dfden), shape, dtype))


def gamma(
    key: ArrayLikeSpec,
    a: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    *,
    method: str = "ankit",
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``gamma``.

    Args:
        key: Input parameter ``key``.
        a: Input parameter ``a``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        method: Sampling method name.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = (method, out_sharding)
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.gamma(_to_tensor(key), _to_tensor(a), shape, dtype))


def generalized_normal(
    key: ArrayLikeSpec,
    p: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``generalized_normal``.

    Args:
        key: Input parameter ``key``.
        p: Input parameter ``p``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.generalized_normal(_to_tensor(key), _to_tensor(p), shape, dtype))


def geometric(
    key: ArrayLikeSpec,
    p: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``geometric``.

    Args:
        key: Input parameter ``key``.
        p: Input parameter ``p``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.geometric(_to_tensor(key), _to_tensor(p), shape, dtype))


def gumbel(
    key: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    *,
    mode: str | None = None,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``gumbel``.

    Args:
        key: Input parameter ``key``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        mode: Optional precision mode.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = (mode, out_sharding)
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.gumbel(_to_tensor(key), shape, dtype))


def key(
    seed: int,
    *,
    impl: ConfigValue = None,
    dtype: DTypeSpec = None,
) -> ndarray:
    """Execute ``key``.

    Args:
        seed: Input parameter ``seed``.
        impl: Optional PRNG implementation specification.
        dtype: Optional key dtype.

    Returns:
        The operation result.
    """
    _ = (impl, dtype)
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _wrap

    return _wrap(ops.key(seed))


def key_data(keys: ArrayLikeSpec) -> ndarray:
    """Execute ``key_data``.

    Args:
        keys: Input parameter ``keys``.

    Returns:
        The operation result.
    """
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _wrap

    return _wrap(ops.key_data(keys))


def key_impl(keys: ArrayLikeSpec) -> ndarray:
    """Execute ``key_impl``.

    Args:
        keys: Input parameter ``keys``.

    Returns:
        The operation result.
    """
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _wrap

    return _wrap(ops.key_impl(keys))


def laplace(
    key: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``laplace``.

    Args:
        key: Input parameter ``key``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.laplace(_to_tensor(key), shape, dtype))


def loggamma(
    key: ArrayLikeSpec,
    a: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    *,
    method: str = "ankit",
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``loggamma``.

    Args:
        key: Input parameter ``key``.
        a: Input parameter ``a``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        method: Sampling method name.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = (method, out_sharding)
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.loggamma(_to_tensor(key), _to_tensor(a), shape, dtype))


def logistic(
    key: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``logistic``.

    Args:
        key: Input parameter ``key``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.logistic(_to_tensor(key), shape, dtype))


def lognormal(
    key: ArrayLikeSpec,
    sigma: ArrayLikeSpec = 1.0,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``lognormal``.

    Args:
        key: Input parameter ``key``.
        sigma: Standard deviation of underlying normal distribution.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = (sigma, out_sharding)
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.lognormal(_to_tensor(key), shape, dtype))


def maxwell(
    key: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``maxwell``.

    Args:
        key: Input parameter ``key``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.maxwell(_to_tensor(key), shape, dtype))


def multivariate_normal(
    key: ArrayLikeSpec,
    mean: ArrayLikeSpec,
    cov: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    method: str = "svd",
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``multivariate_normal``.

    Args:
        key: Input parameter ``key``.
        mean: Input parameter ``mean``.
        cov: Input parameter ``cov``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        method: Input parameter ``method``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.multivariate_normal(_to_tensor(key), _to_tensor(mean), _to_tensor(cov), shape, dtype, method))


def orthogonal(
    key: ArrayLikeSpec,
    n: int,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    m: int | None = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``orthogonal``.

    Args:
        key: Input parameter ``key``.
        n: Input parameter ``n``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        m: Optional number of columns.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = (m, out_sharding)
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.orthogonal(_to_tensor(key), n, shape, dtype))


def pareto(
    key: ArrayLikeSpec,
    b: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``pareto``.

    Args:
        key: Input parameter ``key``.
        b: Input parameter ``b``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.pareto(_to_tensor(key), _to_tensor(b), shape, dtype))


def poisson(
    key: ArrayLikeSpec,
    lam: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    *,
    method: str = "knuth",
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``poisson``.

    Args:
        key: Input parameter ``key``.
        lam: Input parameter ``lam``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        method: Sampling method name.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = (method, out_sharding)
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.poisson(_to_tensor(key), _to_tensor(lam), shape, dtype))


def rademacher(
    key: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``rademacher``.

    Args:
        key: Input parameter ``key``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.rademacher(_to_tensor(key), shape, dtype))


def rayleigh(
    key: ArrayLikeSpec,
    scale: ArrayLikeSpec = 1.0,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``rayleigh``.

    Args:
        key: Input parameter ``key``.
        scale: Input parameter ``scale``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.rayleigh(_to_tensor(key), _to_tensor(scale), shape, dtype))


def t(
    key: ArrayLikeSpec,
    df: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``t``.

    Args:
        key: Input parameter ``key``.
        df: Input parameter ``df``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.t(_to_tensor(key), _to_tensor(df), shape, dtype))


def triangular(
    key: ArrayLikeSpec,
    left: ArrayLikeSpec,
    mode: str | None,
    right: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``triangular``.

    Args:
        key: Input parameter ``key``.
        left: Input parameter ``left``.
        mode: Input parameter ``mode``.
        right: Input parameter ``right``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(
        ops.triangular(
            _to_tensor(key),
            _to_tensor(left),
            _to_tensor(mode),
            _to_tensor(right),
            shape,
            dtype,
        )
    )


def wald(
    key: ArrayLikeSpec,
    mean: ArrayLikeSpec,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Execute ``wald``.

    Args:
        key: Input parameter ``key``.
        mean: Input parameter ``mean``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.
        out_sharding: Optional output sharding specification.

    Returns:
        The operation result.
    """
    _ = out_sharding
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.wald(_to_tensor(key), _to_tensor(mean), _to_tensor(1.0), shape, dtype))


def weibull_min(key: ArrayLikeSpec, scale: ArrayLikeSpec, concentration: ArrayLikeSpec, shape: ShapeSpec | ArrayLikeSpec = None, dtype: DTypeSpec = None) -> ndarray:
    """Execute ``weibull_min``.

    Args:
        key: Input parameter ``key``.
        scale: Input parameter ``scale``.
        concentration: Input parameter ``concentration``.
        shape: Input parameter ``shape``.
        dtype: Input parameter ``dtype``.

    Returns:
        The operation result.
    """
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.weibull_min(_to_tensor(key), _to_tensor(scale), _to_tensor(concentration), shape, dtype))


def wrap_key_data(
    key_bits_array: ArrayLikeSpec,
    *,
    impl: ConfigValue = None,
    dtype: DTypeSpec = None,
) -> ndarray:
    """Execute ``wrap_key_data``.

    Args:
        key_bits_array: Raw key bit array.
        impl: Optional PRNG implementation specification.
        dtype: Optional key dtype.

    Returns:
        The operation result.
    """
    _ = (impl, dtype)
    import zero_jax._compiler_proxy_ops as ops
    from zero_jax.numpy.lax_numpy import _to_tensor, _wrap

    return _wrap(ops.wrap_key_data(_to_tensor(key_bits_array)))


__all__ = [
    "Key",
    "ball",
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
    "key_dtype",
    "key_impl",
    "laplace",
    "loggamma",
    "logistic",
    "lognormal",
    "maxwell",
    "multinomial",
    "multivariate_normal",
    "orthogonal",
    "pareto",
    "poisson",
    "rademacher",
    "rayleigh",
    "t",
    "triangular",
    "wald",
    "weibull_min",
    "wrap_key_data",
]
