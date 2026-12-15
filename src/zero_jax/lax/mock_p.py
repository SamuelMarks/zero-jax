"""Primitive objects (`*_p`) for `jax.lax`."""

from __future__ import annotations

from zero_jax._types import PyTree, VariadicCallable
from zero_jax._types import as_variadic_callable as _v
from zero_jax.numpy._ndarray import ndarray


def _get_lax_dispatch_table() -> dict[str, VariadicCallable[PyTree]]:
    """Build an explicit dispatch table mapping primitive base names to ``zero_jax.lax`` functions.

    Returns:
        dict[str, VariadicCallable[PyTree]]: Mapping from primitive name to callable.
    """
    import zero_jax.lax as _lax

    return {
        "abs": _v(_lax.abs),
        "acos": _v(_lax.acos),
        "acosh": _v(_lax.acosh),
        "add": _v(_lax.add),
        "after_all": _v(_lax.after_all),
        "all_gather": _v(_lax.all_gather),
        "all_to_all": _v(_lax.all_to_all),
        "approx_top_k": _v(_lax.approx_max_k),
        "argmax": _v(_lax.argmax),
        "argmin": _v(_lax.argmin),
        "asin": _v(_lax.asin),
        "asinh": _v(_lax.asinh),
        "atan": _v(_lax.atan),
        "atan2": _v(_lax.atan2),
        "atanh": _v(_lax.atanh),
        "axis_index": _v(_lax.axis_index),
        "bessel_i0e": _v(_lax.bessel_i0e),
        "bessel_i1e": _v(_lax.bessel_i1e),
        "bitcast_convert_type": _v(_lax.bitcast_convert_type),
        "broadcast_in_dim": _v(_lax.broadcast_in_dim),
        "cbrt": _v(_lax.cbrt),
        "ceil": _v(_lax.ceil),
        "clamp": _v(_lax.clamp),
        "clz": _v(_lax.clz),
        "complex": _v(_lax.complex),
        "concatenate": _v(_lax.concatenate),
        "cond": _v(_lax.cond),
        "conj": _v(_lax.conj),
        "conv_general_dilated": _v(_lax.conv_general_dilated),
        "convert_element_type": _v(_lax.convert_element_type),
        "cos": _v(_lax.cos),
        "cosh": _v(_lax.cosh),
        "create_token": _v(_lax.create_token),
        "cumlogsumexp": _v(_lax.cumlogsumexp),
        "cummax": _v(_lax.cummax),
        "cummin": _v(_lax.cummin),
        "cumprod": _v(_lax.cumprod),
        "cumsum": _v(_lax.cumsum),
        "digamma": _v(_lax.digamma),
        "div": _v(_lax.div),
        "dot_general": _v(_lax.dot_general),
        "dynamic_slice": _v(_lax.dynamic_slice),
        "dynamic_update_slice": _v(_lax.dynamic_update_slice),
        "eq": _v(_lax.eq),
        "erf": _v(_lax.erf),
        "erf_inv": _v(_lax.erf_inv),
        "erfc": _v(_lax.erfc),
        "exp": _v(_lax.exp),
        "exp2": _v(_lax.exp2),
        "expm1": _v(_lax.expm1),
        "fft": _v(_lax.fft),
        "floor": _v(_lax.floor),
        "gather": _v(_lax.gather),
        "ge": _v(_lax.ge),
        "gt": _v(_lax.gt),
        "igamma": _v(_lax.igamma),
        "igamma_grad_a": _v(_lax.igamma_grad_a),
        "igammac": _v(_lax.igammac),
        "imag": _v(_lax.imag),
        "infeed": _v(_lax.infeed),
        "integer_pow": _v(_lax.integer_pow),
        "iota": _v(_lax.iota),
        "is_finite": _v(_lax.is_finite),
        "le": _v(_lax.le),
        "lgamma": _v(_lax.lgamma),
        "log": _v(_lax.log),
        "log1p": _v(_lax.log1p),
        "logistic": _v(_lax.logistic),
        "lt": _v(_lax.lt),
        "max": _v(_lax.max),
        "min": _v(_lax.min),
        "mul": _v(_lax.mul),
        "ne": _v(_lax.ne),
        "neg": _v(_lax.neg),
        "nextafter": _v(_lax.nextafter),
        "outfeed": _v(_lax.outfeed),
        "pad": _v(_lax.pad),
        "pmax": _v(_lax.pmax),
        "pmin": _v(_lax.pmin),
        "polygamma": _v(_lax.polygamma),
        "population_count": _v(_lax.population_count),
        "pow": _v(_lax.pow),
        "ppermute": _v(_lax.ppermute),
        "psum": _v(_lax.psum),
        "random_gamma_grad": _v(_lax.random_gamma_grad),
        "real": _v(_lax.real),
        "reduce": _v(_lax.reduce),
        "reduce_precision": _v(_lax.reduce_precision),
        "reduce_window": _v(_lax.reduce_window),
        "rem": _v(_lax.rem),
        "reshape": _v(_lax.reshape),
        "rev": _v(_lax.rev),
        "rng_bit_generator": _v(_lax.rng_bit_generator),
        "rng_uniform": _v(_lax.rng_uniform),
        "round": _v(_lax.round),
        "rsqrt": _v(_lax.rsqrt),
        "scan": _v(_lax.scan),
        "scatter": _v(_lax.scatter),
        "scatter_add": _v(_lax.scatter_add),
        "scatter_apply": _v(_lax.scatter_apply),
        "scatter_max": _v(_lax.scatter_max),
        "scatter_min": _v(_lax.scatter_min),
        "scatter_mul": _v(_lax.scatter_mul),
        "select": _v(_lax.select),
        "select_n": _v(_lax.select_n),
        "shift_left": _v(_lax.shift_left),
        "shift_right_arithmetic": _v(_lax.shift_right_arithmetic),
        "shift_right_logical": _v(_lax.shift_right_logical),
        "sign": _v(_lax.sign),
        "sin": _v(_lax.sin),
        "sinh": _v(_lax.sinh),
        "slice": _v(_lax.slice),
        "sort": _v(_lax.sort),
        "sqrt": _v(_lax.sqrt),
        "square": _v(_lax.square),
        "squeeze": _v(_lax.squeeze),
        "stop_gradient": _v(_lax.stop_gradient),
        "sub": _v(_lax.sub),
        "tan": _v(_lax.tan),
        "tanh": _v(_lax.tanh),
        "top_k": _v(_lax.top_k),
        "transpose": _v(_lax.transpose),
        "zeta": _v(_lax.zeta),
    }


class MockPrimitive:
    """Represents a bindable JAX primitive descriptor (`*_p`)."""

    def __init__(self, name: str) -> None:
        """Initialize a ``MockPrimitive`` with its canonical primitive name.

        Args:
            name: The primitive name (e.g. ``"add_p"`` or ``"sin_p"``).
        """
        self.name = name
        self.multiple_results = False

    def bind(self, *args: PyTree, **params: PyTree) -> PyTree:
        """Bind arguments to this primitive by dispatching to the corresponding ``zero_jax.lax`` operation.

        Args:
            *args: Positional tensor or scalar operands.
            **params: Primitive keyword parameters.

        Returns:
            ArrayLikeSpec: Result of the primitive evaluation.
        """
        op_name = self.name[:-2] if self.name.endswith("_p") else self.name
        dispatch = _get_lax_dispatch_table()
        if op_name in dispatch:
            return dispatch[op_name](*args, **params)
        return args[0] if args else None


abs_p = MockPrimitive("abs_p")
acos_p = MockPrimitive("acos_p")
acosh_p = MockPrimitive("acosh_p")
add_p = MockPrimitive("add_p")
after_all_p = MockPrimitive("after_all_p")
all_gather_p = MockPrimitive("all_gather_p")
all_to_all_p = MockPrimitive("all_to_all_p")
and_p = MockPrimitive("and_p")
approx_top_k_p = MockPrimitive("approx_top_k_p")
argmax_p = MockPrimitive("argmax_p")
argmin_p = MockPrimitive("argmin_p")
asin_p = MockPrimitive("asin_p")
asinh_p = MockPrimitive("asinh_p")
atan2_p = MockPrimitive("atan2_p")
atan_p = MockPrimitive("atan_p")
atanh_p = MockPrimitive("atanh_p")
axis_index_p = MockPrimitive("axis_index_p")
bessel_i0e_p = MockPrimitive("bessel_i0e_p")
bessel_i1e_p = MockPrimitive("bessel_i1e_p")
bitcast_convert_type_p = MockPrimitive("bitcast_convert_type_p")
broadcast_in_dim_p = MockPrimitive("broadcast_in_dim_p")
cbrt_p = MockPrimitive("cbrt_p")
ceil_p = MockPrimitive("ceil_p")
clamp_p = MockPrimitive("clamp_p")
clz_p = MockPrimitive("clz_p")
complex_p = MockPrimitive("complex_p")
concatenate_p = MockPrimitive("concatenate_p")
cond_p = MockPrimitive("cond_p")
conj_p = MockPrimitive("conj_p")
conv_general_dilated_p = MockPrimitive("conv_general_dilated_p")
convert_element_type_p = MockPrimitive("convert_element_type_p")
copy_p = MockPrimitive("copy_p")
cos_p = MockPrimitive("cos_p")
cosh_p = MockPrimitive("cosh_p")
create_token_p = MockPrimitive("create_token_p")
cumlogsumexp_p = MockPrimitive("cumlogsumexp_p")
cummax_p = MockPrimitive("cummax_p")
cummin_p = MockPrimitive("cummin_p")
cumprod_p = MockPrimitive("cumprod_p")
cumsum_p = MockPrimitive("cumsum_p")
device_put_p = MockPrimitive("device_put_p")
digamma_p = MockPrimitive("digamma_p")
div_p = MockPrimitive("div_p")
dot_general_p = MockPrimitive("dot_general_p")
dynamic_slice_p = MockPrimitive("dynamic_slice_p")
dynamic_update_slice_p = MockPrimitive("dynamic_update_slice_p")
eq_p = MockPrimitive("eq_p")
eq_to_p = MockPrimitive("eq_to_p")
erf_inv_p = MockPrimitive("erf_inv_p")
erf_p = MockPrimitive("erf_p")
erfc_p = MockPrimitive("erfc_p")
exp2_p = MockPrimitive("exp2_p")
exp_p = MockPrimitive("exp_p")
expm1_p = MockPrimitive("expm1_p")
fft_p = MockPrimitive("fft_p")
floor_p = MockPrimitive("floor_p")
gather_p = MockPrimitive("gather_p")
ge_p = MockPrimitive("ge_p")
gt_p = MockPrimitive("gt_p")
igamma_grad_a_p = MockPrimitive("igamma_grad_a_p")
igamma_p = MockPrimitive("igamma_p")
igammac_p = MockPrimitive("igammac_p")
imag_p = MockPrimitive("imag_p")
infeed_p = MockPrimitive("infeed_p")
integer_pow_p = MockPrimitive("integer_pow_p")
iota_p = MockPrimitive("iota_p")
is_finite_p = MockPrimitive("is_finite_p")
le_p = MockPrimitive("le_p")
lgamma_p = MockPrimitive("lgamma_p")
linear_solve_p = MockPrimitive("linear_solve_p")
log1p_p = MockPrimitive("log1p_p")
log_p = MockPrimitive("log_p")
logistic_p = MockPrimitive("logistic_p")
lt_p = MockPrimitive("lt_p")
max_p = MockPrimitive("max_p")
min_p = MockPrimitive("min_p")
mul_p = MockPrimitive("mul_p")
ne_p = MockPrimitive("ne_p")
neg_p = MockPrimitive("neg_p")
nextafter_p = MockPrimitive("nextafter_p")
not_p = MockPrimitive("not_p")
optimization_barrier_p = MockPrimitive("optimization_barrier_p")
or_p = MockPrimitive("or_p")
outfeed_p = MockPrimitive("outfeed_p")
pad_p = MockPrimitive("pad_p")
pmax_p = MockPrimitive("pmax_p")
pmin_p = MockPrimitive("pmin_p")
polygamma_p = MockPrimitive("polygamma_p")
population_count_p = MockPrimitive("population_count_p")
pow_p = MockPrimitive("pow_p")
ppermute_p = MockPrimitive("ppermute_p")
psum_p = MockPrimitive("psum_p")
random_gamma_grad_p = MockPrimitive("random_gamma_grad_p")
real_p = MockPrimitive("real_p")
reduce_and_p = MockPrimitive("reduce_and_p")
reduce_max_p = MockPrimitive("reduce_max_p")
reduce_min_p = MockPrimitive("reduce_min_p")
reduce_or_p = MockPrimitive("reduce_or_p")
reduce_p = MockPrimitive("reduce_p")
reduce_precision_p = MockPrimitive("reduce_precision_p")
reduce_prod_p = MockPrimitive("reduce_prod_p")
reduce_sum_p = MockPrimitive("reduce_sum_p")
reduce_window_max_p = MockPrimitive("reduce_window_max_p")
reduce_window_min_p = MockPrimitive("reduce_window_min_p")
reduce_window_p = MockPrimitive("reduce_window_p")
reduce_window_sum_p = MockPrimitive("reduce_window_sum_p")
reduce_xor_p = MockPrimitive("reduce_xor_p")
regularized_incomplete_beta_p = MockPrimitive("regularized_incomplete_beta_p")
rem_p = MockPrimitive("rem_p")
reshape_p = MockPrimitive("reshape_p")
rev_p = MockPrimitive("rev_p")
rng_bit_generator_p = MockPrimitive("rng_bit_generator_p")
rng_uniform_p = MockPrimitive("rng_uniform_p")
round_p = MockPrimitive("round_p")
rsqrt_p = MockPrimitive("rsqrt_p")
scan_p = MockPrimitive("scan_p")
scatter_add_p = MockPrimitive("scatter_add_p")
scatter_apply_p = MockPrimitive("scatter_apply_p")
scatter_max_p = MockPrimitive("scatter_max_p")
scatter_min_p = MockPrimitive("scatter_min_p")
scatter_mul_p = MockPrimitive("scatter_mul_p")
scatter_p = MockPrimitive("scatter_p")
select_n_p = MockPrimitive("select_n_p")
select_p = MockPrimitive("select_p")
shift_left_p = MockPrimitive("shift_left_p")
shift_right_arithmetic_p = MockPrimitive("shift_right_arithmetic_p")
shift_right_logical_p = MockPrimitive("shift_right_logical_p")
sign_p = MockPrimitive("sign_p")
sin_p = MockPrimitive("sin_p")
sinh_p = MockPrimitive("sinh_p")
slice_p = MockPrimitive("slice_p")
sort_p = MockPrimitive("sort_p")
split_p = MockPrimitive("split_p")
sqrt_p = MockPrimitive("sqrt_p")
square_p = MockPrimitive("square_p")
squeeze_p = MockPrimitive("squeeze_p")
stop_gradient_p = MockPrimitive("stop_gradient_p")
sub_p = MockPrimitive("sub_p")
tan_p = MockPrimitive("tan_p")
tanh_p = MockPrimitive("tanh_p")
top_k_p = MockPrimitive("top_k_p")
transpose_p = MockPrimitive("transpose_p")
while_p = MockPrimitive("while_p")
xor_p = MockPrimitive("xor_p")
zeta_p = MockPrimitive("zeta_p")

_primitives = [
    "abs_p",
    "acos_p",
    "acosh_p",
    "add_p",
    "after_all_p",
    "all_gather_p",
    "all_to_all_p",
    "and_p",
    "approx_top_k_p",
    "argmax_p",
    "argmin_p",
    "asin_p",
    "asinh_p",
    "atan2_p",
    "atan_p",
    "atanh_p",
    "axis_index_p",
    "bessel_i0e_p",
    "bessel_i1e_p",
    "bitcast_convert_type_p",
    "broadcast_in_dim_p",
    "cbrt_p",
    "ceil_p",
    "clamp_p",
    "clz_p",
    "complex_p",
    "concatenate_p",
    "cond_p",
    "conj_p",
    "conv_general_dilated_p",
    "convert_element_type_p",
    "copy_p",
    "cos_p",
    "cosh_p",
    "create_token_p",
    "cumlogsumexp_p",
    "cummax_p",
    "cummin_p",
    "cumprod_p",
    "cumsum_p",
    "device_put_p",
    "digamma_p",
    "div_p",
    "dot_general_p",
    "dynamic_slice_p",
    "dynamic_update_slice_p",
    "eq_p",
    "eq_to_p",
    "erf_inv_p",
    "erf_p",
    "erfc_p",
    "exp2_p",
    "exp_p",
    "expm1_p",
    "fft_p",
    "floor_p",
    "gather_p",
    "ge_p",
    "gt_p",
    "igamma_grad_a_p",
    "igamma_p",
    "igammac_p",
    "imag_p",
    "infeed_p",
    "integer_pow_p",
    "iota_p",
    "is_finite_p",
    "le_p",
    "lgamma_p",
    "linear_solve_p",
    "log1p_p",
    "log_p",
    "logistic_p",
    "lt_p",
    "max_p",
    "min_p",
    "mul_p",
    "ne_p",
    "neg_p",
    "nextafter_p",
    "not_p",
    "optimization_barrier_p",
    "or_p",
    "outfeed_p",
    "pad_p",
    "pmax_p",
    "pmin_p",
    "polygamma_p",
    "population_count_p",
    "pow_p",
    "ppermute_p",
    "psum_p",
    "random_gamma_grad_p",
    "real_p",
    "reduce_and_p",
    "reduce_max_p",
    "reduce_min_p",
    "reduce_or_p",
    "reduce_p",
    "reduce_precision_p",
    "reduce_prod_p",
    "reduce_sum_p",
    "reduce_window_max_p",
    "reduce_window_min_p",
    "reduce_window_p",
    "reduce_window_sum_p",
    "reduce_xor_p",
    "regularized_incomplete_beta_p",
    "rem_p",
    "reshape_p",
    "rev_p",
    "rng_bit_generator_p",
    "rng_uniform_p",
    "round_p",
    "rsqrt_p",
    "scan_p",
    "scatter_add_p",
    "scatter_apply_p",
    "scatter_max_p",
    "scatter_min_p",
    "scatter_mul_p",
    "scatter_p",
    "select_n_p",
    "select_p",
    "shift_left_p",
    "shift_right_arithmetic_p",
    "shift_right_logical_p",
    "sign_p",
    "sin_p",
    "sinh_p",
    "slice_p",
    "sort_p",
    "split_p",
    "sqrt_p",
    "square_p",
    "squeeze_p",
    "stop_gradient_p",
    "sub_p",
    "tan_p",
    "tanh_p",
    "top_k_p",
    "transpose_p",
    "while_p",
    "xor_p",
    "zeta_p",
]

__all__ = [
    "abs_p",
    "acos_p",
    "acosh_p",
    "add_p",
    "after_all_p",
    "all_gather_p",
    "all_to_all_p",
    "and_p",
    "approx_top_k_p",
    "argmax_p",
    "argmin_p",
    "asin_p",
    "asinh_p",
    "atan2_p",
    "atan_p",
    "atanh_p",
    "axis_index_p",
    "bessel_i0e_p",
    "bessel_i1e_p",
    "bitcast_convert_type_p",
    "broadcast_in_dim_p",
    "cbrt_p",
    "ceil_p",
    "clamp_p",
    "clz_p",
    "complex_p",
    "concatenate_p",
    "cond_p",
    "conj_p",
    "conv_general_dilated_p",
    "convert_element_type_p",
    "copy_p",
    "cos_p",
    "cosh_p",
    "create_token_p",
    "cumlogsumexp_p",
    "cummax_p",
    "cummin_p",
    "cumprod_p",
    "cumsum_p",
    "device_put_p",
    "digamma_p",
    "div_p",
    "dot_general_p",
    "dynamic_slice_p",
    "dynamic_update_slice_p",
    "eq_p",
    "eq_to_p",
    "erf_inv_p",
    "erf_p",
    "erfc_p",
    "exp2_p",
    "exp_p",
    "expm1_p",
    "fft_p",
    "floor_p",
    "gather_p",
    "ge_p",
    "gt_p",
    "igamma_grad_a_p",
    "igamma_p",
    "igammac_p",
    "imag_p",
    "infeed_p",
    "integer_pow_p",
    "iota_p",
    "is_finite_p",
    "le_p",
    "lgamma_p",
    "linear_solve_p",
    "log1p_p",
    "log_p",
    "logistic_p",
    "lt_p",
    "max_p",
    "min_p",
    "mul_p",
    "ne_p",
    "neg_p",
    "nextafter_p",
    "not_p",
    "optimization_barrier_p",
    "or_p",
    "outfeed_p",
    "pad_p",
    "pmax_p",
    "pmin_p",
    "polygamma_p",
    "population_count_p",
    "pow_p",
    "ppermute_p",
    "psum_p",
    "random_gamma_grad_p",
    "real_p",
    "reduce_and_p",
    "reduce_max_p",
    "reduce_min_p",
    "reduce_or_p",
    "reduce_p",
    "reduce_precision_p",
    "reduce_prod_p",
    "reduce_sum_p",
    "reduce_window_max_p",
    "reduce_window_min_p",
    "reduce_window_p",
    "reduce_window_sum_p",
    "reduce_xor_p",
    "regularized_incomplete_beta_p",
    "rem_p",
    "reshape_p",
    "rev_p",
    "rng_bit_generator_p",
    "rng_uniform_p",
    "round_p",
    "rsqrt_p",
    "scan_p",
    "scatter_add_p",
    "scatter_apply_p",
    "scatter_max_p",
    "scatter_min_p",
    "scatter_mul_p",
    "scatter_p",
    "select_n_p",
    "select_p",
    "shift_left_p",
    "shift_right_arithmetic_p",
    "shift_right_logical_p",
    "sign_p",
    "sin_p",
    "sinh_p",
    "slice_p",
    "sort_p",
    "split_p",
    "sqrt_p",
    "square_p",
    "squeeze_p",
    "stop_gradient_p",
    "sub_p",
    "tan_p",
    "tanh_p",
    "top_k_p",
    "transpose_p",
    "while_p",
    "xor_p",
    "zeta_p",
]
