(numerical-accuracy)=
# Numerical accuracy

<!--* freshness: { reviewed: '2026-09-18' } *-->

This document summarizes the accuracy of JAX mathematical functions.

## Methodology and terminology

- **Units in the Last Place (ULPs)**: Error is measured in ULPs relative to a
  higher-precision reference: for sub-64-bit types (`bfloat16`, `float16`, and
  `float32`), reference values are evaluated in double precision (`float64`); for
  `float64`, reference values are evaluated using {mod}`mpmath` with 100-bit
  precision. For a target format with $p$ significand bits and normal exponent
  range $[e_{\min}, e_{\max}]$, $\operatorname{ulp}(r) = 2^{\min(\max(\lfloor \log_2 |r| \rfloor, e_{\min}), e_{\max}) - (p - 1)}$.
  A bound of $0.5$ ULP is a correctly rounded result.
  - **Overflow and Infinity**: Reference values at or beyond the
    round-to-nearest-even overflow threshold $2^{e_{\max} + 1} - \frac{1}{2}\operatorname{ulp}(\text{max\_float})$
    are treated as overflowing to $\pm\infty$, so a computed $\pm\infty$ has
    $0$ ULP error. When the reference value is finite in or above the top normal
    binade ($|r| \ge 2^{e_{\max}}$) and the computed result has the same sign,
    rounding across the overflow threshold (either a computed $\pm\infty$ just
    below the threshold, or a finite result such as $\pm\text{max\_float}$ at or
    above the threshold) is measured continuously by placing $\pm\infty$ at
    $\pm 2^{e_{\max} + 1} = \pm(\text{max\_float} + 1\text{ ULP})$.
- **Exhaustive vs. Sampled Testing**:
  - For 16-bit types (`bfloat16`, `float16`) and unary operations on 32-bit
    types (`float32`), bounds are verified by exhaustive testing across all
    bit patterns (up to $2^{32}$ inputs).
  - For binary operations on `float32` and all operations on `float64`, bounds
    are estimated by testing a sample of inputs: values at and near special
    points (such as 0, $\pm 1$, $\pm\infty$, subnormal/normal boundaries, poles,
    and approximation thresholds) along with random floating-point values drawn
    across all exponents. Because sampling cannot guarantee hitting the
    worst-case input, these values are empirical bounds on the maximum error.
- **Flush-To-Zero (FTZ) and Subnormals**: On GPU and for `float16` across all
  platforms, gradual underflow is preserved by default (`ftz=False`). On CPU and
  TPU, subnormal floating-point inputs and outputs ($|v| < 2^{e_{\min}}$) for
  `bfloat16`, `float32`, and `float64` are typically flushed to zero by default
  (`ftz=True`).
  - When gradual underflow is preserved (`ftz=False`), subnormal values are
    measured on the standard number line against the subnormal quantum
    $\operatorname{ulp}_{\text{tiny}} = 2^{e_{\min} - (p - 1)}$.
  - When outputs flush to zero (`ftz=True`), any pair of values with both
    $|c| < 2^{e_{\min}}$ and $|r| < 2^{e_{\min}}$ has $0$ ULP error, and
    distances that cross the subnormal region contract the unrepresentable
    interval $[-(2^{e_{\min}} - \operatorname{ulp}_{\text{tiny}}), +(2^{e_{\min}} - \operatorname{ulp}_{\text{tiny}})]$
    to $0$ so that the adjacent FTZ-representable values $(-2^{e_{\min}}, 0.0, +2^{e_{\min}})$
    are spaced $1$ ULP apart rather than incurring an artificial $(2^{p-1} - 1)$-ULP gap.
- **Hardware Platforms**:
  - **CPU**: x86_64.
  - **NVIDIA GPU**: H100 and B200.
  - **TPU**: TPU v2–v5e, TPU v5p, TPU v6e, and TPU 7x.

---

## `bfloat16` accuracy

Maximum error in units in the last place (ULPs) for `bfloat16`:

| Function | CPU | NVIDIA GPU | TPU v2–v5e | TPU v5p | TPU v6e | TPU 7x |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| {func}`~jax.lax.acos` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.acosh` | 2.0 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.acospi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.asin` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.asinh` | 1.5 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.asinpi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.atan` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.atan2` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.atan2pi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.atanh` | 1.5 | 0.5 | 1.0 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.atanpi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.bessel_i0e` | 1.0 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.bessel_i1e` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.cbrt` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.cos` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.cosh` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.cospi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.digamma` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.erf` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.erf_inv` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.erfc` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.erfc` (`highest`) | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.exp` | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.exp` (`highest`) | 0.5 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.exp2` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.exp2` (`highest`) | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.exp2m1` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.expm1` | 0.5 | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.expm1` (`highest`) | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.lgamma` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.log` | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.log1p` | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.log2` | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.log2` (`highest`) | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.log2p1` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.logistic` | 2.5 | 2.0 | 1.0 | 1.0 | 0.5 | 63.0 |
| {func}`~jax.lax.logistic` (`highest`, `jax_accurate_logistic`) | 2.0 | 2.0 | 1.0 | 1.0 | 1.0 | 0.5 |
| {func}`~jax.lax.pow` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.reciprocal` | 0.5 | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.rsqrt` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.sin` | 0.5 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.sinh` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.sinpi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.sqrt` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.square` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.tan` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.tanh` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.tanpi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.numpy.deg2rad` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.hypot` | 1.5 | 1.5 | 1.0 | 1.0 | 0.5 | 1.0 |
| {func}`~jax.numpy.log10` | 2.0 | 2.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.rad2deg` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.sinc` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.scipy.special.cosm1` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.scipy.special.erfcinv` | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 | 0.5 |
| {func}`~jax.scipy.special.erfcx` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.scipy.special.gamma` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.scipy.special.ndtri_exp` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |

---

## `float16` accuracy

Maximum error in units in the last place (ULPs) for `float16`:

| Function | CPU | NVIDIA GPU | TPU v2–v5e | TPU v5p | TPU v6e | TPU 7x |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| {func}`~jax.lax.acos` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.acosh` | 2.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.acospi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.asin` | 0.5 | 1.0 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.asinh` | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.asinpi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.atan` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.atan2` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.atan2pi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.atanh` | 1.5 | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.atanpi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.bessel_i0e` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.bessel_i1e` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.cbrt` | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.cos` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.cosh` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.cospi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.digamma` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.erf` | 1.0 | 1.0 | 0.5 | 0.5 | 1.0 | 1.0 |
| {func}`~jax.lax.erf_inv` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.erfc` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.exp` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.exp` (`highest`) | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.exp2` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.exp2` (`highest`) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.exp2m1` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.expm1` | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.expm1` (`highest`) | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.lgamma` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.log` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.log1p` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.log2` | 0.5 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.log2` (`highest`) | 0.5 | 0.5 | 0.5 | 0.5 | 1.0 | 1.0 |
| {func}`~jax.lax.log2p1` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.logistic` | 2.0 | 2.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.logistic` (`highest`, `jax_accurate_logistic`) | 2.0 | 2.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.pow` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.reciprocal` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.rsqrt` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.sin` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.sinh` | 1.0 | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.sinpi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.sqrt` | 0.5 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.square` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.tan` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.tanh` | 0.5 | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.tanpi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.deg2rad` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.hypot` | 1.5 | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.log10` | 1.5 | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.rad2deg` | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 |
| {func}`~jax.numpy.sinc` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.scipy.special.cosm1` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.scipy.special.erfcinv` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.scipy.special.erfcx` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.scipy.special.gamma` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.scipy.special.ndtri_exp` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

---

## `float32` accuracy

Maximum error in units in the last place (ULPs) for `float32`:

| Function | CPU | NVIDIA GPU | TPU v2–v5e | TPU v5p | TPU v6e | TPU 7x | Notes |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| {func}`~jax.lax.acos` | 1.0 | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.acosh` | 3.5 | 2.5 | 4031.0 | 61.0 | 4.5 | 5.0 | |
| {func}`~jax.lax.acospi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.asin` | 1.0 | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.asinh` | 2.0 | 2.0 | 4034.5 | 62.5 | 3.5 | 3.5 | |
| {func}`~jax.lax.asinpi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.atan` | 4.0–5.5 | 1.5 | 2.5 | 2.5 | 2.5 | 2.5 | CPU bound depends on AMD vs Intel |
| {func}`~jax.lax.atan2` | 0.5 | 3.0 | 3.5 | 3.5 | 3.5 | 3.5 | |
| {func}`~jax.lax.atan2pi` | 2.0 | 3.0 | 3.5 | 3.0 | 3.0 | 3.0 | |
| {func}`~jax.lax.atanh` | 2.0 | 3.5 | 2183.5 | 43.0 | 3.5 | 3.5 | |
| {func}`~jax.lax.atanpi` | 2.0 | 2.0 | 2.5 | 2.5 | 2.5 | 2.0 | |
| {func}`~jax.lax.bessel_i0e` | 2.0 | 2.5 | 3.0 | 3.0 | 2.0 | 2.0 | |
| {func}`~jax.lax.bessel_i1e` | 2.0 | 2.5 | 3.0 | 3.0 | 2.0 | 2.0 | |
| {func}`~jax.lax.cbrt` | 0.5 | 1.5 | 4.5 | 4.5 | 1.5 | 1.5 | |
| {func}`~jax.lax.cos` | 0.5 | 2.0 | 3.5 | 3.5 | 3.5 | 3.0 | |
| {func}`~jax.lax.cosh` | 1.0 | 2.5 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.cospi` | 1.0 | 2.0 | 1.5 | 1.5 | 1.5 | 1.5 | |
| {func}`~jax.lax.digamma` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.erf` | 7.0 | 6.5 | 7.5 | 8.5 | 1.5 | 1.5 | |
| {func}`~jax.lax.erf_inv` | 65.0 | 65.0 | 427.0 | 65.5 | 65.0 | 65.5 | |
| {func}`~jax.lax.erf_inv` (`jax_accurate_erf_inv`) | 2.0 | 2.5 | 427.0 | 5.5 | 2.5 | 2.5 | `jax.config.update('jax_accurate_erf_inv', True)` |
| {func}`~jax.lax.erfc` | 7.0 | 7.5 | 69.0 | 62.5 | 9.5 | 9.0 | |
| {func}`~jax.lax.erfc` (`highest`) | 1.5 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 | `accuracy=lax.AccuracyMode.HIGHEST` |
| {func}`~jax.lax.exp` | 1.5 | 2.0 | 116.0 | 109.5 | 64.5 | 65.0 | |
| {func}`~jax.lax.exp` (`highest`) | 1.5 | 2.0 | 1.5 | 1.5 | 1.5 | 1.5 | `accuracy=lax.AccuracyMode.HIGHEST` |
| {func}`~jax.lax.exp2` | 1.0 | 2.5 | 61.0 | 65.5 | 1.5 | 1.5 | |
| {func}`~jax.lax.exp2` (`highest`) | 1.0 | 2.5 | 1.5 | 1.5 | 1.5 | 1.5 | `accuracy=lax.AccuracyMode.HIGHEST` |
| {func}`~jax.lax.exp2m1` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.expm1` | 1.0 | 1.5 | 1772.0 | 1357.5 | 3.5 | 3.5 | |
| {func}`~jax.lax.expm1` (`highest`) | 1.0 | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 | `accuracy=lax.AccuracyMode.HIGHEST` |
| {func}`~jax.lax.lgamma` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.log` | 1.5 | 1.0 | 4030.5 | 62.0 | 2.5 | 2.5 | |
| {func}`~jax.lax.log1p` | 2.0 | 1.0 | 4034.0 | 63.0 | 3.0 | 3.0 | |
| {func}`~jax.lax.log2` | 0.5 | 1.0 | 5159.0 | 56.5 | 1.5 | 1.5 | |
| {func}`~jax.lax.log2` (`highest`) | 0.5 | 1.0 | 3.0 | 3.0 | 1.5 | 1.5 | `accuracy=lax.AccuracyMode.HIGHEST` |
| {func}`~jax.lax.log2p1` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.logistic` | 2.5 | 4.0 | 243.0 | 124.0 | 65.5 | 64.0 | |
| {func}`~jax.lax.logistic` (`highest`, `jax_accurate_logistic`) | 2.5 | 4.0 | 4.0 | 3.5 | 4.0 | 4.0 | `accuracy=lax.AccuracyMode.HIGHEST`, `jax.config.update('jax_accurate_logistic', True)` |
| {func}`~jax.lax.pow` | 1.0 | 2.0 | 218.5 | 204.0 | 210.0 | 209.0 | |
| {func}`~jax.lax.reciprocal` | 0.5 | 1.0 | 198.0 | 40.0 | 1.5 | 1.5 | |
| {func}`~jax.lax.rsqrt` | 1.0 | 2.0 | 2.5 | 2.5 | 1.5 | 1.0 | |
| {func}`~jax.lax.sin` | 0.5 | 1.5 | 3.5 | 3.5 | 3.5 | 3.5 | |
| {func}`~jax.lax.sinh` | 1.0 | 3.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.sinpi` | 1.0 | 2.0 | 1.5 | 1.5 | 1.5 | 1.5 | |
| {func}`~jax.lax.sqrt` | 0.5 | 1.0 | 3.0 | 3.0 | 2.0 | 2.0 | |
| {func}`~jax.lax.square` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | |
| {func}`~jax.lax.tan` | 0.5 | 3.5 | 6.5 | 7.0 | 5.5 | 5.5 | |
| {func}`~jax.lax.tanh` | 5.0 | 5.5 | 1365.5 | 92.0 | 1.5 | 1.5 | |
| {func}`~jax.lax.tanpi` | 2.0 | 3.0 | 3.0 | 3.0 | 3.0 | 3.0 | |
| {func}`~jax.numpy.deg2rad` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.numpy.hypot` | 1.5 | 2.0 | 3.5 | 3.5 | 2.5 | 2.5 | |
| {func}`~jax.numpy.log10` | 2.5 | 2.5 | 6213.0 | 57.0 | 3.0 | 3.0 | |
| {func}`~jax.numpy.rad2deg` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.numpy.sinc` | 2.5 | 3.5 | 4.0 | 4.0 | 4.0 | 3.5 | |
| {func}`~jax.scipy.special.cosm1` | 2.0 | 4.5 | 7.0 | 7.0 | 7.0 | 6.5 | |
| {func}`~jax.scipy.special.erfcinv` | 2.5 | 3.0 | 427.0 | 6.0 | 3.0 | 3.0 | |
| {func}`~jax.scipy.special.erfcx` | 3.5 | 4.0 | 4.0 | 4.0 | 4.5 | 4.5 | |
| {func}`~jax.scipy.special.gamma` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.scipy.special.ndtri` | 2.5 | 3.0 | 302.0 | 5.0 | 3.0 | 3.0 | |
| {func}`~jax.scipy.special.ndtri_exp` | 3.0 | 3.5 | 3.5 | 3.5 | 3.5 | 3.5 | |

---

## `float64` accuracy

Maximum error in units in the last place (ULPs) for `float64`.

```{note}
While bounds for 16-bit types and unary float32 operations are exhaustive, for
binary float32 operations and float64 these are empirical bounds.
The table below has no TPU column. On TPU, XLA emulates float64 values via a
double-float representation; see {ref}`tpu-float64`.
```

| Function | CPU | NVIDIA GPU |
|:---|:---:|:---:|
| {func}`~jax.lax.acos` | 1.5 | 2.0 |
| {func}`~jax.lax.acosh` | 3.5 | 3.0 |
| {func}`~jax.lax.acospi` | 1.0 | 1.0 |
| {func}`~jax.lax.asin` | 1.5 | 2.5 |
| {func}`~jax.lax.asinh` | 2.5 | 2.5 |
| {func}`~jax.lax.asinpi` | 1.0 | 1.0 |
| {func}`~jax.lax.atan` | 3.5 | 2.5 |
| {func}`~jax.lax.atan2` | 0.5 | 2.0 |
| {func}`~jax.lax.atan2pi` | 2.0 | 2.0 |
| {func}`~jax.lax.atanh` | 2.5 | 3.5 |
| {func}`~jax.lax.atanpi` | 2.0 | 2.0 |
| {func}`~jax.lax.bessel_i0e` | 2.0 | 2.0 |
| {func}`~jax.lax.bessel_i1e` | 2.0 | 2.0 |
| {func}`~jax.lax.cbrt` | 0.5 | 1.5 |
| {func}`~jax.lax.cos` | 0.5 | 2.0 |
| {func}`~jax.lax.cosh` | 2.0 | 2.5 |
| {func}`~jax.lax.cospi` | 1.0 | 1.5 |
| {func}`~jax.lax.digamma` | 1.0 | 1.0 |
| {func}`~jax.lax.erf` | 2.5 | 2.5 |
| {func}`~jax.lax.erf_inv` | 500000.0 | 500000.0 |
| {func}`~jax.lax.erf_inv` (`jax_accurate_erf_inv`) | 2.5 | 2.5 |
| {func}`~jax.lax.erfc` | 10.0 | 10.0 |
| {func}`~jax.lax.erfc` (`highest`) | 2.0 | 2.0 |
| {func}`~jax.lax.exp` | 1.5 | 1.5 |
| {func}`~jax.lax.exp2` | 1.0 | 1.0 |
| {func}`~jax.lax.exp2m1` | 1.0 | 1.0 |
| {func}`~jax.lax.expm1` | 1.0 | 1.5 |
| {func}`~jax.lax.lgamma` | 1.0 | 1.0 |
| {func}`~jax.lax.log` | 1.5 | 1.5 |
| {func}`~jax.lax.log1p` | 2.0 | 1.5 |
| {func}`~jax.lax.log2` | 0.5 | 1.5 |
| {func}`~jax.lax.log2p1` | 1.0 | 1.0 |
| {func}`~jax.lax.logistic` | 3.5 | 2.5 |
| {func}`~jax.lax.logistic` (`highest`, `jax_accurate_logistic`) | 2.5 | 2.5 |
| {func}`~jax.lax.pow` | 1.0 | 1.5 |
| {func}`~jax.lax.reciprocal` | 0.5 | 0.5 |
| {func}`~jax.lax.rsqrt` | 1.5 | 1.5 |
| {func}`~jax.lax.sin` | 0.5 | 2.5 |
| {func}`~jax.lax.sinh` | 2.0 | 2.5 |
| {func}`~jax.lax.sinpi` | 1.0 | 1.5 |
| {func}`~jax.lax.sqrt` | 0.5 | 0.5 |
| {func}`~jax.lax.square` | 0.5 | 0.5 |
| {func}`~jax.lax.tan` | 0.5 | 2.5 |
| {func}`~jax.lax.tanh` | 7.0 | 3.5 |
| {func}`~jax.lax.tanpi` | 1.5 | 2.0 |
| {func}`~jax.numpy.deg2rad` | 1.0 | 1.0 |
| {func}`~jax.numpy.hypot` | 1.5 | 1.5 |
| {func}`~jax.numpy.log10` | 2.0 | 2.5 |
| {func}`~jax.numpy.rad2deg` | 1.0 | 1.0 |
| {func}`~jax.numpy.sinc` | 2.0 | 2.0 |
| {func}`~jax.scipy.special.cosm1` | 2.0 | 4.0 |
| {func}`~jax.scipy.special.erfcinv` | 2.5 | 2.5 |
| {func}`~jax.scipy.special.erfcx` | 3.0 | 3.0 |
| {func}`~jax.scipy.special.gamma` | 1.0 | 1.0 |
| {func}`~jax.scipy.special.ndtri` | 2.0 | 2.0 |
| {func}`~jax.scipy.special.ndtri_exp` | 2.5 | 2.5 |

(tpu-float64)=
### `float64` on TPU

TPUs have no native IEEE binary64 hardware. With `jax_enable_x64` enabled,
XLA emulates `float64` on TPU using a pair of `float32` values representing an
unevaluated sum `hi + lo` (a double-float representation, known in XLA as
`ef57`): `hi = float32(x)` rounded to nearest-even, and
`lo = float32(x - float64(hi))`. The same representation is used for the real
and imaginary components of `complex128` (whereas `int64` and `uint64` use
exact 64-bit integer emulation).

This representation has several numerical differences from IEEE binary64:

- **Precision**: For normal values well inside the `float32` exponent range,
  `hi` provides 24 significand bits and `lo` (including its sign bit) provides
  at least 25 additional bits, so a stored value retains at least 49
  significand bits (compared to 53 for IEEE binary64). Emulated arithmetic
  operations (such as addition, subtraction, multiplication, division, and
  matrix multiplication) are generally accurate to roughly 48 bits or fewer,
  depending on the operation.
- **Exponent range and flush-to-zero**: Both `hi` and `lo` use the 8-bit
  `float32` exponent rather than the 11-bit binary64 exponent, limiting the
  finite range to roughly $3.4 \times 10^{38}$: values above the `float32`
  maximum overflow to `inf` on transfer (e.g., `1e300` becomes `inf`), and
  values below the `float32` normal minimum ($2^{-126} \approx 1.18 \times
  10^{-38}$) flush to `0.0` during TPU arithmetic (e.g., `1e-300` becomes
  `0.0`). Because TPU `float32` arithmetic flushes subnormals to zero and
  $|\text{lo}| \le 2^{-24}|\text{hi}|$, `lo` flushes to zero for magnitudes
  below $2^{-102} \approx 2 \times 10^{-31}$, reducing effective precision to
  `float32` (24 bits) for small magnitudes.
- **Overflow behavior**: Overflow in emulated `float64` arithmetic is not
  guaranteed to follow IEEE overflow-to-infinity semantics and depends on the
  operation. In particular, overflowing addition, subtraction, or
  multiplication (and some products very close to the `float32` maximum) can
  produce `nan` rather than `inf`.
- **`finfo`**: {func}`jax.numpy.finfo` describes the nominal dtype, not the
  device. `jnp.finfo(jnp.float64)` reports IEEE binary64 limits on every
  backend, including TPU.
