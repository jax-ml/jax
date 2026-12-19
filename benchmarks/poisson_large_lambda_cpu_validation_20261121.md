# Poisson large-rate rejection: independent CPU numerical check (2026-11-21)

This note supplements the regression tests and the benchmark functions in `benchmarks/random_benchmark.py` for [PR #41228](https://github.com/jax-ml/jax/pull/41228). It is **not** an official JAX CI, GPU, or production performance result.

## Environment and provenance

- Linux CPU, Python 3.13, installed JAX **0.9.0.1**, SciPy **1.17.0**.
- `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`.
- The acceptance loop was reconstructed from PR head `735b5b1ab8cae36f6a269efa31a75f8107bea67c`, comparing its stable `_poisson_log_pmf` formula with the pre-fix `-lam + k*log(lam) - gammaln(k+1)` expression. The local implementation uses public `jax.random.split` and `jax.random.uniform` and adapts the helper's private constant construction to the installed JAX version. Consequently this is **independent algorithm evidence**, not an exact-source checkout.
- Each condition uses **12 independent seeds, 8192 `float32`-rate Poisson samples per seed**; the random key and proposal generator are paired between implementations.

| Rate | Pre-fix mean observed variance / rate | Stable calculation variance / rate | Paired seeds with smaller absolute variance error |
| --- | ---: | ---: | ---: |
| `1e4` | 1.008256 | 1.007929 | 5/12 |
| `1e8` | **1.467037** | **1.007854** | **12/12** |

The main finding is the observed removal of large-rate variance inflation, with no detectable change in ordinary-rate variance at this sample size. The large-rate sample size is `12 * 8192 = 98,304`; the expected Poisson variance is `lam`.

For an independent checkout of **this PR's actual code**, the following local CPU smoke check exercises the public `jax.random.poisson` interface without relying on any benchmark-specific private helper. It can run without a GPU or external network after installing the project:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python - <<'PY'
import numpy as np
import jax
import jax.numpy as jnp

for rate in (1e4, 1e8):
    ratios = []
    for seed in range(12):
        samples = np.asarray(
            jax.random.poisson(
                jax.random.key(20261121 + seed),
                jnp.full((8192,), rate, dtype=jnp.float32),
                dtype=jnp.int32,
            )
        ).astype(np.float64)
        ratios.append(samples.var() / rate)
    print(f"rate={rate:g}, mean(var/rate)={np.mean(ratios):.6f}, "
          f"range=[{min(ratios):.6f}, {max(ratios):.6f}]")
PY
```

The existing `poisson_rejection_standard_rate_float32` and `poisson_rejection_large_rate_float32` microbenchmarks in `benchmarks/random_benchmark.py` provide the corresponding *actual sampler* latency measurements. The local reconstructed sampler had median 8192-sample CPU dispatch/barrier times of approximately **1.91 ms pre-fix vs 1.82 ms stable** at `1e4`, and **1.92 ms pre-fix vs 1.83 ms stable** at `1e8`. These are only five small timing batches and do **not** establish general performance gains or the absence of GPU regressions.

## Interpretation and validation scope

- The numerical contrast supports the reason for the stability rewrite and complements the PR's SciPy comparison and high-precision tests.
- The public-interface smoke command above is provided for **future independent reproduction**; its exact numbers on a full current JAX checkout have **not** been claimed as already run here.
- Statistical accuracy, compiler behavior and performance still depend on the full JAX CI and the maintainers' review. No hidden model, paid service, or external benchmark submission was involved.


## Hot-loop optimization and mixed-range audit (2026-12-13)

The proposed active-candidate masking is retained: previously accepted lanes, fast-accepted lanes, and lanes rejected by the cheap predicate do not need the slow acceptance comparison to determine their stored sample or final acceptance state. The replacement of their PMF inputs is not a claim that the compiler skips every operation on those lanes.

A later audit found a counterexample to the batch-wide scaling branch introduced in commit `1179925`. When one denominator is near the maximum representable value, scaling all denominators by 1/16 can flush a different, otherwise normal denominator to zero on CPU. The fix restores per-lane scaling and the original Stirling correction; it deliberately does not retain the extra conditional approximation. Earlier timing/error figures for the combined optimization are withdrawn as evidence for the current head.

Reproduction (source-equivalent helper on JAX 0.9.0.1, NumPy 2.3.5, CPU, x64 enabled; not an exact checkout or official CI):

```python
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

jax.config.update("jax_enable_x64", True)

@jax.jit
def batch_scale(n, d):
    return lax.cond(
        jnp.all(d <= jnp.finfo(d.dtype).max / 16),
        lambda _: n / d,
        lambda _: (n * 0.0625) / lax.optimization_barrier(d * 0.0625),
        None,
    )

@jax.jit
def element_scale(n, d):
    s = jnp.where(d > jnp.finfo(d.dtype).max / 16, 0.0625, 1.0)
    return (n * s) / lax.optimization_barrier(d * s)

for dtype in (np.float32, np.float64):
    f = np.finfo(dtype)
    d = np.asarray([2*f.tiny, 4*f.tiny, 1., 2., f.max/4, f.max/2],
                   dtype=dtype)
    for ratio in (0.5, 1., 2.):
        n = np.asarray(d * ratio, dtype=dtype)
        for seed in range(16):
            p = np.random.default_rng(seed).permutation(len(d))
            a = np.asarray(element_scale(n[p], d[p]))
            np.testing.assert_array_equal(a, np.full_like(a, ratio))
```

Across 96 mixed-range configurations (576 scalar lane results), the batch-wide version produced 192 non-finite results; the restored per-lane version produced zero mismatches against the exact ratios. This demonstrates a private-helper failure, not a proven public Poisson API regression. A small regression is added to the native random tests and remains to be run on the exact checkout.

The earlier active-candidate probe is a reconstructed forward-only sampler, not native JAX. The current PR requires the repository's own random and scipy.stats tests and paired benchmarks before any performance or numerical sign-off. GPU/TPU behavior remains unverified.
