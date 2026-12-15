/* Copyright 2026 The JAX Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef JAX_TESTS_NUMERICS_VERIFIED_CONSTANTS_H_
#define JAX_TESTS_NUMERICS_VERIFIED_CONSTANTS_H_

// Thin process-wide cache for mathematical constants at digit count `N`.
// All arithmetic and error-bound propagation is performed inside the
// Lean-extracted `generated::BallMathConstants` kernel (`untrusted/`).

#include <cstddef>

#include "third_party/py/jax/tests/numerics/verified/trusted/lane.h"
#include "third_party/py/jax/tests/numerics/verified/trusted/tuple.h"  // IWYU pragma: keep

namespace jax::numerics_verified::generated {
#include "third_party/py/jax/tests/numerics/verified/untrusted/generated_base_inl.h"
}  // namespace jax::numerics_verified::generated

namespace jax::numerics_verified {

template <size_t N>
struct CertifiedConstants {
  using ScalarBall =
      decltype(generated::BallMathConstants<N, ScalarLane>({}).v0.v0);
  ScalarBall ln2;
  ScalarBall pi;
  ScalarBall sqrt2;
  ScalarBall inv_sqrt2;
  ScalarBall sqrt_pi;
  ScalarBall inv_sqrt_pi;
  ScalarBall two_over_sqrt_pi;
  ScalarBall sqrt_two_over_pi;
  ScalarBall sqrt_two_pi;

  static const CertifiedConstants<N>& Get() {
    static const CertifiedConstants<N> kInstance = Compute();
    return kInstance;
  }

 private:
  static CertifiedConstants<N> Compute() {
    CertifiedConstants<N> c{};
    auto res = generated::BallMathConstants<N, ScalarLane>({});
    const auto& g0 = Get<0, 3>(res);
    const auto& g1 = Get<1, 3>(res);
    const auto& g2 = Get<2, 3>(res);
    c.ln2 = Get<0, 3>(g0);
    c.pi = Get<1, 3>(g0);
    c.sqrt2 = Get<2, 3>(g0);
    c.inv_sqrt2 = Get<0, 3>(g1);
    c.sqrt_pi = Get<1, 3>(g1);
    c.inv_sqrt_pi = Get<2, 3>(g1);
    c.two_over_sqrt_pi = Get<0, 3>(g2);
    c.sqrt_two_over_pi = Get<1, 3>(g2);
    c.sqrt_two_pi = Get<2, 3>(g2);
    return c;
  }
};

}  // namespace jax::numerics_verified

#endif  // JAX_TESTS_NUMERICS_VERIFIED_CONSTANTS_H_
