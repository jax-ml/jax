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

#ifndef JAX_TESTS_NUMERICS_VERIFIED_TRUSTED_TUPLE_H_
#define JAX_TESTS_NUMERICS_VERIFIED_TRUSTED_TUPLE_H_

#include <cstddef>
#include <type_traits>
#include <utility>

namespace jax::numerics_verified {

// Pure-aggregate unit and pair types (zero member functions) used instead of
// `std::tuple`/`std::pair`. Highway compiles generated kernels per ISA under
// `HWY_ATTR` (`__attribute__((target(...)))`), whereas `std::tuple` and
// `std::pair` have constructors and `std::get` in `std::` without `HWY_ATTR`.
// Storing Highway SIMD vector types (`__m256`, `__m512`, etc.) in `std::tuple`
// triggers Clang target-attribute inlining and vector-ABI conflicts when called
// from `HWY_ATTR` code; aggregate `{...}` construction and direct `.v0`/`.v1`
// field access keep all generated code inside the `HWY_ATTR` caller.
struct Unit {};

template <typename A, typename B>
struct Pair {
  A v0;
  B v1;
};

template <typename A, typename B>
Pair(A, B) -> Pair<A, B>;

// Right-nested tuple type alias matching Lean `tupleTy`:
// `Tuple<> = Unit`, `Tuple<T> = T`,
// `Tuple<T0, T1, Ts...> = Pair<T0, Tuple<T1, Ts...>>`.
namespace detail {
template <typename... Ts>
struct TupleType;
template <>
struct TupleType<> {
  using type = Unit;
};
template <typename T>
struct TupleType<T> {
  using type = T;
};
template <typename T0, typename T1, typename... Ts>
struct TupleType<T0, T1, Ts...> {
  using type = Pair<T0, typename TupleType<T1, Ts...>::type>;
};
}  // namespace detail

template <typename... Ts>
using Tuple = typename detail::TupleType<Ts...>::type;

// Scalar-side helpers for constructing and indexing right-nested `Pair` tuples.
// Do not call with Highway SIMD vector types from `HWY_ATTR` code; use
// aggregate brace initialization or `HWY_INLINE` helpers there.
inline Unit MakeTuple() { return Unit{}; }

template <typename T>
inline std::decay_t<T> MakeTuple(T&& v) {
  return std::forward<T>(v);
}

template <typename T0, typename T1, typename... Ts>
inline Tuple<std::decay_t<T0>, std::decay_t<T1>, std::decay_t<Ts>...> MakeTuple(
    T0&& v0, T1&& v1, Ts&&... vs) {
  return {std::forward<T0>(v0),
          MakeTuple(std::forward<T1>(v1), std::forward<Ts>(vs)...)};
}

// Returns the I-th element of a right-nested N-element tuple (`I < N`).
template <size_t I, size_t N, typename T>
inline decltype(auto) Get(T&& t) {
  static_assert(I < N, "Get<I, N> index out of bounds");
  if constexpr (I == 0 && N == 1) {
    return std::forward<T>(t);
  } else if constexpr (I == 0) {
    return (std::forward<T>(t).v0);
  } else {
    return Get<I - 1, N - 1>(std::forward<T>(t).v1);
  }
}

}  // namespace jax::numerics_verified

#endif  // JAX_TESTS_NUMERICS_VERIFIED_TRUSTED_TUPLE_H_
