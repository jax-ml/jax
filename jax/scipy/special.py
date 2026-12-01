# Copyright 2020 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Note: import <name> as <name> is required for names to be exported.
# See PEP 484 & https://github.com/jax-ml/jax/issues/7570

from jax._src.scipy.special import (
  bernoulli as bernoulli,
  bessel_jn as _deprecated_bessel_jn,
  beta as beta,
  betainc as betainc,
  betaincinv as betaincinv,
  betaln as betaln,
  boxcox as boxcox,
  boxcox1p as boxcox1p,
  comb as comb,
  cosm1 as cosm1,
  dawsn as dawsn,
  digamma as digamma,
  entr as entr,
  erf as erf,
  erfc as erfc,
  erfcinv as erfcinv,
  erfcx as erfcx,
  erfinv as erfinv,
  exp1 as exp1,
  expi as expi,
  expit as expit,
  expn as expn,
  factorial as factorial,
  gamma as gamma,
  gammainc as gammainc,
  gammaincc as gammaincc,
  gammainccinv as gammainccinv,
  gammaincinv as gammaincinv,
  gammaln as gammaln,
  gammasgn as gammasgn,
  hyp1f1 as hyp1f1,
  hyp2f1 as hyp2f1,
  i0 as i0,
  i0e as i0e,
  i1 as i1,
  i1e as i1e,
  iv as iv,
  jn as jn,
  kl_div as kl_div,
  kn as kn,
  log_ndtr as log_ndtr,
  log_softmax as log_softmax,
  loggamma as loggamma,
  logit as logit,
  logsumexp as logsumexp,
  lpmn as _deprecated_lpmn,
  lpmn_values as _deprecated_lpmn_values,
  multigammaln as multigammaln,
  ndtr as ndtr,
  ndtri as ndtri,
  ndtri_exp as ndtri_exp,
  owens_t as owens_t,
  poch as poch,
  polygamma as polygamma,
  rel_entr as rel_entr,
  sici as sici,
  softmax as softmax,
  spence as spence,
  sph_harm_y as sph_harm_y,
  wofz as wofz,
  xlog1py as xlog1py,
  xlogy as xlogy,
  yn as yn,
  zeta as zeta,
)

from jax._src.third_party.scipy.special import (
  fresnel as fresnel,
)

_deprecations = {
    # Added for JAX v0.12.1; Remove in JAX v0.14.0.
    "bessel_jn": (
        "jax.scipy.special.bessel_jn is deprecated; use jax.scipy.special.jn instead,"
        "and note that unlike bessel_jn(), jn() returns results for a single n.",
        _deprecated_bessel_jn
    ),
    # Added Jan 3 2024
    "lpmn": (
        "jax.scipy.special.lpmn is deprecated; no replacement is planned.",
        _deprecated_lpmn,
    ),
    "lpmn_values": (
        "jax.scipy.special.lpmn_values is deprecated; no replacement is planned.",
        _deprecated_lpmn_values,
    ),
}

import typing as _typing
if _typing.TYPE_CHECKING:
  bessel_jn = _deprecated_bessel_jn
  lpmn = _deprecated_lpmn
  lpmn_values = _deprecated_lpmn_values
else:
  from jax._src.deprecations import deprecation_getattr as _deprecation_getattr
  __getattr__ = _deprecation_getattr(__name__, _deprecations)
  del _deprecation_getattr
del _typing
