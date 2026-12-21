# Copyright 2026 The JAX Authors.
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

from __future__ import annotations

import copy
import inspect

from absl.testing import absltest
import numpy as np

from jax._src import test_util as jtu
from jax._src.clusters import k8s_cluster


class K8sClusterTest(jtu.JaxTestCase):

  def test_retry_wait_default_is_computed_per_call(self):
    # A default computed in the signature would be evaluated at import, drawing
    # from NumPy's global random state, and shared by every decorated function.
    wait = inspect.signature(k8s_cluster.retry).parameters['wait']
    self.assertIsNone(wait.default)

  @jtu.thread_unsafe_test()  # Another test may change the global state.
  def test_retry_leaves_numpy_global_random_state_unchanged(self):
    state = copy.deepcopy(np.random.get_state())
    k8s_cluster.retry(lambda: None)
    np.testing.assert_equal(np.random.get_state(), state)


if __name__ == '__main__':
  absltest.main()
