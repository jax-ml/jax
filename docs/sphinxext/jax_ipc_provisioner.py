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

import os
import shutil
import tempfile

from jupyter_client.provisioning.local_provisioner import LocalProvisioner


# The default LocalProvisioner uses TCP ports, which can collide with other
# processes or ephemeral client ports during parallel Sphinx builds. Using
# per-kernel IPC (Unix domain) sockets avoids TCP port allocation altogether.
class IpcProvisioner(LocalProvisioner):
  _ipc_dir: str | None = None

  def _ensure_ipc_dir(self) -> str:
    if self._ipc_dir is None or not os.path.isdir(self._ipc_dir):
      self._ipc_dir = tempfile.mkdtemp(prefix="jax-ipc-")
    return self._ipc_dir

  async def pre_launch(self, **kwargs):
    km = self.parent
    if km is not None:
      ipc_dir = self._ensure_ipc_dir()
      km.transport = "ipc"
      km.cache_ports = False
      self.ports_cached = False
      km.ip = os.path.join(ipc_dir, "k")
    try:
      return await super().pre_launch(**kwargs)
    except BaseException:
      if self._ipc_dir is not None:
        shutil.rmtree(self._ipc_dir, ignore_errors=True)
        self._ipc_dir = None
      raise

  async def cleanup(self, restart: bool = False) -> None:
    try:
      await super().cleanup(restart=restart)
    finally:
      if not restart and self._ipc_dir is not None:
        shutil.rmtree(self._ipc_dir, ignore_errors=True)
        self._ipc_dir = None
