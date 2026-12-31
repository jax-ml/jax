# Copyright 2024 The JAX Authors.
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

import functools
from jax import pallas as pl
from jax.pallas import tpu as pltpu
from jax.pallas import tpu_sc as plsc
import json
import re
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax._src import deprecations
from jax._src import shard_map
from jax._src import test_util as jtu
from jax.experimental import mesh_utils
import jax.numpy as jnp
import numpy as np

jax.config.parse_flags_with_absl()

P = jax.sharding.PartitionSpec

partial = functools.partial


class PallasCallRemoteDMATest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.device_count() < 2:
      self.skipTest('Only >=2 devices are supported.')
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('Only TPUs v4+ are supported.')

  @parameterized.named_parameters(
      ('vmem', pltpu.VMEM),
      ('hbm', pl.ANY),
  )
  def test_basic_remote_vmem_dma(self, mem):
    # Implements very simple collective permute
    def kernel(x_ref, y_ref):
      def body(ready_sem, send_sem, recv_sem):
        other_dev_id = 1 - lax.axis_index('x')
        pl.semaphore_signal(ready_sem, device_id=other_dev_id)
        pl.semaphore_wait(ready_sem)
        copy_done = pltpu.async_remote_copy(
            x_ref, y_ref, send_sem, recv_sem, other_dev_id
        )
        copy_done.wait_send()
        copy_done.wait_recv()

      pl.run_scoped(
          body,
          pltpu.SemaphoreType.REGULAR,
          pltpu.SemaphoreType.DMA,
          pltpu.SemaphoreType.DMA,
      )

    x = jnp.arange(2 * 8 * 128.0).reshape((2 * 8, 128))

    def body(x):
      return pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=mem)],
          out_specs=pl.BlockSpec(memory_space=mem),
          out_shape=jax.ShapeDtypeStruct(
              (8, 128),
              jnp.float32,
              manual_axis_type=jax.sharding.ManualAxisType(varying={'x'}),
          ),
      )(x)

    devices = jax.devices()[:2]
    mesh = jax.sharding.Mesh(devices, ['x'])
    f = jax.jit(
        shard_map.shard_map(
            body, mesh=mesh, in_specs=P('x'), out_specs=P('x'),
        )
    )
    jaxpr = f.trace(x).jaxpr
    self.assertNotIn('pvary', str(jaxpr))
    y = f(x)
    expected = jnp.concatenate([x[8:], x[:8]])
    np.testing.assert_allclose(y, expected)

  def test_vma_error(self):
    def kernel(x_ref, y_ref):
      def body(ready_sem, send_sem, recv_sem):
        other_dev_id = 1 - lax.axis_index('x')
        pl.semaphore_signal(ready_sem, device_id=other_dev_id)
        pl.semaphore_wait(ready_sem)
        copy_done = pltpu.async_remote_copy(
            x_ref, y_ref, send_sem, recv_sem, other_dev_id
        )
        copy_done.wait_send()
        copy_done.wait_recv()

      pl.run_scoped(
          body,
          pltpu.SemaphoreType.REGULAR,
          pltpu.SemaphoreType.DMA,
          pltpu.SemaphoreType.DMA,
      )

    x = jnp.arange(2 * 8 * 128.0).reshape((2 * 8, 128))

    def body(x):
      return pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
      )(x)

    devices = jax.devices()[:2]
    mesh = jax.sharding.Mesh(devices, ['x'])
    f = jax.jit(
        shard_map.shard_map(
            body, mesh=mesh, in_specs=P('x'), out_specs=P('x'),
        )
    )
    with self.assertRaisesRegex(
        ValueError,
        'When `check_vma=True` on `jax.shard_map`, `manual_axis_type` on'
        ' `jax.ShapeDtypeStruct` must not be `None`'):
      f(x)

  @parameterized.named_parameters(
      ('_tc', pltpu.CoreType.TC),
      ('_sc', pltpu.CoreType.SC_SCALAR_SUBCORE),
  )
  def test_remote_dma_regular_semaphore(self, core_type):
    if not jtu.is_device_tpu_at_least(6):
      self.skipTest('Regular semaphore DMA requires TPU v6+')

    if core_type is pltpu.CoreType.TC:
      mesh = pltpu.TensorCoreMesh(axis_name='core')
    elif core_type is pltpu.CoreType.SC_SCALAR_SUBCORE:
      if pltpu.get_tpu_info().sparse_core is None:
        self.skipTest('No SparseCores for core_type=sc')
      mesh = plsc.ScalarSubcoreMesh(axis_name='core')
    else:
      self.fail(f'Unsupported {core_type=}')

    # Implements very simple remote DMAs using regular semaphores.
    @pl.kernel(
        out_type = jax.ShapeDtypeStruct((8, 128), jnp.float32),
        mesh=mesh,
    )
    def kernel(x_ref, y_ref):
      def body(ready_sem, send_sem, recv_sem):
        other_dev_id = 1 - lax.axis_index('x')
        pl.semaphore_signal(ready_sem, device_id={'x': other_dev_id})
        pl.semaphore_wait(ready_sem)
        pltpu.async_remote_copy(
            x_ref,
            y_ref,
            send_sem,
            recv_sem,
            device_id={'x': other_dev_id},
        )
        pl.semaphore_wait(send_sem, 1)
        pl.semaphore_wait(recv_sem, 1)

      pl.run_scoped(
          body,
          pltpu.SemaphoreType.REGULAR,
          pltpu.SemaphoreType.REGULAR,
          pltpu.SemaphoreType.REGULAR,
      )

    x = jnp.arange(2 * 8 * 128, dtype=jnp.float32).reshape((2 * 8, 128))

    devices = jax.devices()[:2]
    mesh = jax.sharding.Mesh(devices, ['x'])
    f = jax.jit(
        shard_map.shard_map(
            kernel,
            mesh=mesh,
            in_specs=P('x'),
            out_specs=P('x'),
            check_vma=False,
        )
    )
    y = f(x)
    expected = jnp.concatenate([x[8:], x[:8]])
    np.testing.assert_allclose(y, expected)

  @parameterized.named_parameters(
      ('left', 'left'),
      ('right', 'right')
  )
  def test_pallas_call_axis_index(self, direction):
    # Implements very simple collective permute
    def kernel(x_ref, y_ref):
      def body(ready_sem, send_sem, recv_sem):
        my_id = lax.axis_index('x')
        num_devices = lax.axis_size('x')
        if direction == 'right':
          neighbor = lax.rem(my_id + 1, num_devices)
        else:
          neighbor = lax.rem(my_id - 1, num_devices)
          # Neighbor might be negative here so we add num_devices in case
          neighbor = jnp.where(neighbor < 0, neighbor + num_devices, neighbor)
        pl.semaphore_signal(ready_sem, device_id={'x': neighbor})
        pl.semaphore_wait(ready_sem)
        copy_done = pltpu.async_remote_copy(
            x_ref, y_ref, send_sem, recv_sem, device_id={'x': neighbor}
        )
        copy_done.wait_send()
        copy_done.wait_recv()

      pl.run_scoped(
          body,
          pltpu.SemaphoreType.REGULAR,
          pltpu.SemaphoreType.DMA,
          pltpu.SemaphoreType.DMA,
      )

    num_devices = jax.local_device_count()
    x = jnp.arange(num_devices * 8 * 128).reshape((num_devices * 8, 128))

    def body(x):
      return pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=x,
      )(x)

    device_mesh = mesh_utils.create_device_mesh(
        (jax.device_count(),), jax.devices())
    mesh = jax.sharding.Mesh(device_mesh, ['x'])
    y = jax.jit(
        shard_map.shard_map(
            body, mesh=mesh, in_specs=P('x'), out_specs=P('x'), check_vma=False
        )
    )(x)
    if direction == 'right':
      expected = jnp.concatenate([x[-8:], x[:-8]])
    else:
      expected = jnp.concatenate([x[8:], x[:8]])
    np.testing.assert_allclose(y, expected)

  @parameterized.named_parameters(('left', 'left'), ('right', 'right'))
  def test_pallas_call_axis_index_2d_mesh(self, direction):
    # Implements very simple collective permute in a 2D mesh.
    def kernel(x_ref, y_ref):
      def body(ready_sem, send_sem, recv_sem):
        my_id = lax.axis_index('x')
        my_other_id = lax.axis_index('y')
        axis_size = lax.axis_size('x')
        if direction == 'right':
          neighbor = lax.rem(my_id + 1, axis_size)
        else:
          neighbor = lax.rem(my_id - 1, axis_size)
          # Neighbor might be negative here so we add num_devices in case
          neighbor = jnp.where(neighbor < 0, neighbor + axis_size, neighbor)
        pl.semaphore_signal(
            ready_sem, device_id={'y': my_other_id, 'x': neighbor}
        )
        pl.semaphore_wait(ready_sem)
        copy_done = pltpu.async_remote_copy(
            x_ref,
            y_ref,
            send_sem,
            recv_sem,
            device_id={'y': my_other_id, 'x': neighbor},
        )
        copy_done.wait_send()
        copy_done.wait_recv()

      pl.run_scoped(
          body,
          pltpu.SemaphoreType.REGULAR,
          pltpu.SemaphoreType.DMA,
          pltpu.SemaphoreType.DMA,
      )

    axis_size = jax.device_count() // 2
    x = jnp.arange(axis_size * 8 * 128).reshape((axis_size * 8, 128))

    def body(x):
      return pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=x,
      )(x)

    device_mesh = mesh_utils.create_device_mesh(
        (2, axis_size), jax.devices()
    )
    mesh = jax.sharding.Mesh(device_mesh, ['y', 'x'])
    y = jax.jit(
        shard_map.shard_map(
            body,
            mesh=mesh,
            in_specs=P('x', None),
            out_specs=P('x', None),
            check_vma=False,
        )
    )(x)
    if direction == 'right':
      expected = jnp.concatenate([x[-8:], x[:-8]])
    else:
      expected = jnp.concatenate([x[8:], x[:8]])
    np.testing.assert_allclose(y, expected)

  def test_device_id_dict_implicit_axis(self):
    if jax.device_count() < 2:
      self.skipTest('Only >=2 devices are supported.')

    def kernel(x_ref, y_ref):
      def body(ready_sem, send_sem, recv_sem):
        my_x = lax.axis_index('x')
        num_devices = lax.axis_size('x')
        neighbor_x = lax.rem(my_x + 1, num_devices)

        # 'y' should be held constant
        device_id = {'x': neighbor_x}

        pl.semaphore_signal(ready_sem, device_id=device_id)
        pl.semaphore_wait(ready_sem)
        copy_done = pltpu.async_remote_copy(
            x_ref, y_ref, send_sem, recv_sem, device_id=device_id
        )
        copy_done.wait_send()
        copy_done.wait_recv()

      pl.run_scoped(
          body,
          pltpu.SemaphoreType.REGULAR,
          pltpu.SemaphoreType.DMA,
          pltpu.SemaphoreType.DMA,
      )

    if jax.device_count() % 2 != 0:
      self.skipTest('Requires an even number of devices.')
    axis_size = jax.device_count() // 2
    if axis_size < 1:
      self.skipTest('Requires at least 2 devices for 2D mesh.')
    x = jnp.arange(axis_size * 8 * 128).reshape((axis_size * 8, 128))

    def body(x):
      return pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=x,
      )(x)

    device_mesh = mesh_utils.create_device_mesh(
        (2, axis_size), jax.devices()
    )
    mesh = jax.sharding.Mesh(device_mesh, ['y', 'x'])
    y = jax.jit(
        shard_map.shard_map(
            body,
            mesh=mesh,
            in_specs=P('x', None),
            out_specs=P('x', None),
            check_vma=False,
        )
    )(x)
    expected = jnp.concatenate([x[-8:], x[:-8]])
    np.testing.assert_allclose(y, expected)

  def test_device_id_dict_joint_axis_non_pow2(self):
    if jax.device_count() < 3:
      self.skipTest('Requires at least 3 devices to form a (1, 3) mesh.')

    def kernel(x_ref, y_ref):
      def body(ready_sem, send_sem, recv_sem):
        my_id = lax.axis_index(('y', 'x'))
        num_devices = lax.axis_size(('y', 'x'))
        neighbor = lax.rem(my_id + 1, num_devices)

        device_id = {('y', 'x'): neighbor}

        pl.semaphore_signal(ready_sem, device_id=device_id)
        pl.semaphore_wait(ready_sem)
        copy_done = pltpu.async_remote_copy(
            x_ref, y_ref, send_sem, recv_sem, device_id=device_id
        )
        copy_done.wait_send()
        copy_done.wait_recv()

      pl.run_scoped(
          body,
          pltpu.SemaphoreType.REGULAR,
          pltpu.SemaphoreType.DMA,
          pltpu.SemaphoreType.DMA,
      )

    x = jnp.arange(3 * 8 * 128).reshape((3 * 8, 128))

    def body(x):
      return pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=x,
      )(x)

    device_mesh = np.array(jax.devices()[:3]).reshape((1, 3))
    mesh = jax.sharding.Mesh(device_mesh, ['y', 'x'])
    y = jax.jit(
        shard_map.shard_map(
            body,
            mesh=mesh,
            in_specs=P('x', None),
            out_specs=P('x', None),
            check_vma=False,
        )
    )(x)
    expected = jnp.concatenate([x[-8:], x[:-8]])
    np.testing.assert_allclose(y, expected)

  def test_barrier_semaphore(self):
    def kernel(x_ref, y_ref):
      def body(ready_sem, send_sem, recv_sem):
        my_id = lax.axis_index('x')
        num_devices = lax.axis_size('x')
        neighbor = lax.rem(my_id + 1, num_devices)
        barrier_sem = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(barrier_sem, device_id={'x': neighbor})
        pl.semaphore_wait(barrier_sem)
        pl.semaphore_signal(ready_sem, device_id={'x': neighbor})
        pl.semaphore_wait(ready_sem)
        pltpu.async_remote_copy(
            x_ref, y_ref, send_sem, recv_sem, device_id={'x': neighbor}
        ).wait()

      pl.run_scoped(
          body,
          pltpu.SemaphoreType.REGULAR,
          pltpu.SemaphoreType.DMA,
          pltpu.SemaphoreType.DMA,
      )

    num_devices = jax.local_device_count()
    x = jnp.arange(num_devices * 8 * 128).reshape((num_devices * 8, 128))

    def body(x):
      return pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=x,
          compiler_params=pltpu.CompilerParams(collective_id=0),
      )(x)

    device_mesh = mesh_utils.create_device_mesh(
        (jax.device_count(),), jax.devices())
    mesh = jax.sharding.Mesh(device_mesh, ['x'])
    y = jax.jit(
        shard_map.shard_map(
            body, mesh=mesh, in_specs=P('x'), out_specs=P('x'), check_vma=False
        )
    )(x)
    expected = jnp.concatenate([x[-8:], x[:-8]])
    np.testing.assert_allclose(y, expected)

  def test_barrier_semaphore_no_axis_name(self):
    def kernel(x_ref, y_ref):
      num_devices = lax.axis_size('x')
      barrier_sem = pltpu.get_barrier_semaphore()
      for i in range(num_devices):
        pl.semaphore_signal(barrier_sem, device_id=i)
      pl.semaphore_wait(barrier_sem, num_devices)
      pltpu.sync_copy(x_ref, y_ref)

    x = jnp.arange(8 * 128).reshape((8, 128))

    def body(x):
      return pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=x,
          compiler_params=pltpu.CompilerParams(collective_id=0),
      )(x)

    device_mesh = mesh_utils.create_device_mesh(
        (jax.device_count(),), jax.devices())
    mesh = jax.sharding.Mesh(device_mesh, ['x'])
    y = jax.jit(
        shard_map.shard_map(
            body, mesh=mesh, in_specs=P('x'), out_specs=P('x'), check_vma=False
        )
    )(x)
    np.testing.assert_allclose(y, x)

  @parameterized.product(joint_axis=[True, False])
  def test_axis_dict_with_core_multi_device(self, joint_axis):
    if jax.device_count() < 2:
      self.skipTest('Requires at least 2 devices for DMAs.')
    if (cdim := jax.devices()[0].num_cores) < 2:
      self.skipTest('Requires a TPU with at least 2 cores.')
    if pltpu.get_tpu_info().num_cores > 1 and joint_axis:
      self.skipTest('Joint axis is not supported on multi-core TPUs.')
    mesh = jax.make_mesh(
        (jax.device_count(),),
        ('device',),
        axis_types=(jax.sharding.AxisType.Auto,),
    )
    ddim = jax.device_count()
    tcmesh = pltpu.TensorCoreMesh(axis_name='core')
    pspec = P('device', None)
    sharding = jax.sharding.NamedSharding(mesh, pspec)

    # Array is fully sharded.
    xlocal, ylocal = 8, 256
    input_arr = jnp.arange(xlocal * ddim * ylocal, dtype=jnp.int32).reshape(
        (xlocal * ddim, ylocal)
    )
    input_arr = jax.device_put(input_arr, sharding)

    @pl.kernel(
        mesh=tcmesh,
        out_type=jax.ShapeDtypeStruct((xlocal, ylocal), input_arr.dtype),
        scratch_types=[
            pltpu.SemaphoreType.REGULAR,
            pltpu.VMEM((xlocal, ylocal // tcmesh.shape['core']), input_arr.dtype),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(collective_id=7),
    )
    def core_copy(
        in_ref, out_ref, core_sem, out_vmem_ref, sem, send_sem, recv_sem
    ):
      # This runs on every core, for every vmem iterations
      num_cores = jax.lax.axis_size('core')
      slc_size = ylocal // num_cores
      core_index = jax.lax.axis_index('core')
      # Make sure all cores have entered run_scoped.
      for j in range(num_cores):
        pl.semaphore_signal(core_sem, 1, device_id={'core': j})
      pl.semaphore_wait(core_sem, num_cores)

      device_index = jax.lax.axis_index('device')
      slc = pl.ds(core_index * slc_size, slc_size)

      # Make sure all devices and cores have entered run_scoped.
      sem0 = pltpu.get_barrier_semaphore()
      for i in range(ddim):
        for j in range(num_cores):
          pl.semaphore_signal(
              sem0, 1, device_id={'device': i, 'core': j}
          )
      pl.semaphore_wait(sem0, ddim * num_cores)

      # Identity function by default
      pltpu.async_copy(in_ref.at[:, slc], out_ref.at[:, slc], sem).wait()

      if joint_axis:
        device_id = {('device', 'core'): cdim + 1}
      else:
        device_id = {'device': 1, 'core': 1}
      copy_d0c0_to_d1c1 = pltpu.make_async_remote_copy(
          src_ref=in_ref.at[:, slc],
          dst_ref=out_vmem_ref,
          send_sem=send_sem,
          recv_sem=recv_sem,
          device_id=device_id,
      )

      @pl.when(device_index == 0)
      def _():
        @pl.when(core_index == 0)
        def _():
          copy_d0c0_to_d1c1.start()
          copy_d0c0_to_d1c1.wait_send()

      @pl.when(device_index == 1)
      def _():
        @pl.when(core_index == 1)
        def _():
          copy_d0c0_to_d1c1.wait_recv()
          pltpu.async_copy(out_vmem_ref, out_ref.at[:, slc], sem).wait()

    @partial(jax.shard_map, mesh=mesh, in_specs=pspec, out_specs=pspec, check_vma=False)
    def run_core_kernel(input):
      return core_copy(input)
    pallas_out = jax.jit(run_core_kernel)(input_arr)

    # The device=1 core=1 slice was flushed with device=0 core=0 contents
    np.testing.assert_array_equal(pallas_out[8:16, 128:], input_arr[:8, :128])
    # Mask that slice out and all should be the same.
    mask = jnp.zeros((8, 128), jnp.int32)
    masked_in = jax.lax.dynamic_update_slice(input_arr, mask, (8, 128))
    masked_out = jax.lax.dynamic_update_slice(pallas_out, mask, (8, 128))
    np.testing.assert_array_equal(masked_in, masked_out)

  def test_multi_device_core_local_kernel(self):
    num_devices = jax.device_count()
    num_cores = pltpu.get_tpu_info().num_cores
    mesh = jax.make_mesh((jax.device_count(),), ['x'])
    x = jax.device_put(jnp.arange(num_devices * num_cores * 8 * 128).reshape(
        (num_devices, num_cores, 8, 128)
    ), jax.NamedSharding(mesh, P('x')))

    def body(x):
      tcmesh = pltpu.TensorCoreMesh(axis_name='core')

      @pl.kernel(
          mesh=tcmesh,
          out_type=x,
          scratch_types=[pltpu.SemaphoreType.REGULAR],
      )
      def kernel(x_ref, y_ref, sem):
        num_cores = jax.lax.axis_size('core')
        for i in range(num_cores):
          pl.semaphore_signal(sem, 1, device_id={'core': i})
        pl.semaphore_wait(sem, num_cores)
        core_id = jax.lax.axis_index('core')
        pltpu.sync_copy(x_ref.at[:, core_id], y_ref.at[:, core_id])

      return kernel(x)

    y = jax.jit(
        shard_map.shard_map(
            body, mesh=mesh, in_specs=P('x'), out_specs=P('x'), check_vma=False
        )
    )(x)
    np.testing.assert_allclose(y, x)

  def test_no_barrier_semaphore(self):
    def alloc_sem(_):
      num_devices = lax.axis_size('x')
      barrier_sem = pltpu.get_barrier_semaphore()
      for i in range(num_devices):
        pl.semaphore_signal(barrier_sem, device_id={'x': i})
      pl.semaphore_wait(barrier_sem, num_devices)

    def barrier_kernel(x_ref, sem_ref, out_ref):
      num_devices = lax.axis_size('x')
      for i in range(num_devices):
        pl.semaphore_signal(sem_ref, device_id={'x': i})
      pl.semaphore_wait(sem_ref, num_devices)
      out_ref[...] = x_ref[...] + 1

    x = jnp.arange(8 * 128).reshape((8, 128))

    def body(x):
      sem = pl.pallas_call(
          alloc_sem,
          in_specs=[],
          out_specs=pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          out_shape=pltpu.SemaphoreType.REGULAR(()),
          compiler_params=pltpu.CompilerParams(collective_id=0),
      )()
      return pl.pallas_call(
          barrier_kernel,
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.VMEM),
              pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=x,
          compiler_params=pltpu.CompilerParams(skip_device_barrier=True),
      )(x, sem)

    device_mesh = mesh_utils.create_device_mesh(
        (jax.device_count(),), jax.devices())
    mesh = jax.sharding.Mesh(device_mesh, ['x'])
    y = jax.jit(
        shard_map.shard_map(
            body, mesh=mesh, in_specs=P('x'), out_specs=P('x'), check_vma=False
        )
    )(x)
    np.testing.assert_allclose(y, x + 1)

  @jtu.ignore_warning(
      category=DeprecationWarning, message="jax.pallas.select_ref is deprecated"
  )
  def test_select_ref_remote_dma(self):
    """Tests select_ref with async_remote_copy for a collective permute."""
    if deprecations.is_accelerated_attribute(pl, "select_ref"):
      self.skipTest("jax.pallas.select_ref deprecation is accelerated.")
    num_refs = 4

    def kernel(*refs):
      *x_refs, y_ref = refs

      def body(ready_sem, send_sem, recv_sem):
        other_dev_id = {'x': 1 - lax.axis_index('x')}
        pl.semaphore_signal(ready_sem, device_id=other_dev_id)
        pl.semaphore_wait(ready_sem)

        @pl.loop(0, num_refs)
        def _(i):
          copy_done = pltpu.async_remote_copy(
              pl.select_ref(i, *x_refs),
              y_ref.at[pl.ds(8 * i, 8)],
              pl.select_ref(i % 2, send_sem.at[0], send_sem.at[1]),
              pl.select_ref(i % 2, recv_sem.at[0], recv_sem.at[1]),
              other_dev_id,
          )
          copy_done.wait_send()
          copy_done.wait_recv()

      pl.run_scoped(
          body,
          pltpu.SemaphoreType.REGULAR,
          pltpu.SemaphoreType.DMA(2),
          pltpu.SemaphoreType.DMA(2),
      )

    num_devices = 2
    x = jnp.arange(num_devices * 8 * num_refs * 128, dtype=jnp.int32).reshape(
        (num_devices * 8 * num_refs, 128)
    )

    def body(x):
      # Split x into num_refs chunks for each device
      xs = jnp.split(x, num_refs)
      return pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * num_refs,
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=jax.ShapeDtypeStruct(
              (8 * num_refs, 128),
              jnp.int32,
          ),
      )(*xs)

    devices = jax.devices()[:num_devices]
    mesh = jax.sharding.Mesh(devices, ['x'])
    f = jax.jit(
        shard_map.shard_map(
            body,
            mesh=mesh,
            in_specs=P('x'),
            out_specs=P('x'),
            check_vma=False,
        )
    )
    y = f(x)
    # Each device receives the other device's data
    expected = jnp.concatenate([x[8 * num_refs :], x[: 8 * num_refs]])
    np.testing.assert_array_equal(y, expected)

  @jtu.ignore_warning(
      category=DeprecationWarning, message="jax.pallas.select_ref is deprecated"
  )
  def test_select_ref_smem_index_remote_dma(self):
    """Tests select_ref with an SMEM scalar index and async_remote_copy."""
    if deprecations.is_accelerated_attribute(pl, "select_ref"):
      self.skipTest("jax.pallas.select_ref deprecation is accelerated.")

    def kernel(idx_ref, x0_ref, x1_ref, y_ref):
      def body(ready_sem, send_sem, recv_sem):
        other_dev_id = {'x': 1 - lax.axis_index('x')}
        pl.semaphore_signal(ready_sem, device_id=other_dev_id)
        pl.semaphore_wait(ready_sem)
        x_ref = pl.select_ref(idx_ref[...], x0_ref, x1_ref)
        copy_done = pltpu.async_remote_copy(
            x_ref, y_ref, send_sem, recv_sem, other_dev_id
        )
        copy_done.wait_send()
        copy_done.wait_recv()

      pl.run_scoped(
          body,
          pltpu.SemaphoreType.REGULAR,
          pltpu.SemaphoreType.DMA,
          pltpu.SemaphoreType.DMA,
      )

    num_devices = 2
    x0 = jnp.arange(num_devices * 8 * 128, dtype=jnp.float32).reshape(
        (num_devices * 8, 128)
    )
    x1 = jnp.zeros((num_devices * 8, 128), dtype=jnp.float32)
    idx = jnp.array(0, jnp.int32)  # select x0

    def body(idx, x0, x1):
      return pl.pallas_call(
          kernel,
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.SMEM),
              pl.BlockSpec(memory_space=pltpu.VMEM),
              pl.BlockSpec(memory_space=pltpu.VMEM),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
      )(idx, x0, x1)

    devices = jax.devices()[:num_devices]
    mesh = jax.sharding.Mesh(devices, ['x'])
    f = jax.jit(
        shard_map.shard_map(
            body,
            mesh=mesh,
            in_specs=(P(), P('x'), P('x')),
            out_specs=P('x'),
            check_vma=False,
        )
    )
    y = f(idx, x0, x1)
    # idx=0 selects x0, which is sent to the other device
    # Device 0 gets device 1's x0[0:8], device 1 gets device 0's x0[0:8]
    expected = jnp.concatenate([x0[8:16], x0[:8]])
    np.testing.assert_allclose(y, expected)


@jtu.with_config(
    jax_pallas_auto_assign_collective_ids='override',
    jax_numpy_dtype_promotion='standard',
)
class PallasBarrierCollectiveIdsTest(jtu.JaxTestCase, parameterized.TestCase):

  def setUp(self):
    if not jtu.is_device_tpu():
      self.skipTest('Test requires TPU')
    if not jtu.is_device_tpu_at_least(5):
      self.skipTest('Test requires TPU v5+')
    super().setUp()

  def test_auto_assigned_barrier_semaphores_no_data_corruption(self):
    if jax.device_count() < 4:
      self.skipTest('Requires at least 4 devices.')

    # Kernel A: 0 -> 1 (two-way handshake)
    # Dst: Device 1's shared_buf_a
    def kernel_a(x_ref, y_ref, sem):
      my_id = lax.axis_index('x')
      barrier_sem = pltpu.get_barrier_semaphore()

      @pl.when(my_id == 0)
      def on_dev0():
        pl.semaphore_wait(barrier_sem)  # Wait for 1 to be ready
        pl.delay(1_500_000)  # Simulate some work.
        pl.semaphore_signal(sem, 5, device_id={'x': 1})
        pl.semaphore_signal(barrier_sem, device_id={'x': 1})  # Signal 1 done
        pltpu.sync_copy(x_ref, y_ref)  # Mostly to defeat DCE.

      @pl.when(my_id == 1)
      def on_dev1():
        pl.semaphore_signal(barrier_sem, device_id={'x': 0})  # Signal 0 ready
        pl.semaphore_wait(barrier_sem)  # Wait for 0 done
        y_ref[...] = jnp.full_like(y_ref, pl.semaphore_read(sem))
        pl.semaphore_wait(sem, 5)  # Decrement the semaphore value.

    # Kernel B: 1 -> 2
    # Dst: Device 2's shared_buf_b
    def kernel_b(x_ref, y_ref):
      my_id = lax.axis_index('x')
      barrier_sem = pltpu.get_barrier_semaphore()

      @pl.when(my_id == 1)
      def on_dev1():
        pl.semaphore_wait(barrier_sem)  # Wait for 2 to be ready
        pl.semaphore_signal(barrier_sem, device_id={'x': 2})  # Signal 2 done
        pltpu.sync_copy(x_ref, y_ref)  # Make the final copy-out.

      @pl.when(my_id == 2)
      def on_dev2():
        pl.semaphore_signal(barrier_sem, device_id={'x': 1})  # Signal 1 ready
        pl.semaphore_wait(barrier_sem)  # Wait for 1 done

    @jax.jit
    @partial(shard_map.shard_map, out_specs=P('x'), check_vma=True)
    def body(x):
      mesh = pltpu.TensorCoreMesh(num_cores=1, axis_name=('x',))
      # Intentionally assign the same collective_id to both kernels.
      # This test works because we set
      # jax_pallas_auto_assign_collective_ids='override'.
      x = pl.kernel(
          kernel_a, mesh=mesh, out_type=pltpu.VMEM(x.shape, x.dtype),
          scratch_types=(pltpu.SemaphoreType.REGULAR(()),),
          compiler_params=pltpu.CompilerParams(collective_id=0),
      )(x)
      return pl.kernel(
          kernel_b, mesh=mesh, out_type=pltpu.VMEM(x.shape, x.dtype),
          compiler_params=pltpu.CompilerParams(collective_id=0),
      )(x)

    mesh = jax.make_mesh((jax.device_count(),), ('x',))
    with jax.sharding.set_mesh(mesh):
      x_shape = (jax.device_count(), 8, 128)
      x = jnp.arange(1, x_shape[0] + 1, out_sharding=P('x')) * 10.0
      x = jnp.broadcast_to(x[:, None, None], x_shape)
      y = body(x)
      hlo = body.lower(x).compile().as_text()
    semaphores = list(re.findall(r'{"barrier_type":"CUSTOM","id":"\d+"}', hlo))
    self.assertGreaterEqual(len(semaphores), 2)
    # Output is on device 1.
    np.testing.assert_allclose(np.array(y)[1, ...], np.full(y.shape[1:], 5.0))

  def test_tag_assigned_barrier_semaphores_decoupled_handshake(self):
    if jax.device_count() < 2:
      self.skipTest('Requires at least 2 devices.')

    # Producer kernel: signals barrier semaphore on peer
    def kernel_signal(x_ref, y_ref, scratch):
      my_id = lax.axis_index('x')
      barrier_sem = pltpu.get_barrier_semaphore('decoupled_barrier')
      @pl.when(my_id == 0)
      def on_dev0():
        pl.semaphore_signal(barrier_sem, device_id={'x': 1})
      pltpu.sync_copy(x_ref, scratch)
      pltpu.sync_copy(scratch, y_ref)

    # Consumer kernel: waits on barrier semaphore from peer
    def kernel_wait(x_ref, y_ref, scratch):
      my_id = lax.axis_index('x')
      barrier_sem = pltpu.get_barrier_semaphore('decoupled_barrier')
      @pl.when(my_id == 1)
      def on_dev1():
        pl.semaphore_wait(barrier_sem)
      pltpu.sync_copy(x_ref, scratch)
      pltpu.sync_copy(scratch, y_ref)

    @jax.jit
    @partial(shard_map.shard_map, out_specs=P('x'), check_vma=True)
    def body(x):
      mesh = pltpu.TensorCoreMesh(num_cores=1, axis_name=('x',))
      # Both kernels have different ASM, but share the same collective_id tag.
      x = pl.kernel(
          kernel_signal,
          mesh=mesh,
          out_type=jax.typeof(x),
          scratch_types=[pltpu.VMEM(x.shape, x.dtype)],
      )(x)
      return pl.kernel(
          kernel_wait,
          mesh=mesh,
          out_type=jax.typeof(x),
          scratch_types=[pltpu.VMEM(x.shape, x.dtype)],
      )(x)

    mesh = jax.make_mesh((jax.device_count(),), ('x',))
    with jax.sharding.set_mesh(mesh):
      x_shape = (jax.device_count(), 8, 128)
      x = jnp.ones(x_shape, dtype=jnp.float32, out_sharding=P('x'))
      y = body(x)
      hlo = body.lower(x).compile().as_text()
    semaphores = list(
        re.findall(r'{"barrier_type":"CUSTOM","id":"(\d+)"}', hlo)
    )
    self.assertGreaterEqual(len(semaphores), 2)
    # Both kernels must share the same collective id despite different ASM.
    self.assertEqual(semaphores[0], semaphores[1])
    np.testing.assert_allclose(np.array(y), np.ones(x_shape, dtype=jnp.float32))


class PallasCallRemoteDMAInterpretTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if not jtu.is_device_tpu():
      self.skipTest('Test requires TPU')

  @parameterized.product(
      permutation=['left', 'right', 'zero'],
      device_id_fn=[
          lambda x: x,
          lambda x: (x,),
          lambda x: {'x': x},
          lambda x: {('x',): x},
      ],
  )
  def test_interpret_remote_dma_ppermute(self, permutation, device_id_fn):
    if jax.device_count() <= 1:
      self.skipTest('Test requires multiple devices.')
    num_devices = jax.device_count()
    if permutation == 'left':
      permute_fn = lambda x: lax.rem(x + num_devices - 1, num_devices)
    elif permutation == 'right':
      permute_fn = lambda x: lax.rem(x + num_devices + 1, num_devices)
    else:
      permute_fn = lambda x: 0

    # Construct a kernel which performs a ppermute based on permute_fn.
    def test_kernel(x_ref,
                    o_ref,
                    copy_send_sem,
                    copy_recv_sem,
                ):
      o_ref[...] = jnp.zeros_like(o_ref[...])
      my_id = lax.axis_index('x')
      dst_device = device_id_fn(permute_fn(my_id))
      input_to_output_copy = pltpu.make_async_remote_copy(
          src_ref=x_ref,
          dst_ref=o_ref,
          send_sem=copy_send_sem,
          recv_sem=copy_recv_sem,
          device_id=dst_device,
      )
      input_to_output_copy.start()
      input_to_output_copy.wait()

    out_shape = (jax.ShapeDtypeStruct((8, 128), jnp.float32))
    grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            scratch_shapes=(
                [pltpu.SemaphoreType.DMA] * 2
            )
        )

    devices = mesh_utils.create_device_mesh((num_devices,))
    mesh = jax.sharding.Mesh(devices, 'x')
    sharding = jax.sharding.NamedSharding(mesh, P(None, 'x'))
    unsharded_arr = jax.random.normal(
        jax.random.key(0), shape=(8, 128 * num_devices))
    sharded_arr = jax.device_put(unsharded_arr, sharding)

    kernel = pl.pallas_call(
        test_kernel,
        out_shape=out_shape,
        grid_spec=grid_spec,
        interpret=True,
    )
    compiled_func = jax.jit(shard_map.shard_map(
      kernel,
      mesh=mesh,
      in_specs=P(None, 'x'),
      out_specs=P(None, 'x'),
      check_vma=False))
    result = compiled_func(sharded_arr)

    if permutation == 'zero':
      expected = jnp.tile(unsharded_arr[:, :128], (1, num_devices))
    else:
      perm = tuple((src, permute_fn(src)) for src in range(num_devices))
      perm = jax.tree_util.tree_map(int, perm)
      def lax_permute(x):
        return lax.ppermute(x, 'x', perm)
      expected = jax.jit(shard_map.shard_map(lax_permute,
                                     mesh=mesh,
                                     in_specs=P(None, 'x'),
                                     out_specs=P(None, 'x')))(sharded_arr)
    np.testing.assert_array_equal(result, expected)

  def test_interpret_remote_dma_asymmetrical_indexer(self):
    # Test DMAs where destination slices are not the same.
    if jax.local_device_count() <= 1:
      self.skipTest('Test requires multiple devices.')
    num_devices = jax.local_device_count()

    def test_kernel(x_ref,
               output_ref,
               send_sem,
               recv_sem, barrier_sem):
      output_ref[...] = jnp.zeros_like(output_ref[...])
      my_id = lax.axis_index('x')
      even_device = lax.rem(my_id, 2)
      odd_device = 1 - even_device
      next_device = lax.rem(my_id + 1, num_devices)

      del barrier_sem
      # This kernel as written is racey, but remote semaphore_signal is not
      # supported in HLO interpret mode yet. HLO interpret will not race
      # because DMAs are implemented as collectives which will barrier.
      # Signal to the sender to this device that output_ref has been zeroed
      # and this device is ready to receive.
      # prev_device = (my_id - 1) % num_devices
      # pl.semaphore_signal(barrier_sem, 1, device_id=prev_device)
      # pl.semaphore_wait(barrier_sem)

      # If the device_id is even, we copy to output_ref[1].
      # If it's odd, we copy to output_ref[0].
      @pl.when(even_device)
      def _():
        remote_dma = pltpu.make_async_remote_copy(
            src_ref=x_ref,
            dst_ref=output_ref.at[1],
            send_sem=send_sem,
            recv_sem=recv_sem,
            device_id={'x': next_device},
        )
        remote_dma.start()
        remote_dma.wait()
      @pl.when(odd_device)
      def _():
        remote_dma = pltpu.make_async_remote_copy(
            src_ref=x_ref,
            dst_ref=output_ref.at[0],
            send_sem=send_sem,
            recv_sem=recv_sem,
            device_id={'x': next_device},
        )
        remote_dma.start()
        remote_dma.wait()

    out_shape = (jax.ShapeDtypeStruct((2, 8, 128), jnp.float32))
    grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=(
                [pltpu.SemaphoreType.DMA,
                 pltpu.SemaphoreType.DMA,
                 pltpu.SemaphoreType.REGULAR]
            )
        )

    devices = mesh_utils.create_device_mesh(( num_devices,))
    mesh = jax.sharding.Mesh(devices, P('x'))
    sharding = jax.sharding.NamedSharding(mesh, P(None, 'x'))
    unsharded_arr = jax.random.normal(
        jax.random.key(0), shape=(8, 128 * num_devices))
    sharded_arr = jax.device_put(unsharded_arr, sharding)

    # Compare interpret mode result to non-interpret mode result.
    kernel = pl.pallas_call(
        test_kernel,
        out_shape=out_shape,
        grid_spec=grid_spec,
        interpret=True,
    )
    compiled_func = jax.jit(shard_map.shard_map(
      kernel,
      mesh=mesh,
      in_specs=P(None, 'x'),
      out_specs=P(None, 'x'),
      check_vma=False))
    result_interpret = compiled_func(sharded_arr)

    expected = []
    zeros = jnp.zeros((8, 128), jnp.float32)
    for i in range(num_devices):
      if i == 0:
        x_slice = unsharded_arr[:, 128 * (num_devices - 1):]
      else:
        x_slice = unsharded_arr[:, 128 * (i-1):128 * i]
      if i % 2 == 0:
        expected.append(jnp.stack([zeros, x_slice], axis=0))
      else:
        expected.append(jnp.stack([x_slice, zeros], axis=0))
    expected = jnp.concatenate(expected, axis=1)

    np.testing.assert_array_equal(result_interpret,
                                  expected)

  def test_interpret_remote_dma_asymmetrical_refs(self):
    # Test DMAs where dst refs are not the same.
    self.skipTest('Known failure.')
    num_devices = jax.local_device_count()

    def test_kernel(x_ref,
               even_output,
               odd_output,
               send_sem,
               recv_sem):
      even_output[...] = jnp.zeros_like(even_output[...])
      odd_output[...] = jnp.zeros_like(odd_output[...])
      my_id = lax.axis_index('x')
      even_device = lax.rem(my_id, 2)
      odd_device = 1 - even_device
      neighbor = lax.rem(my_id + 1, num_devices)
      @pl.when(even_device)
      def _():
        remote_dma = pltpu.make_async_remote_copy(
            src_ref=x_ref,
            dst_ref=even_output,
            send_sem=send_sem,
            recv_sem=recv_sem,
            device_id={'x': neighbor},
        )
        remote_dma.start()
        remote_dma.wait()
      @pl.when(odd_device)
      def _():
        remote_dma = pltpu.make_async_remote_copy(
            src_ref=x_ref,
            dst_ref=odd_output,
            send_sem=send_sem,
            recv_sem=recv_sem,
            device_id={'x': neighbor},
        )
        remote_dma.start()
        remote_dma.wait()

    out_shape = (jax.ShapeDtypeStruct((8, 128), jnp.float32))
    grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            scratch_shapes=(
                [pltpu.SemaphoreType.DMA] * 2
            )
        )

    devices = mesh_utils.create_device_mesh((1, num_devices))
    mesh = jax.sharding.Mesh(devices, P(None, 'x'))
    sharding = jax.sharding.NamedSharding(mesh, P(None, 'x'))
    unsharded_arr = jax.random.normal(
        jax.random.key(0), shape=(8, 128 * num_devices))
    sharded_arr = jax.device_put(unsharded_arr, sharding)

    # Compare interpret mode result to non-interpret mode result.
    kernel = pl.pallas_call(
        test_kernel,
        out_shape=(out_shape, out_shape),
        grid_spec=grid_spec,
        interpret=True,
    )
    compiled_func = jax.jit(shard_map.shard_map(
      kernel,
      mesh=mesh,
      in_specs=P(None, 'x'),
      out_specs=P(None, 'x'),
      check_vma=False))
    result_interpret = compiled_func(sharded_arr)

    kernel = pl.pallas_call(
        test_kernel,
        out_shape=(out_shape, out_shape),
        grid_spec=grid_spec,
    )
    compiled_func = jax.jit(shard_map.shard_map(
      kernel,
      mesh=mesh,
      in_specs=P(None, 'x'),
      out_specs=P(None, 'x'),
      check_vma=False))
    result_noninterpret = compiled_func(sharded_arr)
    np.testing.assert_allclose(result_interpret,
                               result_noninterpret,
                               atol=1e-5,
                               rtol=1e-3)


class PallasKernelMetadataDistributedTest(parameterized.TestCase):

  @parameterized.product(
      axis_names=[
          ['x', 'y'],
          [('x', 'y')],
          [('x', 'y'), 'z'],
          ['x'],
          ['y'],
      ],
      op=['copy', 'signal'],
  )
  def test_mesh_axes_metadata_is_preserved(self, axis_names, op):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('Remote async copy only supported on TPU v4+')
    if len(jax.devices()) < 4:
      self.skipTest('Not enough devices')
    devices = np.array(jax.devices()[:4]).reshape((2, 2, 1))
    mesh = jax.sharding.Mesh(devices, ('x', 'y', 'z'))

    def kernel(x_ref, out_ref):
      def body(send_sem, recv_sem, sem):
        if len(jax.tree.leaves(axis_names)) > 0:
          device_id = {a: 0 for a in axis_names}
          if op == 'copy':
            pltpu.async_remote_copy(
                x_ref,
                out_ref,
                send_sem,
                recv_sem,
                device_id=device_id,
            ).wait()
          else:
            pl.semaphore_signal(sem, device_id=device_id)
        else:
          out_ref[...] = x_ref[...]
      pl.run_scoped(
          body,
          send_sem=pltpu.SemaphoreType.DMA,
          recv_sem=pltpu.SemaphoreType.DMA,
          sem=pltpu.SemaphoreType.REGULAR,
      )

    @jax.jit(
        out_shardings=jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec('x', 'y', 'z')
        ),
    )
    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=jax.sharding.PartitionSpec('x', 'y', 'z'),
        out_specs=jax.sharding.PartitionSpec('x', 'y', 'z'),
        check_vma=False,
    )
    def f(x):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((1, 1, 1, 128), jnp.float32),
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
      )(x)

    x = jnp.zeros((2, 2, 1, 128), dtype=jnp.float32)
    hlo = f.lower(x).compile().as_text()
    axis_names_text = json.dumps(
        json.dumps(sorted(jax.tree.leaves(axis_names)))
    )
    self.assertIn(
        f'"mesh_axes":{axis_names_text}',
        hlo,
    )


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
