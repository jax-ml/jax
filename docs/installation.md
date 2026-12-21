(installation)=
# Installation

<!--* freshness: { reviewed: '2024-06-18' } *-->

Using JAX requires installing two packages: `jax`, which is pure Python and
cross-platform, and `jaxlib` which contains compiled binaries, and requires
different builds for different operating systems and accelerators.

**Summary:** For most users, a typical JAX installation may look something like this:

* **CPU-only (Linux/macOS/Windows)**
  ```
  pip install -U jax
  ```
* **GPU (NVIDIA, CUDA 13)**
  ```
  pip install -U "jax[cuda13]"
  ```
* **GPU (AMD, ROCm)**
  ```
  # ROCm already installed on the system (e.g. /opt/rocm); installs only the JAX ROCm wheels
  pip install -U "jax[rocm7-local]"

  # jax[rocm] defaults to ROCm 7 (same as jax[rocm7]), with kernels for all supported GPUs
  pip install -U "jax[rocm]" --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/

  # ROCm 10
  pip install -U "jax[rocm10]" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
  ```

* **TPU (Google Cloud TPU VM)**
  ```
  pip install -U "jax[tpu]"
  ```

* **GPU (Intel, oneAPI)**
  ```
  pip install -U "jax[oneapi]"
  ```

(install-supported-platforms)=
## Supported platforms

The table below shows all supported platforms and installation options. Check if your setup is supported; and if it says _"yes"_ or _"experimental"_, then click on the corresponding link to learn how to install JAX in greater detail.

|                  | Linux, x86_64                         | Linux, aarch64                  | Mac, aarch64                          | Windows, x86_64          | Windows WSL2, x86_64                     |
|------------------|---------------------------------------|---------------------------------|---------------------------------------|--------------------------|------------------------------------------|
| CPU              | {ref}`yes <install-cpu>`              | {ref}`yes <install-cpu>`        | {ref}`yes <install-cpu>`              | {ref}`yes <install-cpu>` | {ref}`yes <install-cpu>`                 |
| NVIDIA GPU       | {ref}`yes <install-nvidia-gpu>`       | {ref}`yes <install-nvidia-gpu>` | n/a                                   | no                       | {ref}`experimental <install-nvidia-gpu>` |
| Google Cloud TPU | {ref}`yes <install-google-tpu>`       | n/a                             | n/a                                   | n/a                      | n/a                                      |
| AMD GPU          | {ref}`yes <install-amd-gpu>`          | no                              | n/a                                   | no                       | {ref}`experimental <install-amd-gpu>`                             |
| Apple GPU        | n/a                                   | no                              | {ref}`experimental <install-mac-gpu>` | n/a                      | n/a                                      |
| Intel GPU        | {ref}`experimental <install-intel-gpu>`| n/a                            | n/a                                     | no                       | no                                       |


(install-cpu)=
## CPU

### pip installation: CPU

Currently, the JAX team releases `jaxlib` wheels for the following
operating systems and architectures:

- Linux, x86_64
- Linux, aarch64
- macOS, Apple ARM-based
- Windows, x86_64 (*experimental*)

To install a CPU-only version of JAX, which might be useful for doing local
development on a laptop, you can run:

```bash
pip install --upgrade pip
pip install --upgrade jax
```

On Windows, you may also need to install the
[Microsoft Visual Studio 2019 Redistributable](https://learn.microsoft.com/en-US/cpp/windows/latest-supported-vc-redist?view=msvc-170#visual-studio-2015-2017-2019-and-2022)
if it is not already installed on your machine.

Other operating systems and architectures require building from source. Trying
to pip install on other operating systems and architectures may lead to `jaxlib`
not being installed alongside `jax`, although `jax` may successfully install
(but fail at runtime).


(install-nvidia-gpu)=
## NVIDIA GPU

On CUDA 12, JAX supports pre-Ampere NVIDIA GPUs only: SM versions 5.2 (Maxwell)
through 7.5 (Turing). Ampere (SM 8.0) and newer GPUs require CUDA 13.
Note that Kepler-series GPUs are no longer supported by JAX since
NVIDIA has dropped support for Kepler GPUs in its software.
On CUDA 13, JAX supports NVIDIA GPUs that have SM version 7.5 or newer. NVIDIA
dropped support for previous GPUs in CUDA 13.

You must first install the NVIDIA driver. You're
recommended to install the newest driver available from NVIDIA, but the driver
version must be >= 525 for CUDA 12 on Linux, and >= 580 for CUDA 13 on Linux.

If you need to use a newer CUDA toolkit with an older driver, for example
on a cluster where you cannot update the NVIDIA driver easily, you may be
able to use the
[CUDA forward compatibility packages](https://docs.nvidia.com/deploy/cuda-compatibility/)
that NVIDIA provides for this purpose.

### pip installation: NVIDIA GPU (CUDA, installed via pip, easier)

There are two ways to install JAX with NVIDIA GPU support:

- Using NVIDIA CUDA and cuDNN installed from pip wheels
- Using a self-installed CUDA/cuDNN

The JAX team strongly recommends installing CUDA and cuDNN using the pip wheels,
since it is much easier!

NVIDIA has released CUDA packages only for x86_64 and aarch64.

```bash
pip install --upgrade pip

# NVIDIA CUDA 13 installation
# Note: wheels only available on linux.
pip install --upgrade "jax[cuda13]"

# Alternatively, for CUDA 12, use
# pip install --upgrade "jax[cuda12]"
```

We recommend migrating to the CUDA 13 wheels; at some point in the future we
will drop CUDA 12 support.

If JAX detects the wrong version of the NVIDIA CUDA libraries, there are several things
you need to check:

* Make sure that `LD_LIBRARY_PATH` is not set, since `LD_LIBRARY_PATH` can
  override the NVIDIA CUDA libraries.
* Make sure that the NVIDIA CUDA libraries installed are those requested by JAX.
  Rerunning the installation command above should work.

### pip installation: NVIDIA GPU (CUDA, installed locally, harder)

If you prefer to use a preinstalled copy of NVIDIA CUDA, you must first
install NVIDIA [CUDA](https://developer.nvidia.com/cuda-downloads) and
[cuDNN](https://developer.nvidia.com/CUDNN).

JAX provides pre-built CUDA-compatible wheels for **Linux x86_64 and Linux aarch64 only**. Other
combinations of operating system and architecture are possible, but require
building from source (refer to {ref}`building-from-source` to learn more}.

You should use an NVIDIA driver version that is at least as new as your
[NVIDIA CUDA toolkit's corresponding driver version](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-major-component-versions__table-cuda-toolkit-driver-versions).
If you need to use a newer CUDA toolkit with an older driver, for example
on a cluster where you cannot update the NVIDIA driver easily, you may be
able to use the
[CUDA forward compatibility packages](https://docs.nvidia.com/deploy/cuda-compatibility/)
that NVIDIA provides for this purpose.

JAX currently ships two CUDA wheel variants: CUDA 12 and CUDA 13:


The CUDA 12 wheel is:

| Built with | Compatible with       |
|------------|-----------------------|
| CUDA 12.3  | CUDA >=12.1           |
| CUDNN 9.10 | CUDNN >=9.10.2, <10.0 |
| NCCL 2.19  | NCCL >=2.18           |


The CUDA 13 wheel is:

| Built with | Compatible with     |
|------------|---------------------|
| CUDA 13.0  | CUDA >=13.0         |
| CUDNN 9.12 | CUDNN >=9.12, <10.0 |
| NCCL 2.19  | NCCL >=2.18         |


JAX checks the versions of your libraries, and will report an error if they are
not sufficiently new.
Setting the `JAX_SKIP_CUDA_CONSTRAINTS_CHECK` environment variable will disable
the check, but using older versions of CUDA may lead to errors, or incorrect
results.

NCCL is an optional dependency, required only if you are performing multi-GPU
computations.

To install, run:

```bash
pip install --upgrade pip


# Installs the wheel compatible with NVIDIA CUDA 13 and cuDNN 9.12 or newer.
# Note: wheels only available on linux.
pip install --upgrade "jax[cuda13-local]"

# Installs the wheel compatible with NVIDIA CUDA 12 and cuDNN 9.10 or newer.
# Note: wheels only available on linux.
# pip install --upgrade "jax[cuda12-local]"
```

**These `pip` installations do not work with Windows, and may fail silently; refer to the table
[above](#supported-platforms).**

You can find your CUDA version with the command:

```bash
nvcc --version
```

JAX uses `LD_LIBRARY_PATH` to find CUDA libraries and `PATH` to find binaries
(`ptxas`, `nvlink`). Please make sure that these paths point to the correct CUDA
installation.

JAX requires libdevice10.bc, which typically comes from the cuda-nvvm package.
Make sure that it is present in your CUDA installation.

Please let the JAX team know on [the GitHub issue tracker](https://github.com/jax-ml/jax/issues)
if you run into any errors or problems with the pre-built wheels.

(docker-containers-nvidia-gpu)=
### NVIDIA GPU Docker containers

NVIDIA provides the [JAX
Toolbox](https://github.com/NVIDIA/JAX-Toolbox) containers, which are
bleeding edge containers containing nightly releases of jax and some
models/frameworks.

(install-google-tpu)=
## Google Cloud TPU

### pip installation: Google Cloud TPU

JAX provides pre-built wheels for
[Google Cloud TPU](https://cloud.google.com/tpu/docs/users-guide-tpu-vm).
To install JAX along with appropriate versions of `jaxlib` and `libtpu`, you can run
the following in your cloud TPU VM:

```bash
pip install "jax[tpu]"
```

For users of Colab (https://colab.research.google.com/), be sure you are
using *TPU v2* and not the older, deprecated TPU runtime.

(install-mac-gpu)=
## Mac GPU

JAX is not supported on Mac/OSX GPU; instead use the standard {ref}`CPU installation <install-cpu>` commands.

(install-amd-gpu)=
## AMD GPU (Linux)

AMD GPU support is provided by a ROCm JAX plugin supported by AMD. The [ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) lists the GPU SKUs supported by ROCm.

There are two install paths:

* **ROCm from pip** (`jax[rocm7-device-gfx950]`, `jax[rocm10-device-gfx942]`,
  and so on). TheRock wheels come from AMD's stable index, named with
  `--extra-index-url`. ROCm 7: `https://repo.amd.com/rocm/whl-multi-arch/`.
  ROCm 10: `https://stable.repo.amd.com/rocm/whl-next/`.
* **System ROCm** (`jax[rocm7-local]`). ROCm is already installed, typically
  under `/opt/rocm`. Follow the [ROCm installation guide](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/quick-start.html)
  before installing JAX.

### ROCm version compatibility

Each JAX ROCm plugin release targets a specific ROCm version, so the installed
ROCm must match the version the plugin was built against. AMD maintains the
authoritative mapping in the
[JAX on ROCm compatibility matrix](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/jax-install.html);
consult it to confirm which ROCm version your target JAX release requires before
installing. The `rocm7` plugin packages require a ROCm 7.x installation.
The `rocm10` extra requires a ROCm 10.x installation from its own index.

### pip installation: AMD GPU (ROCm, pre-installed)

With a compatible ROCm already installed (see above), install JAX and the ROCm
plugins via:

```bash
pip install --upgrade "jax[rocm7-local]"
```

ROCm-specific fixes are shipped as *post-releases* of the ROCm plugin/PJRT
packages (for example, `jax-rocm7-plugin==X.Y.Z.post1`). Upgrading
`jax[rocm7-local]` will pick up the newest compatible post-release available from
your configured package indexes.

```bash
python3 -c "import jax; print(jax.devices())"
```

If the installation is working, this lists your ROCm devices (for example,
`[RocmDevice(id=0), RocmDevice(id=1), ...]`).

To build the ROCm JAX wheels from source, see [Build ROCm JAX from Source](https://github.com/jax-ml/jax/blob/main/build/rocm/README.md).

### pip installation: AMD GPU (ROCm, installed via pip)

JAX can pull [TheRock](https://github.com/ROCm/TheRock) ROCm wheels from AMD's
package index, so no system ROCm is needed. Those wheels are not on PyPI, so
pass `--extra-index-url` for the index of the ROCm line you want.

Name your GPU architecture in the extra. The ROCm math libraries
(rocBLAS, MIOpen, and others) ship their GPU kernels in a separate
per-architecture wheel, and pip does no hardware detection at install time, so
the architecture has to come from the command line:

```bash
# ROCm 7, on gfx950 (MI350 series)
pip install --upgrade "jax[rocm7-device-gfx950]" \
  --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/

# ROCm 10, on gfx942 (MI300 series)
pip install --upgrade "jax[rocm10-device-gfx942]" \
  --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
```

To find your architecture on a machine with ROCm installed:

```bash
rocminfo | grep -m1 -o 'gfx[0-9a-f]\+'
```

Without ROCm, AMD's `rocm-bootstrap` package on PyPI detects it instead:

```bash
pip install rocm-bootstrap && rocm-bootstrap-detect
```

`gfx908`, `gfx90a`, `gfx942`, and `gfx950` cover the Instinct accelerators;
the `gfx10xx`, `gfx11xx`, and `gfx12xx` targets cover Radeon cards.

If the GPU is not known at install time, the architecture-free extras need no
architecture flag and pull the kernels for every supported target instead:

```bash
# any ROCm 7 target; jax[rocm] is an alias of jax[rocm7]
pip install --upgrade "jax[rocm7]" \
  --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/

# any ROCm 10 target
pip install --upgrade "jax[rocm10]" \
  --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
```



As part of the same preview effort, the ROCm JAX fork
([ROCm/jax](https://github.com/ROCm/jax)) publishes
[TheRock](https://github.com/ROCm/TheRock)-based JAX wheels — built against
TheRock ROCm — as downloadable release assets. Grab the
`wheelhouse_*_theRock*.zip` archive from the
[latest ROCm/jax release](https://github.com/ROCm/jax/releases/latest),
unzip it, and `pip install` the contained `jax-rocm7-pjrt` and `jax-rocm7-plugin`
wheels (the release notes give the exact commands for each version). This path is
also a preview and intended for evaluation.

When using these TheRock-based JAX wheels with a ROCm installation under
`/opt/rocm`, `/opt/rocm` must also contain a TheRock-based ROCm distribution,
including `lib/rocm_sysdeps/lib`. A classic ROCm installation does not provide
the `librocm_sysdeps_*` libraries required by the plugin.

For generally available releases, use the pre-installed-ROCm path
[above](#pip-installation-amd-gpu-rocm-pre-installed).

(docker-containers-amd-gpu)=
### AMD GPU Docker containers

AMD provides prebuilt ROCm JAX Docker images that bundle ROCm, JAX, and all
required dependencies — the simplest way to get started, since you don't need to
install ROCm yourself. Pull the latest image with:

```bash
docker pull rocm/jax:latest
```

See the [JAX on ROCm installation guide](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/jax-install.html)
for the recommended `docker run` flags and for version-pinned image tags.

**Note**: ROCm support on Windows WSL2 is experimental. For WSL installation, you may need to:
1. Install [ROCm for WSL](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/) following AMD's official guide
2. Follow the standard Linux ROCm JAX installation steps within your WSL environment
3. Be aware that performance and stability may differ from native Linux installations

### Getting help

The ROCm JAX plugin is maintained by AMD. For ROCm-specific JAX issues — such as
installation problems, ROCm/driver compatibility, or plugin/runtime errors —
please report them on the [ROCm issue tracker](https://github.com/ROCm/ROCm/issues),
which AMD monitors. For issues with JAX itself that are not ROCm-specific, use the
[JAX issue tracker](https://github.com/jax-ml/jax/issues).

(install-intel-gpu)=
## Intel GPU

Intel provides experimental oneAPI PJRT and plugin wheels for JAX on PyPI. These enable JAX applications to run on Intel GPUs using XLA's SYCL platform support.

Before installing JAX, install the `intel-gpu-compute` package in one of the following ways:

- By following the [Intel GPU software installation guide](https://dgpu-docs.intel.com/installation-guides/installing-omix.html).
- By using the [Intel Compute Runtime container](https://hub.docker.com/r/intel/compute-runtime) which already contains the
  necessary driver components. Follow [Running the container](https://hub.docker.com/r/intel/compute-runtime#running-the-container) section
  for more information.

### pip installation: Intel GPU (oneAPI)

Once the required GPU drivers are installed, the oneAPI PJRT and plugin wheels can be installed via:

```bash
pip install --upgrade "jax[oneapi]"
```

This automatically installs all required software dependencies. No further manual setup is needed beyond the GPU drivers installed above.

```bash
python3 -c "import jax; print(jax.devices())"
```

If the installation works correctly, this lists all the available oneAPI devices (e.g. `[OneapiDevice(id=0), OneapiDevice(id=1), ...]`).

For supported platforms and required driver versions, see [oneAPI JAX release notes](https://github.com/Intel-tensorflow/jax/releases).

## Conda (community-supported)

### Conda installation

There is a community-supported Conda build of `jax`. To install it using `conda`,
simply run:

```bash
conda install jax -c conda-forge
```

If you run this command on machine with an NVIDIA GPU, this should install a CUDA-enabled package of `jaxlib`.

To ensure that the jax version you are installing is indeed CUDA-enabled, run:

```bash
conda install "jaxlib=*=*cuda*" jax -c conda-forge
```

If you would like to override which release of CUDA is used by JAX, or to
install the CUDA build on a machine without GPUs, follow the instructions in the
[Tips & tricks](https://conda-forge.org/docs/user/tipsandtricks.html#installing-cuda-enabled-packages-like-tensorflow-and-pytorch)
section of the `conda-forge` website.

Go to the `conda-forge`
[jaxlib](https://github.com/conda-forge/jaxlib-feedstock#installing-jaxlib) and
[jax](https://github.com/conda-forge/jax-feedstock#installing-jax) repositories
for more details.


## JAX nightly installation

Nightly releases reflect the state of the main JAX repository at the time they are
built, and may not pass the full test suite.

Unlike the instructions for installing a JAX release, here we name all of JAX's
packages explicitly on the command line, so `pip` will upgrade them if a newer
version is available.

JAX publishes nightlies, release candidates(RCs), and releases to several non-pypi [PEP 503](https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/) indexes.

All JAX packages can be reached from the index `https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/`
as well as PyPI mirrored packages. This additional mirroring enables nightly
installation to use --index (-i) as the install method with pip.

**Note:** The unified index could return an RC or release as the newest version
even with `--pre` immediately after a release before the newest nightly is
rebuilt. If automation or testing must be done against nightlies or you cannot
use our full index, use the extra index `https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/`
which only contains nightly artifacts.

The nightly index URLs can also be browsed directly. The `--index` URL is a
[PEP 503](https://peps.python.org/pep-0503/) simple repository index for `pip`,
and each package has its own sub-directory. For example, you can see the available
`jax` packages at
[https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/jax](https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/jax),
`jax-cuda12-pjrt` packages at
[https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/jax-cuda12-pjrt](https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/jax-cuda12-pjrt),
and `jax-cuda13-pjrt` packages at
[https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/jax-cuda13-pjrt](https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/jax-cuda13-pjrt).

- CPU only:

```bash
pip install -U --pre jax jaxlib -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/
```

- Google Cloud TPU:

```bash
pip install -U --pre jax jaxlib libtpu requests -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/ -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

- NVIDIA GPU (CUDA 13):

```bash
pip install -U --pre jax jaxlib "jax-cuda13-plugin[with-cuda]" jax-cuda13-pjrt -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/
```

- NVIDIA GPU (CUDA 12):

```bash
pip install -U --pre jax jaxlib "jax-cuda12-plugin[with-cuda]" jax-cuda12-pjrt -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/
```

(building-jax-from-source)=
## Building JAX from source

Refer to {ref}`building-from-source`.

## Installing older `jaxlib` wheels

Due to storage limitations on the Python package index, the JAX team periodically removes
older `jaxlib` wheels from the releases on http://pypi.org/project/jax. These can
still be installed directly via the URLs here. For example:

```bash
# Install jaxlib on CPU via the wheel archive
pip install "jax[cpu]==0.3.25" -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/

# Install the jaxlib 0.3.25 CPU wheel directly
pip install jaxlib==0.3.25 -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/
```
For specific older GPU wheels, be sure to use the `jax_cuda_releases.html` URL; for example
```bash
pip install jaxlib==0.3.25+cuda11.cudnn82 -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```
