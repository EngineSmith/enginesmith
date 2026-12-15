# What an engine may link

An EngineSmith engine is specialized: it serves one model on one machine, and every computation on the model is its
own source, from the accelerator's driver up. Which libraries it may link is what draws that line, so every platform
fixes them in a list and checks every build against it (`[engine] native`, on by default).

## The rule

An engine links only:

1. the operating system's and the C/C++ runtime's libraries;
2. the accelerator's driver and runtime layer, which allocates memory, loads the engine's own kernels and launches
   them;
3. utilities that do no arithmetic on the model (compression, file formats and the like).

Anything that computes on the model's tensors is refused: Python, frameworks (MLX, PyTorch), inference runtimes
(llama.cpp, Core ML, ONNX Runtime) and precompiled numerical libraries (a BLAS, MPS, Accelerate, rocBLAS, cuDNN).
Their open-source kernels may be copied into the engine's source and adapted, under their licenses; copied code is
the engine's own.

## Why

- **The speed comes from specialization, and a library call is a wall it cannot cross.** Around a call, inputs and
  outputs go through memory, and no step on one side can be fused with a step on the other. The library's kernels
  were tuned for other shapes, and the coding sessions cannot change them for this model.
- **The score measures the engine.** With a library doing the arithmetic, it would measure the library.
- **Everything that computes on the model is in the published source**, so anyone can read it and check it.
- **The driver layer is the exception** because there is no other way to use the accelerator, and it does not know
  what it computes.

## Whether a library belongs on a list

Ask three questions:

1. Does it do arithmetic on the model's numbers for the engine (matrix multiplication, attention, normalization,
   convolution, sampling)? Then it is refused: that is the engine's work.
2. Is it the only way to use the hardware (the driver and runtime layer)? Then it is allowed.
3. Is it unrelated to the model (memory, files, threads, text encoding)? Then it is allowed.

In short: if what the library does is the model's computation, the engine writes it; if it is the way to the operating
system or the hardware, the engine may link it.

## Example: a MacBook (`macos-metal`)

`otool -L` lists the libraries a Mach-O executable loads when it starts. For an engine EngineSmith built for
Qwen3.5-0.8B on an M5 Max, it prints:

```
/System/Library/Frameworks/Metal.framework/Versions/A/Metal
/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation
/usr/lib/libSystem.B.dylib
/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation
/usr/lib/libobjc.A.dylib
```

The kernels are not among them: they are Metal Shading Language source embedded in the executable, which Metal
compiles when the engine starts. On every build the check reads this list. A framework is named by its framework
(`Metal`), any other library by its file name up to the first dot (`libSystem`); each must be the system's own copy
(under `/usr/lib` or `/System/Library`).

| Allowed | What it does | Why it is allowed |
|---|---|---|
| `libSystem` | the C runtime: memory, files, threads | the operating system |
| `libc++` | the C++ runtime | the C++ runtime, for an engine written in C++ |
| `libobjc` | the Objective-C runtime | Metal is an Objective-C API; any language calls it through this layer |
| `Foundation`, `CoreFoundation` | Apple's basic types: strings, arrays, errors | Metal's API takes and returns them |
| `libiconv` | text encoding conversion | a utility; no arithmetic on the model |
| `Metal` | the GPU: memory, compiling the engine's own kernel source, submitting work | the driver and runtime layer: there is no other way to the GPU, and it brings no kernels of its own |

| Refused | What it is | Why |
|---|---|---|
| `libpython`, `Python` | the Python interpreter | the engine must be self-contained |
| `libmlx` (MLX, mlx-lm) | a machine-learning framework | the framework would compute the model |
| `MetalPerformanceShaders`, `MetalPerformanceShadersGraph` (MPS) | Apple's ready-made GPU kernels: matrix multiplication, convolution, attention | precompiled numerical kernels |
| `Accelerate` (BLAS, BNNS, vDSP) | Apple's CPU numerical library | precompiled numerical kernels |
| `CoreML` | Apple's inference runtime | it would run the whole model |
| `libggml`, `libllama`, `libonnxruntime`, `libtorch` | other engines and frameworks | they would compute the model |

Metal and MPS are easy to confuse: both are Apple's, both are about the GPU, and both come with every Mac. Metal is
the stove; MPS is a ready meal. The engine may use the stove, and cooks the meal itself.

## AMD Instinct GPUs (`linux-rocm`)

The check reads the executable's direct dependencies (the ELF `DT_NEEDED` entries); a library is named by its file
name up to `.so`.

| Allowed | What it does | Why it is allowed |
|---|---|---|
| `libc`, `libm`, `libdl`, `libpthread`, `librt`, `libutil`, `libresolv`, `libatomic`, `libgcc_s`, `libstdc++` | the C and C++ runtimes | the operating system |
| `ld-linux-x86-64`, `ld-linux-aarch64`, `linux-vdso` | the dynamic loader and the kernel's system-call page | they start the program |
| `libamdhip64`, `libhsa-runtime64` | the HIP runtime and the HSA layer under it: device memory, loading and launching kernels | the driver and runtime layer |
| `libhiprtc`, `libhiprtc-builtins`, `libamd_comgr` | compile the engine's own kernel source at run time | the runtime layer: they compile the engine's kernels and bring none |
| `libdrm`, `libdrm_amdgpu` | the kernel driver's interface | the driver layer |
| `libz`, `libnuma`, `libelf` | compression, memory placement, reading ELF files, for the HIP runtime | utilities; no arithmetic on the model |
| `librccl` | communication between GPUs | allowed for now, see "Open questions" |

| Refused | What it is | Why |
|---|---|---|
| `librocblas`, `libhipblas`, `libhipblaslt` | matrix multiplication | precompiled numerical kernels |
| `libMIOpen` | neural-network kernels | precompiled numerical kernels |
| `libcomposable_kernel`, `libck`, `libaiter` | fused attention and matmul kernels | precompiled numerical kernels (their source may be copied) |
| `librocprim`, `libhipcub`, `librocsolver`, `librocfft`, `librocsparse`, `librocrand` and their `hip` versions | numerical primitives | precompiled numerical kernels |
| `libtorch`, `libc10`, `libmigraphx`, `libtriton`, `libvllm`, `libpython` | frameworks, compilers and runtimes | they would compute the model |

## AWS Trainium2 (`linux-neuron`)

The check reads the executable's direct dependencies (the ELF `DT_NEEDED` entries), as on AMD, and also requires
libnrt: an executable that does not link it computes the model on the host CPU.

| Allowed | What it does | Why it is allowed |
|---|---|---|
| `libc`, `libm`, `libdl`, `libpthread`, `librt`, `libutil`, `libgcc_s`, `libstdc++` | the C and C++ runtimes | the operating system |
| `ld-linux-x86-64`, `ld-linux-aarch64`, `linux-vdso` | the dynamic loader and the kernel's system-call page | they start the program |
| `libnrt` | the Neuron runtime: device memory, loading the engine's own compiled kernels (NEFF files) onto the NeuronCores and running them, tensors in and out | the driver and runtime layer: there is no other way to the NeuronCores, and it brings no kernels of its own. It loads its collectives library (communication between NeuronCores) itself; that is allowed for now, see "Open questions" |

| Refused | What it is | Why |
|---|---|---|
| NxD Inference (`neuronx_distributed_inference`), `libneuronxla`, torch-neuronx, `libtorch` | Neuron's inference runtime, its XLA bridge and PyTorch | they would compute the model |
| vLLM, `libxla`, JAX, TensorFlow, `libonnxruntime` | frameworks and runtimes | they would compute the model |
| `libpython` | the Python interpreter | the engine must be self-contained |

The NKI compiler (`neuronx-cc`) runs at build time only: it compiles the engine's own kernel source to NEFF files,
which the executable embeds. The kernels are the engine's source; kernels copied from the open-source NKI library
become the engine's own, as for copied source anywhere ("Code compiled into the executable"). The same compiler
also compiles whole model graphs (from torch-neuronx, NxD Inference or JAX), and a NEFF made that way would pass the
check, since the executable still links only libnrt; it is refused all the same, like a NEFF taken from the
reference's compile cache: every NEFF is compiled from the engine's own kernel source in the clean build. The build
script, published with the source, shows which it is.

## NVIDIA CUDA GPUs (`linux-cuda`)

Prerequisite support only: no built-in reference and no model or GPU performance
validation. The native check reads ELF program headers (including executables
without section tables), checks the host architecture and executable entry point,
and allows only these direct `DT_NEEDED` dependencies. It does not execute the
candidate. Scripts, nonexecutables, dependency filters, unknown libraries and
nonstandard program interpreters are refused. Static code and `dlopen` behavior
still require source review; this check cannot prove a whole program is compliant.

| Allowed | What it does | Why it is allowed |
|---|---|---|
| `libc`, `libm`, `libdl`, `libpthread`, `librt`, `libutil`, `libresolv`, `libatomic`, `libgcc_s`, `libstdc++` | C and C++ runtimes | operating system and language runtime |
| `ld-linux-x86-64`, `ld-linux-aarch64`, `linux-vdso` | dynamic loader and kernel interface | program startup |
| `libcuda`, `libcudart` | allocation, transfer, loading and launching own kernels | CUDA driver and runtime |
| `libnvrtc`, `libnvrtc-builtins`, `libnvJitLink`, `libnvfatbin` | compile, link and package own device kernels | CUDA compilation runtime |
| `libnvidia-ptxjitcompiler`, `libnvidia-fatbinaryloader` | driver's kernel compilation and loading | CUDA driver layer |
| `libnvidia-ml` | device telemetry | no model arithmetic |
| `libz`, `libnuma`, `libelf` | compression, memory placement and ELF parsing | utilities without model arithmetic |
| `libnccl` | GPU communication | provisionally allowed as described in Open questions |

cuBLAS, cuBLASLt, cuDNN, TensorRT, cuSPARSE, cuSOLVER, cuFFT, cuRAND, Python,
PyTorch, vLLM and other numerical or inference libraries are outside this allowlist.
An engine may adapt licensed kernel source and compile it into its own executable.
FP8 and FP4 format support must be checked on the actual architecture and toolkit.

## Alibaba PPU (`linux-ppu`)

No built-in reference: a task names its own validated reference command. The PPU SDK presents the accelerator
through a CUDA-compatible driver, runtime and compilation layer, so an engine here is an ordinary host ELF
executable and the check is the same one `linux-cuda` uses: the direct `DT_NEEDED` dependencies, read from the
program headers without executing the candidate. A library is named by its file name up to `.so`.

Observed on a PPU-ZW810E with the SDK's `nvcc` 12.8: native engines written in CUDA C++ and built with
`-cudart static` link only `libstdc++`, `libgcc_s` and `libc`, pass this check, and run in the clean engine
environment (no library path, no SDK variables); the statically linked runtime finds the driver itself.

The SDK ships numerical libraries of its own next to that layer, twice over: under PPU names (`libacblas`,
`libacblasLt`, `libacdnn` and the rest of the `libac*` family: GEMM, convolution, FFT, solvers, random numbers)
and, in its CUDA-compatible directory, under CUDA names (`libcublas`, for example). Both sets are outside the
allowlist, for the reason cuBLAS and cuDNN are outside it on `linux-cuda`: they would compute the model. A CUDA
name is not a free pass here; what the library does is.

| Allowed | What it does | Why it is allowed |
|---|---|---|
| `libc`, `libm`, `libdl`, `libpthread`, `librt`, `libutil`, `libresolv`, `libatomic`, `libgcc_s`, `libstdc++` | the C and C++ runtimes | the operating system |
| `ld-linux-x86-64`, `ld-linux-aarch64`, `linux-vdso` | the dynamic loader and the kernel's system-call page | they start the program |
| `libcuda`, `libcudart` | the SDK's driver and runtime layer: device memory, loading the engine's own kernels and launching them | the driver and runtime layer: there is no other way to the device, and it brings no kernels of its own |
| `libnvrtc` | compiles the engine's own kernel source at run time | the runtime layer: it compiles the engine's kernels and brings none |
| `libz`, `libnuma`, `libelf` | compression, memory placement and reading ELF files, for the runtime layer | utilities; no arithmetic on the model |

| Refused | What it is | Why |
|---|---|---|
| `libacblas`, `libacblasLt`, `libacsolver`, `libacfft`, `libacrand` | the SDK's matrix multiplication, solvers, transforms and random numbers | precompiled numerical kernels |
| `libacdnn` | the SDK's neural-network kernels | precompiled numerical kernels |
| `libcublas` and the SDK's other CUDA-named numerical libraries | the same kind of kernels under CUDA names, in the SDK's CUDA-compatible directory | precompiled numerical kernels; the name is not what decides |
| `libtorch`, `libc10`, `libtriton`, `libvllm`, `libpython` | frameworks, compilers and runtimes | they would compute the model |

The allowlist is deliberately narrower than the SDK's library directory would suggest: a name joins it when a build
on the device shows the engine links it directly and it passes the three questions above, not before. A missing name
fails the build with that name, which is the safe direction. Two consequences of that rule as it stands: only
`libnvrtc` is listed, not `libnvrtc-builtins`, which an engine does not link directly; and the PPU collectives
library (`libpccl`) is absent, because PPU support has no multi-device evidence yet — see "Open questions".

## Code compiled into the executable

A library linked statically, a Rust crate or code copied from another project becomes part of the executable and
does not appear in the list the check reads. That is allowed: it is the engine's source, published with it, and the
coding sessions can change it for this model (a crate that parses safetensors, kernels adapted from MLX, a header-only
template library). A framework compiled in the same way still breaks the rule, though the check cannot see it; the
published source shows it.

## A library that is not on the list

The build is refused with the library's name, and the session sees why. If the library passes the three questions
(for example a new system library after an operating-system update), add it to the platform's `ALLOWED` and to its
table here in the same change; `tests/test_platforms.py` keeps the two equal.

## Adding a platform

A platform module defines `ALLOWED` and a `native_problem` that refuses every library outside it (an allow-list, never
a list of refused names: a list of refused names misses the ones nobody thought of). Its pull request adds a section
here with an "Allowed" table, what each library does and why it passes the three questions, and the libraries it
refuses. CONTRIBUTING.md has the rest of the interface.

## Open questions

- **Communication between GPUs** (RCCL on AMD, NCCL on NVIDIA, PCCL on PPU, libnrt's collectives on Trainium). Their collectives compute on the model's activations
  (an all-reduce sums them), and specialized communication has room in decode, where the messages are small and can
  be fused with the next step. They are allowed for now, to be decided when an engine needs several GPUs.
