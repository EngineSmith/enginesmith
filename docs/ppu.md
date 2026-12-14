# Alibaba PPU support

The `linux-ppu` platform module judges native engines on Linux hosts with Alibaba PPU accelerators and the PPU
SDK. It has no built-in reference and no engine skill backend: a task names an externally validated reference
command, and the engine's skill comes from the task.

## Identification

The PPU SDK installs its telemetry tool under the name `nvidia-smi`, so a PPU host also satisfies
`linux-cuda`. `linux-ppu` is asked first and claims a host only when telemetry names a PPU device; a device that
is not a PPU is refused, so neither module claims the other's hardware. An installed SDK alone is not a usable
device: `doctor` reports a problem when no PPU is selected.

## Device selection

Select devices with exact full UUIDs in `ENGINESMITH_PPU_UUIDS`, within any inherited `CUDA_VISIBLE_DEVICES`
restriction. Both evaluation arms receive the same selected UUIDs, in the same order, with
`CUDA_DEVICE_ORDER=PCI_BUS_ID`. Numeric `CUDA_VISIBLE_DEVICES` values are accepted only with that ordering set
explicitly. Empty visibility, unknown or repeated identifiers, abbreviated UUIDs and partitioned devices are
refused. Nothing else from the host's environment reaches an engine, and the reference command gets the same
clean environment: a reference that needs the host's Python stack or library path sets them itself, for example
in a wrapper script the task names as `[reference] command`.

## Native engines

`doctor` requires the SDK at `/usr/local/PPU_SDK`, its `nvcc` on `PATH` and a C++ compiler. The SDK's `nvcc`
compiles CUDA source into an ordinary host ELF executable. The native check reads its direct dependencies without
executing it and accepts only the libraries in the "Alibaba PPU" table of [libraries.md](libraries.md): the C and
C++ runtimes and the SDK's CUDA-compatible driver, runtime and compilation layer. The SDK's numerical libraries
are refused under their PPU names and under the CUDA names the SDK also ships them as.

Observed on one PPU-ZW810E (SDK `nvcc` 12.8): engines built with `-cudart static` link only `libstdc++`,
`libgcc_s` and `libc`, and run in the clean engine environment. An engine that links the runtime dynamically
relies on the system loader configuration to find it, because engines run with no library path.

### What the native check covers, and what it does not

The check (`native_problem`, using `linux_cuda.needed_libraries`) reads the one file named by `[build] executable`
after the build, which is the file the harness copies into the round and runs. It never executes it. It covers:

- the file is a 64-bit little-endian ELF executable (`ET_EXEC` or a position-independent `ET_DYN`) for the host's
  architecture, with a valid program-header table and an entry point inside an executable load segment; scripts,
  wrappers and truncated files are refused. Only program headers are read, so executables without section tables
  are handled;
- a program interpreter, if present, is the system glibc loader at a standard system library location;
- every direct dependency (`DT_NEEDED`) in the dynamic segment: the name is cut at `.so`, any version suffix is
  ignored, and the rest must be in `ALLOWED`. A dependency given as a path is refused, as are dependency filters
  (`DT_FILTER`, `DT_AUXILIARY`) and a malformed or unterminated dynamic segment. An executable with no dynamic segment
  (fully static) has no dependencies to check and passes.

It does not cover:

- **transitive dependencies**: what an allowed library itself links or loads is not read;
- **`dlopen` at run time**, and anything else the program does when it runs, such as starting another program;
- **statically linked code**: a library linked into the executable does not appear in `DT_NEEDED`; the published
  source and build script show it (see "Code compiled into the executable" in [libraries.md](libraries.md));
- **which file the loader resolves**: `DT_RPATH` and `DT_RUNPATH` (including `$ORIGIN`) are not read, and a
  dependency is judged by its name, not its path or contents. The engine's clean environment carries no
  `LD_LIBRARY_PATH` or `LD_PRELOAD`, so the executable's own search paths and the system loader configuration decide
  which file of an allowed name is loaded;
- **the contents of allowed libraries**, and whether a library of an allowed name is the SDK's;
- **other files** the build leaves behind (kernels, data, other executables) that the engine might read at run time.

Like `linux-cuda`'s, it is a guard against linking a framework or numerical library by accident, not a proof that a
whole program is compliant.

## Memory and the watchdog

`memory_bytes` is the selected devices' memory; the host's memory ceiling is reported separately. The memory
budget is 85% of the smallest selected device's free memory times the device count, assuming balanced sharding;
it does not prove that a shard, its workspace and KV cache fit. The watchdog treats a selected device above 98%
used, host available memory below 3% of its ceiling (in a container, the cgroup limit when it is lower), and lost
device telemetry as critical.

## What has and has not been checked

CPU tests cover telemetry parsing, selection, the watchdog and the native check with telemetry in the device's
format (synthetic identifiers) and synthetic executables; they are not device evidence. On one PPU-ZW810E, an
EngineSmith run of a native Qwen3-0.6B engine (CUDA C++, built with the SDK's `nvcc`, judged against a PyTorch
reference command) built, passed the native check and the correctness gates, and was accepted over several rounds.
Multi-device runs (tensor parallelism, the PPU collectives library) have not been checked.
