"""Alibaba PPU accelerators on Linux, through the PPU SDK's CUDA-compatible layer.

Native engines (`[engine] native = true`) are checked here; there is no built-in reference, so a task names its
own validated `[reference] command`. The SDK's `nvcc` compiles CUDA source into an ordinary host ELF executable;
with its runtime linked statically (`-cudart static`), such an engine needs only the C and C++ runtimes and runs
in the clean environment `engine_environment()` gives it, with no library path and no SDK variables.

A PPU host also answers `nvidia-smi` (the SDK installs its telemetry tool under that name), so
`linux_cuda.supported()` is true here too and claims the machine; its telemetry query then fails, because the
tool has no `compute_cap` property, and the host is reported as a CUDA machine whose driver is broken. This
module is listed before it in PLATFORMS, and refuses every device whose reported name is not a PPU, so neither
module claims the other's hardware. The device is identified positively, by telemetry, never by the SDK
directory alone: an installed SDK is not a usable accelerator.

Telemetry is read with the bounded CSV query `linux_cuda` uses, minus `compute_cap`. Malformed or missing
telemetry fails closed. The native check reuses `linux_cuda.needed_libraries` (ELF program headers, never
executing the candidate) with this platform's own allowlist: the SDK's CUDA-compatible driver and runtime
layer, and none of its numerical libraries, which it ships under both CUDA and PPU names.
"""
from __future__ import annotations

import csv
import os
import platform
import re
import shutil
import struct
import subprocess
from pathlib import Path

NAME = 'linux-ppu'
DEFAULT_REFERENCE = None
ROOT = Path('/')
SDK = Path('/usr/local/PPU_SDK')
# The libraries an engine may link (docs/libraries.md, "Alibaba PPU"): the C and C++ runtimes, the loader,
# utilities that do no arithmetic on the model, and the SDK's CUDA-compatible driver, runtime and kernel
# compilation layer. The SDK's numerical libraries are outside it, under their PPU names (libacblas,
# libacblasLt, libacdnn, libacfft, libacsolver, libacrand) and under the CUDA names it also ships them as
# (libcublas, for example).
ALLOWED = {'libc', 'libm', 'libdl', 'libpthread', 'librt', 'libutil', 'libresolv', 'libatomic', 'libgcc_s',
           'libstdc++', 'ld-linux-x86-64', 'ld-linux-aarch64', 'linux-vdso', 'libz', 'libnuma', 'libelf',
           'libcuda', 'libcudart', 'libnvrtc'}
PPU_FIELDS = 'index,uuid,pci.bus_id,name,memory.total,memory.used,driver_version,mig.mode.current'
DEVICE_NAME = re.compile(r'PPU[- ]', re.I)

TELEMETRY_TIMEOUT_SECONDS = 20.0


def _run(argv, timeout=TELEMETRY_TIMEOUT_SECONDS) -> str | None:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def parse_ppus(text: str) -> list[dict]:
    """Parse the fixed PPU telemetry query. Missing, malformed or non-PPU telemetry fails closed."""
    devices = []
    for row in csv.reader(text.splitlines(), skipinitialspace=True):
        if len(row) != 8:
            raise ValueError('PPU telemetry needs all eight requested fields')
        index, uuid, bus, name, total, used, driver, mig = (x.strip() for x in row)
        if not DEVICE_NAME.match(name):
            raise ValueError(f'telemetry reports {name!r}, which is not a PPU device')
        if not re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', uuid):
            raise ValueError('PPU telemetry has no complete device UUID')
        if not re.fullmatch(r'[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]', bus):
            raise ValueError('PPU telemetry has an invalid PCI bus identifier')
        if not index.isdigit() or not total.isdigit() or not used.isdigit() or int(total) <= 0:
            raise ValueError('PPU telemetry has invalid device or memory values')
        if int(used) > int(total):
            raise ValueError('PPU telemetry has invalid memory use')
        if not driver or driver in ('[N/A]', 'N/A'):
            raise ValueError('PPU telemetry has no driver version')
        if mig.lower() not in ('disabled', '[n/a]', 'n/a', 'not supported'):
            raise ValueError('PPU telemetry reports a partitioned device; partitioning is unsupported')
        domain, bus_number, device = bus.lower().split(':')
        devices.append({'index': int(index), 'uuid': uuid,
                        'pci_bus': f'{int(domain, 16):08x}:{bus_number}:{device}', 'name': name,
                        'vram_total': int(total) << 20, 'vram_used': int(used) << 20, 'driver': driver})
    if len({d['uuid'] for d in devices}) != len(devices) or len({d['pci_bus'] for d in devices}) != len(devices):
        raise ValueError('PPU telemetry lists duplicate devices')
    return sorted(devices, key=lambda d: d['pci_bus'])


def _devices() -> list[dict]:
    text = _run(['nvidia-smi', f'--query-gpu={PPU_FIELDS}', '--format=csv,noheader,nounits'])
    if text is None:
        raise ValueError('the PPU telemetry tool cannot report the required device telemetry')
    return parse_ppus(text) if text else []


def _select(devices: list[dict], value: str | None) -> list[dict]:
    """Apply one CUDA_VISIBLE_DEVICES-style selection; the SDK's runtime reads the CUDA variables."""
    if value is None:
        return devices
    if not value.strip() or value.strip() == '-1':
        return []
    chosen = []
    for token in (t.strip() for t in value.split(',')):
        if token.isdigit():
            if os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
                raise ValueError('a numeric device selection requires CUDA_DEVICE_ORDER=PCI_BUS_ID; use full UUIDs')
            match = devices[int(token):int(token) + 1]
        else:
            match = [d for d in devices if d['uuid'] == token]
        if len(match) != 1 or match[0] in chosen:
            raise ValueError('device selection contains an unknown, abbreviated, repeated or unavailable UUID/index')
        chosen.extend(match)
    return chosen


def visible_ppus() -> list[dict]:
    devices = _select(_devices(), os.environ.get('CUDA_VISIBLE_DEVICES'))
    return _select(devices, os.environ.get('ENGINESMITH_PPU_UUIDS'))


def supported() -> bool:
    return platform.system() == 'Linux' and bool(shutil.which('ppu-smi') or SDK.is_dir())


def _read(path: str) -> str | None:
    try:
        return (ROOT / path).read_text().strip()
    except OSError:
        return None


def _host_memory() -> tuple[int | None, int | None]:
    """Host total and available bytes. PPU jobs run in containers, where /proc/meminfo may report the whole
    node: a cgroup memory limit, when it is lower, is the real ceiling. A ceiling whose current use cannot be
    read leaves the available figure unknown rather than guessed."""
    rows = (_read('proc/meminfo') or '').splitlines()
    info = {parts[0].rstrip(':'): int(parts[1]) * 1024 for row in rows
            if len(parts := row.split()) >= 2 and parts[1].isdigit()}
    total = info.get('MemTotal')
    available = info.get('MemAvailable', total)
    for limit, current in (('sys/fs/cgroup/memory.max', 'sys/fs/cgroup/memory.current'),
                           ('sys/fs/cgroup/memory/memory.limit_in_bytes', 'sys/fs/cgroup/memory/memory.usage_in_bytes')):
        text = _read(limit)
        if text is None or not text.isdigit():
            continue
        if total is None or int(text) < total:
            total, usage = int(text), _read(current)
            available = max(total - int(usage), 0) if usage is not None and usage.isdigit() else None
        break
    return total, min(available, total) if available is not None and total is not None else available


def machine() -> dict:
    error = None
    try:
        devices = visible_ppus()
    except ValueError as exc:
        devices, error = [], str(exc)
    nvcc = shutil.which('nvcc')
    version = _run([nvcc, '--version']) if nvcc else None
    match = re.search(r'release (\S+),', version or '')
    total, _ = _host_memory()
    return {'platform': NAME, 'os': f'Linux {platform.release()}', 'arch': platform.machine(),
            'chip': platform.processor() or None,
            'accelerator': ', '.join(dict.fromkeys(d['name'] for d in devices)) or None, 'accelerator_cores': None,
            'visible_ppus': len(devices), 'ppu_uuids': [d['uuid'] for d in devices], 'ppus': devices,
            'memory_bytes': sum(d['vram_total'] for d in devices) if devices else None,
            'balanced_tp_memory_bytes': min(d['vram_total'] for d in devices) * len(devices) if devices else None,
            'vram_used_bytes': sum(d['vram_used'] for d in devices) if devices else None,
            'host_memory_bytes': total, 'selection_error': error,
            'driver': devices[0]['driver'] if devices else None,
            'sdk': str(SDK) if SDK.is_dir() else None,
            'toolchain': {'nvcc': nvcc, 'cxx': shutil.which('c++') or shutil.which('g++'),
                          'cuda': match.group(1) if match else None, 'ppu_smi': shutil.which('ppu-smi')}}


def checks(facts: dict) -> tuple[list[str], list[str]]:
    problems = []
    if facts.get('selection_error'):
        problems.append(facts['selection_error'])
    if not facts.get('visible_ppus'):
        problems.append('No PPU device is selected.')
    if not facts['sdk']:
        problems.append(f'The PPU SDK is not installed at {SDK}.')
    if not facts['toolchain']['nvcc']:
        problems.append("nvcc is not on PATH: the PPU SDK's CUDA-compatible toolchain is required.")
    if not facts['toolchain']['cxx']:
        problems.append('A native C++ compiler is not on PATH.')
    notes = ['PPU support has no built-in reference: use an externally validated reference.command.',
             'Native engines are checked against the PPU allowlist (docs/libraries.md): the SDK\'s driver, runtime '
             'and compilation layer, none of its numerical libraries.',
             'Both arms receive the same selected device UUIDs; the reference command must implement the declared '
             'TP degree.',
             'An engine links the SDK through its CUDA-compatible layer; the loader must already resolve those '
             'libraries, because engines run with a clean environment.',
             'Balanced-TP device-memory estimates do not prove each shard, workspace and KV cache fits.',
             'CPU tests provide no model correctness, format support or device performance evidence.']
    return problems, notes


def memory_budget() -> int | None:
    """85% of the smallest selected device's free memory times the device count: balanced TP only."""
    try:
        devices = visible_ppus()
    except ValueError:
        return None
    return int(min(d['vram_total'] - d['vram_used'] for d in devices) * len(devices) * .85) if devices else None


def memory_critical() -> bool:
    """Host available memory below 3% of its ceiling, any selected device above 98%, or lost telemetry."""
    total, available = _host_memory()
    if total and available is not None and available < total * .03:
        return True
    try:
        devices = visible_ppus()
    except ValueError:
        return True
    return not devices or any(d['vram_used'] > d['vram_total'] * .98 for d in devices)


def engine_environment(engine_cores: int | None = None) -> dict:
    """The devices a process may use, identically for both arms. Nothing of the host's environment is passed
    through: the SDK's own settings are the machine's, not the run's."""
    devices = visible_ppus()
    if not devices or engine_cores is not None and engine_cores > len(devices):
        raise ValueError('the PPU selection has fewer devices than the declared tensor-parallel degree')
    return {'CUDA_VISIBLE_DEVICES': ','.join(d['uuid'] for d in devices), 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}


def keep_awake() -> subprocess.Popen | None:
    return None  # servers do not sleep


def native_problem(path: Path) -> str | None:
    """None when path is an ELF executable for this host whose direct dependencies (DT_NEEDED) are all in
    ALLOWED. The ELF reader is `linux_cuda`'s: the SDK's toolchain emits ordinary host ELF executables."""
    from enginesmith.platforms.linux_cuda import needed_libraries
    try:
        libraries = needed_libraries(Path(path).read_bytes())
    except (OSError, ValueError, struct.error, UnicodeDecodeError) as exc:
        return str(exc)
    for library in libraries:
        match = re.fullmatch(r'([^/]+)\.so(?:\.[0-9]+)*', library)
        if not match or match[1] not in ALLOWED:
            return f'links {library}, outside the PPU SDK runtime library allowlist (docs/libraries.md)'
    return None
