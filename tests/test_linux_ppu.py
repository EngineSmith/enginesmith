"""CPU tests using PPU telemetry in the format the device reports, with synthetic identifiers, and synthetic ELF
bytes; these are not device evidence."""
import importlib
import struct
import subprocess

import pytest

from enginesmith import platforms, protocol
from enginesmith.platforms import linux_ppu as ppu
from test_linux_cuda import elf

# One line per device, in the field order of ppu.PPU_FIELDS and the format a PPU-ZW810E host reports it in
# (upper-case PCI hex included); the identifiers and the driver version are synthetic.
RECORDED = '0, GPU-00000000-0000-0000-0000-0000000000aa, 00000000:1A:00.0, PPU-ZW810E, 98304, 2, 0.0.0-000000, Disabled'


def uuid(n):
    return f'GPU-00000000-0000-0000-0000-{n:012x}'


def telemetry(count=1, used=None, mig='Disabled', name='PPU-ZW810E'):
    return '\n'.join(f'{count - 1 - n}, {uuid(n)}, 00000000:{n + 5:02x}:00.0, {name}, 98304, '
                     f'{(used or {}).get(n, 2)}, 0.0.0-000000, {mig}' for n in reversed(range(count)))


@pytest.fixture
def node(tmp_path, monkeypatch):
    (tmp_path / 'proc').mkdir()
    (tmp_path / 'proc/meminfo').write_text('MemTotal: 100000 kB\nMemAvailable: 50000 kB\n')
    monkeypatch.setattr(ppu, 'ROOT', tmp_path)
    monkeypatch.setattr(ppu, 'SDK', tmp_path / 'usr/local/PPU_SDK')
    (tmp_path / 'usr/local/PPU_SDK').mkdir(parents=True)
    monkeypatch.setattr(ppu, '_run', lambda argv, timeout=20: telemetry() if argv[0] == 'nvidia-smi' else None)
    monkeypatch.setattr(ppu.platform, 'system', lambda: 'Linux')
    monkeypatch.setattr(ppu.platform, 'machine', lambda: 'x86_64')
    monkeypatch.setattr(ppu.shutil, 'which', lambda executable: f'/usr/local/PPU_SDK/bin/{executable}')
    for name in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'ENGINESMITH_PPU_UUIDS'):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def test_the_recorded_device_is_described_from_its_own_telemetry(node, monkeypatch):
    monkeypatch.setattr(ppu, '_run', lambda argv, timeout=20: RECORDED if argv[0] == 'nvidia-smi' else None)
    facts = ppu.machine()
    assert facts['platform'] == 'linux-ppu' and facts['accelerator'] == 'PPU-ZW810E'
    assert facts['visible_ppus'] == 1 and facts['driver'] == '0.0.0-000000'
    assert facts['ppus'][0]['pci_bus'] == '00000000:1a:00.0'  # the tool reports upper-case hex
    assert facts['memory_bytes'] == 98304 * 2**20 and facts['balanced_tp_memory_bytes'] == facts['memory_bytes']
    # The device's memory, not the host's: the host ceiling is reported on its own.
    assert facts['host_memory_bytes'] == 100000 * 1024 and facts['memory_bytes'] != facts['host_memory_bytes']
    assert ppu.memory_budget() == int((98304 - 2) * 2**20 * .85)
    assert not ppu.memory_critical() and ppu.checks(facts)[0] == []


def test_a_host_with_no_device_or_no_sdk_cannot_run(node, monkeypatch):
    monkeypatch.setattr(ppu, '_run', lambda argv, timeout=20: '' if argv[0] == 'nvidia-smi' else None)
    problems, _ = ppu.checks(ppu.machine())
    assert any('No PPU device is selected' in problem for problem in problems)
    assert ppu.memory_budget() is None and ppu.memory_critical()
    monkeypatch.setattr(ppu, 'SDK', node / 'usr/local/absent')
    assert any('PPU SDK is not installed' in problem for problem in ppu.checks(ppu.machine())[0])
    assert ppu.machine()['sdk'] is None


def test_an_nvidia_gpu_is_not_claimed_as_a_ppu(node, monkeypatch):
    monkeypatch.setattr(ppu, '_run', lambda argv, timeout=20: telemetry(name='NVIDIA H800'))
    facts = ppu.machine()
    assert 'not a PPU device' in facts['selection_error'] and facts['visible_ppus'] == 0
    assert any('not a PPU device' in problem for problem in ppu.checks(facts)[0])
    assert ppu.memory_budget() is None and ppu.memory_critical()


def test_the_ppu_module_is_asked_before_the_cuda_module(node, monkeypatch):
    """A PPU host answers nvidia-smi, so linux_cuda.supported() is true here as well."""
    cuda = importlib.import_module('enginesmith.platforms.linux_cuda')
    monkeypatch.setattr(cuda, 'ROOT', node)
    monkeypatch.setattr(cuda.platform, 'system', lambda: 'Linux')
    monkeypatch.setattr(cuda.shutil, 'which', lambda executable: '/usr/bin/nvidia-smi')
    assert ppu.supported() and cuda.supported()
    order = platforms.PLATFORMS.index
    assert order('enginesmith.platforms.linux_ppu') < order('enginesmith.platforms.linux_cuda')
    assert order('enginesmith.platforms.linux_cuda') < order('enginesmith.platforms.generic')


def test_the_cuda_telemetry_query_cannot_describe_a_ppu(node):
    """Why the module queries its own fields: the PPU tool has no compute_cap property, so linux_cuda's
    nine-field query fails there and the host would be reported as a CUDA machine with broken telemetry."""
    cuda = importlib.import_module('enginesmith.platforms.linux_cuda')
    assert 'compute_cap' in cuda.GPU_FIELDS and 'compute_cap' not in ppu.PPU_FIELDS
    with pytest.raises(ValueError, match='nine'):
        cuda.parse_gpus(RECORDED)


def test_an_installed_sdk_alone_identifies_the_platform_but_never_a_usable_device(node, monkeypatch):
    monkeypatch.setattr(ppu.shutil, 'which', lambda executable: None)
    assert ppu.supported()  # the SDK directory is there
    monkeypatch.setattr(ppu, '_run', lambda argv, timeout=20: '')
    assert ppu.machine()['visible_ppus'] == 0 and ppu.checks(ppu.machine())[0]
    monkeypatch.setattr(ppu.platform, 'system', lambda: 'Darwin')
    assert not ppu.supported()


def test_lost_or_timed_out_telemetry_fails_closed(node, monkeypatch):
    monkeypatch.setattr(ppu, '_run', lambda argv, timeout=20: None)
    assert ppu.machine()['selection_error'] and ppu.memory_critical() and ppu.memory_budget() is None
    with pytest.raises(ValueError):
        ppu.engine_environment()

    def raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired('nvidia-smi', 20)

    monkeypatch.setattr(ppu.subprocess, 'run', raise_timeout)
    assert ppu._run(['nvidia-smi']) is None


@pytest.mark.parametrize('text', ['bad row', RECORDED.replace('98304', '0'), RECORDED.replace('98304, 2', '2, 98304'),
                                  RECORDED.replace('98304', '[N/A]'), RECORDED.replace('0.0.0-000000', 'N/A'),
                                  RECORDED.replace('Disabled', 'Enabled'), RECORDED.replace('GPU-00000000', 'PPU-0000'),
                                  RECORDED.replace('00000000:1A:00.0', '1A:00.0'),
                                  RECORDED + '\n' + RECORDED])
def test_malformed_telemetry_and_partitioned_devices_are_refused(text):
    with pytest.raises(ValueError):
        ppu.parse_ppus(text)


def test_both_arms_receive_the_same_selected_uuids(node, monkeypatch, tmp_path):
    monkeypatch.setattr(ppu, '_run', lambda argv, timeout=20: telemetry(count=4))
    monkeypatch.setattr(platforms, 'current', lambda: ppu)
    chosen = ','.join(uuid(n) for n in (2, 0))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', chosen)
    reference = protocol.engine_environment(tmp_path / 'reference')
    candidate = protocol.engine_environment(tmp_path / 'candidate', engine_cores=2)
    for arm in (reference, candidate):
        assert arm['CUDA_VISIBLE_DEVICES'] == chosen and arm['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
        assert arm['HF_HUB_OFFLINE'] == '1'
    # Nothing of the host's environment reaches the engine.
    monkeypatch.setenv('PPU_RUNTIME_FLAGS', 'x')
    monkeypatch.setenv('ALIBABA_CLOUD_ACCESS_KEY_ID', 'secret')
    assert set(ppu.engine_environment()) == {'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER'}
    with pytest.raises(ValueError, match='fewer devices'):
        ppu.engine_environment(3)


def test_device_selection_is_explicit_and_cannot_be_widened(node, monkeypatch):
    monkeypatch.setattr(ppu, '_run', lambda argv, timeout=20: telemetry(count=4))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '3,0')
    with pytest.raises(ValueError, match='PCI_BUS_ID'):
        ppu.visible_ppus()
    monkeypatch.setenv('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    assert [d['uuid'] for d in ppu.visible_ppus()] == [uuid(3), uuid(0)]
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', uuid(1))
    monkeypatch.setenv('ENGINESMITH_PPU_UUIDS', uuid(2))
    with pytest.raises(ValueError, match='unavailable'):
        ppu.visible_ppus()
    monkeypatch.setenv('ENGINESMITH_PPU_UUIDS', uuid(1))
    assert ppu.engine_environment(1)['CUDA_VISIBLE_DEVICES'] == uuid(1)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    assert ppu.machine()['visible_ppus'] == 0


@pytest.mark.parametrize('selection', ['GPU-00000000', f'{uuid(1)},{uuid(1)}', '9', '0,', 'invalid'])
def test_invalid_or_ambiguous_selection_fails_closed(node, monkeypatch, selection):
    monkeypatch.setattr(ppu, '_run', lambda argv, timeout=20: telemetry(count=4))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', selection)
    monkeypatch.setenv('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    assert ppu.machine()['selection_error']
    assert ppu.memory_budget() is None and ppu.memory_critical()


def test_the_watchdog_reads_the_container_ceiling_and_the_device(node, monkeypatch):
    monkeypatch.setattr(ppu, '_run', lambda argv, timeout=20: telemetry(count=2, used={1: 98303}))
    assert ppu.memory_critical()  # the second device, not only the first
    assert ppu.memory_budget() == int(2**20 * 2 * .85)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', uuid(0))
    assert not ppu.memory_critical()  # only selected devices govern this run
    cgroup = node / 'sys/fs/cgroup'
    cgroup.mkdir(parents=True)
    (cgroup / 'memory.max').write_text('40000000\n')
    (cgroup / 'memory.current').write_text('39500000\n')
    assert ppu.machine()['host_memory_bytes'] == 40000000  # not /proc/meminfo's whole-node figure
    assert ppu.memory_critical()
    (cgroup / 'memory.current').write_text('1000000\n')
    assert not ppu.memory_critical()
    (cgroup / 'memory.current').unlink()  # a ceiling whose use cannot be read: unknown, not assumed healthy
    assert ppu.machine()['host_memory_bytes'] == 40000000 and ppu._host_memory()[1] is None
    assert not ppu.memory_critical()
    (cgroup / 'memory.max').write_text('max\n')
    assert ppu.machine()['host_memory_bytes'] == 100000 * 1024


def test_unreadable_memory_sources_leave_the_facts_null_rather_than_zero(node, monkeypatch):
    (node / 'proc/meminfo').write_text('MemTotal: not-a-number\n')
    assert ppu.machine()['host_memory_bytes'] is None
    assert not ppu.memory_critical()  # an unknown host ceiling is not a reason to kill engines
    (node / 'proc/meminfo').unlink()
    assert ppu.machine()['host_memory_bytes'] is None


def test_a_native_engine_may_link_only_the_sdk_runtime_layer(node, tmp_path):
    engine = tmp_path / 'engine'
    libraries = ['libc.so.6', 'libcudart.so.12', 'libstdc++.so.6', 'libnvrtc.so.12']
    engine.write_bytes(elf(libraries))
    assert ppu.native_problem(engine) is None
    # A real build by the SDK's own nvcc needs only libc: the toolchain links its runtime statically by default.
    engine.write_bytes(elf(['libc.so.6']))
    assert ppu.native_problem(engine) is None
    for library in ('libacblas.so', 'libacblasLt.so', 'libacdnn.so', 'libacfft.so', 'libacsolver.so',
                    'libcublas.so.12', 'libtorch.so',
                    'libpython3.12.so.1.0', 'libtriton.so', 'libpccl.so.1', 'libunknown.so', '/tmp/libc.so.6'):
        engine.write_bytes(elf(libraries + [library]))
        problem = ppu.native_problem(engine)
        assert problem and library in problem, library


def test_a_native_engine_built_on_the_device_passes_the_check(node, tmp_path):
    # The direct dependencies of the CUDA C++ engines an EngineSmith run built on a PPU-ZW810E with the SDK's nvcc
    # 12.8 and -cudart static: the runtime is inside the executable and finds the driver itself.
    engine = tmp_path / 'engine'
    engine.write_bytes(elf(['libstdc++.so.6', 'libgcc_s.so.1', 'libc.so.6']))
    assert ppu.native_problem(engine) is None
    # The same engine linked against the SDK's GEMM under either name is not native.
    for library in ('libcublas.so.12', 'libacblas.so'):
        engine.write_bytes(elf(['libstdc++.so.6', 'libgcc_s.so.1', 'libc.so.6', library]))
        assert library in ppu.native_problem(engine)


def test_a_native_task_is_briefed_with_the_ppu_allowlist(node, model_dir, monkeypatch):
    from enginesmith import brief
    from enginesmith.task import load_task
    monkeypatch.setenv('CLAUDECODE', '1')
    monkeypatch.setattr(brief, 'current', lambda: ppu)
    path = node / 'task.toml'
    path.write_text(f'name = "m"\n[model]\npath = "{model_dir.name}"\n[reference]\ncommand = ["reference"]\n'
                    '[engine]\nnative = true\n')
    text = brief.contract(load_task(path), 'generate', 'an empty project')
    assert f'(here: {", ".join(sorted(ppu.ALLOWED, key=str.lower))})' in text
    assert 'libacblas,' not in text and 'libcublas,' not in text


@pytest.mark.parametrize('data', [b'#!/bin/sh\nexec python3 engine.py\n', b'\x7fELF', elf(machine=183),
                                  elf(kind=1), elf(entry=0), elf(['libc.so.6'], terminate=False), elf()[:500]])
def test_scripts_wrappers_and_malformed_executables_are_refused(node, tmp_path, data):
    engine = tmp_path / 'engine'
    engine.write_bytes(data)
    assert ppu.native_problem(engine)
    assert ppu.native_problem(tmp_path / 'absent')


def test_the_module_keeps_the_platform_contract(node):
    assert ppu.DEFAULT_REFERENCE is None and ppu.keep_awake() is None
    assert isinstance(ppu.ALLOWED, set) and 'libacblas' not in ppu.ALLOWED and 'libcudart' in ppu.ALLOWED
    _, notes = ppu.checks(ppu.machine())
    assert any('no built-in reference' in note for note in notes)
    assert any('Native engines' in note and 'docs/libraries.md' in note for note in notes)
    assert any('CPU tests' in note for note in notes)


def test_the_elf_reader_is_shared_with_the_cuda_platform(node, tmp_path):
    cuda = importlib.import_module('enginesmith.platforms.linux_cuda')
    data = elf(['libc.so.6', 'libcudart.so.12'])
    assert cuda.needed_libraries(data) == ['libc.so.6', 'libcudart.so.12']
    engine = tmp_path / 'engine'
    engine.write_bytes(bytearray(data)[:63])
    assert ppu.native_problem(engine)
    with pytest.raises((ValueError, struct.error)):
        cuda.needed_libraries(data[:63])
