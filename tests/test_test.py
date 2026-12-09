# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``scadactl test``: mode validation, target resolution, driver-transition
restore-to-original behavior. Subprocess invocation is faked via
``test_mod._run_fio`` / ``test_mod._run_unvme`` so these stay unit tests."""

from __future__ import annotations

import pytest

from scadactl import registry as registry_mod
from scadactl import test as test_mod
from scadactl.backend import binding
from scadactl.backend.binding import BindResult
from scadactl.models import Drive, Registry, RegistryDomain, RegistryDrive


@pytest.fixture(autouse=True)
def _unvme_tooling(tmp_path, monkeypatch):
    """Point SCADA_UNVME_BENCH / SCADA_LOAD_SCRIPT / SCADA_UNLOAD_SCRIPT at
    executable stub files, so run_tests' host-tooling preflight checks (including
    BLOCKSIZE detection via --help, like the real sol_benchmark binary) pass without
    a real installed unvme-dkms package or a locally built sol_benchmark binary
    (neither of which this package ships or builds)."""

    def _stub(name, script="#!/bin/sh\nexit 0\n"):
        p = tmp_path / name
        p.write_text(script)
        p.chmod(0o755)
        return str(p)

    monkeypatch.setenv(
        "SCADA_UNVME_BENCH",
        _stub(
            "sol_benchmark_bs256",
            '#!/bin/sh\n[ "$1" = "--help" ] && echo "BLOCKSIZE=256 (compile-time)"\nexit 0\n',
        ),
    )
    monkeypatch.setenv("SCADA_LOAD_SCRIPT", _stub("scada-load-modules"))
    monkeypatch.setenv("SCADA_UNLOAD_SCRIPT", _stub("scada-unload-modules"))
    monkeypatch.setattr(test_mod.shutil, "which", lambda name: f"/usr/bin/{name}")


def _domain(name, config, pci="0000:83:00.0", serial="S1", device="/dev/nvme2n1", unvme_device="/dev/unvme7"):
    return RegistryDomain(
        name=name,
        config=config,
        gpu_uuid="GPU-1111",
        gpu_pci_bus_id="0000:81:00.0",
        host_cuda_visible_devices="0",
        socket=f"/var/run/scada/{name}.sock",
        drives=[
            RegistryDrive(
                linux_device_before_bind=device,
                serial=serial,
                pci_bus_id=pci,
                unvme_device=unvme_device,
            )
        ],
    )


def _seed(domains, active_configs, configs=None):
    reg = Registry(active_configs=active_configs, configs=configs or [], domains=domains)
    registry_mod.write_registry(reg)
    return reg


def _fake_live_driver(state):
    """A fake ``inventory.enumerate_drives`` reading current driver from `state`."""

    def _fake():
        out = []
        for pci, driver in state.items():
            dev = "/dev/nvme2n1" if driver == "nvme" else ("/dev/unvme7" if driver == "unvme" else None)
            out.append(Drive(alias="nvme0", linux_device=dev, serial="S1", pci_bus_id=pci, driver=driver))
        return out

    return _fake


def _recording_bind(state, ok=True):
    calls = []

    def _fake(pci_addresses, dry_run=False):
        calls.append(("bind", list(pci_addresses), dry_run))
        if ok and not dry_run:
            for pci in pci_addresses:
                state[pci] = "unvme"
        return BindResult(
            returncode=0 if ok else 1,
            bound_pci=list(pci_addresses) if ok else [],
            unvme_by_pci={pci: "/dev/unvme7" for pci in pci_addresses} if ok else {},
        )

    return _fake, calls


def _recording_unbind(state, ok=True):
    calls = []

    def _fake(pci_addresses, dry_run=False):
        calls.append(("unbind", list(pci_addresses), dry_run))
        if ok and not dry_run:
            for pci in pci_addresses:
                state[pci] = "nvme"
        return BindResult(returncode=0 if ok else 1)

    return _fake, calls


# --------------------------------------------------------------------------- #
# Mode validation
# --------------------------------------------------------------------------- #
def test_rejects_unknown_mode(runtime_dir):
    res = test_mod.run_tests("cfg1", modes=["bogus"])
    assert not res.ok
    assert any("unknown mode" in e for e in res.errors)


def test_no_active_and_no_stored_config_is_an_error(runtime_dir):
    _seed([], [])
    res = test_mod.run_tests("cfg1")
    assert not res.ok
    assert any("no stored config" in e for e in res.errors)


def test_falls_back_to_stored_config_when_not_applied(runtime_dir, monkeypatch, tmp_path):
    from scadactl import store as store_mod
    from scadactl.models import Config, Domain, DriveRef

    cfg = Config(
        name="cfg1",
        domains=[
            Domain(
                name="d1",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                storage_backend="kernel",
                drives=[DriveRef(serial="S1", pci_bus_id="0000:83:00.0")],
            )
        ],
    )
    store_mod.save(cfg)
    _seed([], [])  # registry exists but has no domains for cfg1

    monkeypatch.setattr(
        test_mod.inventory_mod,
        "enumerate_drives",
        lambda: [
            Drive(alias="nvme0", linux_device="/dev/nvme2n1", serial="S1", pci_bus_id="0000:83:00.0", driver="nvme")
        ],
    )

    targets, skipped, errors = test_mod._resolve_targets("cfg1", domain=None)

    assert errors == []
    assert [t.pci_bus_id for t in targets] == ["0000:83:00.0"]
    assert targets[0].alias == "nvme0"
    assert targets[0].kernel_device == "/dev/nvme2n1"


# --------------------------------------------------------------------------- #
# Target resolution: whole config vs single --domain, lender skip
# --------------------------------------------------------------------------- #
def test_targets_all_drives_in_config_by_default(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1", pci="0000:83:00.0")
    d2 = _domain("d2", "cfg1", pci="0000:84:00.0")
    _seed([d1, d2], ["cfg1"])
    state = {"0000:83:00.0": "nvme", "0000:84:00.0": "nvme"}
    monkeypatch.setattr(test_mod.inventory_mod, "enumerate_drives", _fake_live_driver(state))

    targets, skipped, errors = test_mod._resolve_targets("cfg1", domain=None)

    assert {t.pci_bus_id for t in targets} == {"0000:83:00.0", "0000:84:00.0"}
    assert skipped == []
    assert errors == []


def test_domain_filter_narrows_targets(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1", pci="0000:83:00.0")
    d2 = _domain("d2", "cfg1", pci="0000:84:00.0")
    _seed([d1, d2], ["cfg1"])

    targets, _, _ = test_mod._resolve_targets("cfg1", domain="d1")

    assert [t.pci_bus_id for t in targets] == ["0000:83:00.0"]


def test_lender_backed_domain_is_skipped_not_targeted(runtime_dir):
    d1 = _domain("d1", "cfg1")
    d1.storage_backend = "lender"
    _seed([d1], ["cfg1"])

    targets, skipped, errors = test_mod._resolve_targets("cfg1", domain=None)

    assert targets == []
    assert any("not testable" in s for s in skipped)
    assert errors == []


# --------------------------------------------------------------------------- #
# Driver transitions: switch as needed, always restore original afterward
# --------------------------------------------------------------------------- #
def test_unvme_leg_binds_and_restores_original_nvme_driver(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1", pci="0000:83:00.0")
    _seed([d1], ["cfg1"])

    state = {"0000:83:00.0": "nvme"}  # starts on kernel nvme
    monkeypatch.setattr(test_mod.inventory_mod, "enumerate_drives", _fake_live_driver(state))
    bind_fake, bind_calls = _recording_bind(state)
    unbind_fake, unbind_calls = _recording_unbind(state)
    monkeypatch.setattr(binding, "bind_drives", bind_fake)
    monkeypatch.setattr(binding, "unbind_drives", unbind_fake)
    monkeypatch.setattr(
        test_mod,
        "_run_unvme",
        lambda targets, unvme_jobs, sol_benchmark_bin, blocksize, dry_run: (
            [
                test_mod.UnvmeResult(
                    domain=targets[0].domain,
                    pattern=unvme_jobs[0].pattern,
                    pci_bus_ids=[t.pci_bus_id for t in targets],
                    iops=1000.0,
                    bandwidth_gb_s=1.0,
                )
            ],
            [],
            [],
        ),
    )

    res = test_mod.run_tests("cfg1", modes=["unvme"], dry_run=False)

    assert res.ok
    assert [u.iops for u in res.unvme] == [1000.0]
    # Bound to unvme for the test, then restored back to nvme afterward.
    assert [c[0] for c in bind_calls] == ["bind"]
    assert [c[0] for c in unbind_calls] == ["unbind"]
    # The live state ends exactly where it started.
    assert state["0000:83:00.0"] == "nvme"


def test_fio_leg_leaves_already_nvme_drive_untouched(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1", pci="0000:83:00.0")
    _seed([d1], ["cfg1"])

    state = {"0000:83:00.0": "nvme"}  # already on the driver fio needs
    monkeypatch.setattr(test_mod.inventory_mod, "enumerate_drives", _fake_live_driver(state))
    bind_fake, bind_calls = _recording_bind(state)
    unbind_fake, unbind_calls = _recording_unbind(state)
    monkeypatch.setattr(binding, "bind_drives", bind_fake)
    monkeypatch.setattr(binding, "unbind_drives", unbind_fake)
    monkeypatch.setattr(
        test_mod,
        "_run_fio",
        lambda rw, pattern, bs, targets, dry_run: (
            [
                test_mod.FioJobResult(
                    domain=t.domain,
                    alias=t.alias,
                    pci_bus_id=t.pci_bus_id,
                    pattern=pattern,
                    iops=5000.0,
                    bandwidth_bytes_s=2560000.0,
                )
                for t in targets
            ],
            [],
        ),
    )

    res = test_mod.run_tests("cfg1", modes=["fio"], dry_run=False)

    assert res.ok
    assert len(res.fio) == len(test_mod.FIO_DEFAULT_PATTERNS)  # seqread/randread x 512/4K
    # No driver switch needed at all -- already on nvme.
    assert bind_calls == []
    assert unbind_calls == []
    assert state["0000:83:00.0"] == "nvme"


def test_restore_happens_even_when_the_leg_errors(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1", pci="0000:83:00.0")
    _seed([d1], ["cfg1"])

    state = {"0000:83:00.0": "nvme"}
    monkeypatch.setattr(test_mod.inventory_mod, "enumerate_drives", _fake_live_driver(state))
    bind_fake, bind_calls = _recording_bind(state)
    unbind_fake, unbind_calls = _recording_unbind(state)
    monkeypatch.setattr(binding, "bind_drives", bind_fake)
    monkeypatch.setattr(binding, "unbind_drives", unbind_fake)
    monkeypatch.setattr(
        test_mod,
        "_run_unvme",
        lambda targets, unvme_jobs, sol_benchmark_bin, blocksize, dry_run: ([], [], ["unvme benchmark failed: boom"]),
    )

    res = test_mod.run_tests("cfg1", modes=["unvme"], dry_run=False)

    assert not res.ok
    assert any("boom" in e for e in res.errors)
    # Still bound to unvme for the (failed) run, and still restored afterward.
    assert [c[0] for c in bind_calls] == ["bind"]
    assert [c[0] for c in unbind_calls] == ["unbind"]
    assert state["0000:83:00.0"] == "nvme"


# --------------------------------------------------------------------------- #
# --scale: incremental drive-count runs
# --------------------------------------------------------------------------- #
def _scale_domains(pcis):
    """One single-drive domain per pci, each with a distinct device/serial so
    concurrent fio jobs across domains don't collide on job name."""
    return [
        _domain(f"d{i}", "cfg1", pci=pci, serial=f"S{i}", device=f"/dev/nvme{i}n1", unvme_device=f"/dev/unvme{i}")
        for i, pci in enumerate(pcis)
    ]


def test_scale_runs_one_step_per_drive_count(runtime_dir, monkeypatch):
    pcis = ["0000:83:00.0", "0000:84:00.0", "0000:85:00.0"]
    _seed(_scale_domains(pcis), ["cfg1"])
    monkeypatch.setattr(
        test_mod.inventory_mod,
        "enumerate_drives",
        lambda: [
            Drive(alias=f"nvme{i}", linux_device=f"/dev/nvme{i}n1", serial=f"S{i}", pci_bus_id=pci, driver="nvme")
            for i, pci in enumerate(pcis)
        ],
    )

    res = test_mod.run_scale_tests("cfg1", modes=["fio"], dry_run=True)

    assert res.ok
    assert res.pool_size == 3
    assert res.max_n == 3
    assert [s.n for s in res.steps] == [1, 2, 3]
    for step in res.steps:
        drives_tested = {r.pci_bus_id for r in step.result.fio}
        assert len(drives_tested) == step.n


def test_scale_max_n_caps_at_pool_size(runtime_dir, monkeypatch):
    pcis = ["0000:83:00.0", "0000:84:00.0"]
    _seed(_scale_domains(pcis), ["cfg1"])
    state = {pci: "nvme" for pci in pcis}
    monkeypatch.setattr(test_mod.inventory_mod, "enumerate_drives", _fake_live_driver(state))

    res = test_mod.run_scale_tests("cfg1", modes=["fio"], max_n=10, dry_run=True)

    assert res.pool_size == 2
    assert res.max_n == 2
    assert [s.n for s in res.steps] == [1, 2]


def test_scale_aborts_after_first_failing_step(runtime_dir, monkeypatch):
    pcis = ["0000:83:00.0", "0000:84:00.0", "0000:85:00.0"]
    _seed(_scale_domains(pcis), ["cfg1"])
    state = {pci: "nvme" for pci in pcis}
    monkeypatch.setattr(test_mod.inventory_mod, "enumerate_drives", _fake_live_driver(state))

    def _fake_run_fio(rw, pattern, bs, targets, dry_run):
        if len(targets) == 2:
            return [], ["boom"]
        return (
            [
                test_mod.FioJobResult(
                    domain=t.domain,
                    alias=t.alias,
                    pci_bus_id=t.pci_bus_id,
                    pattern=pattern,
                    iops=1.0,
                    bandwidth_bytes_s=1.0,
                )
                for t in targets
            ],
            [],
        )

    monkeypatch.setattr(test_mod, "_run_fio", _fake_run_fio)

    res = test_mod.run_scale_tests("cfg1", modes=["fio"], dry_run=True)

    assert not res.ok
    assert res.aborted_at == 2
    assert [s.n for s in res.steps] == [1, 2]
    assert any("boom" in e for e in res.errors)


def test_cycle_runs_one_step_per_drive_isolated(runtime_dir, monkeypatch):
    pcis = ["0000:83:00.0", "0000:84:00.0", "0000:85:00.0"]
    _seed(_scale_domains(pcis), ["cfg1"])
    monkeypatch.setattr(
        test_mod.inventory_mod,
        "enumerate_drives",
        lambda: [
            Drive(alias=f"nvme{i}", linux_device=f"/dev/nvme{i}n1", serial=f"S{i}", pci_bus_id=pci, driver="nvme")
            for i, pci in enumerate(pcis)
        ],
    )

    res = test_mod.run_cycle_tests("cfg1", modes=["fio"], dry_run=True)

    assert res.ok
    assert res.pool_size == 3
    assert [s.drive.pci_bus_id for s in res.steps] == pcis
    for step in res.steps:
        drives_tested = {r.pci_bus_id for r in step.result.fio}
        assert drives_tested == {step.drive.pci_bus_id}


def test_cycle_continues_after_a_failing_drive(runtime_dir, monkeypatch):
    pcis = ["0000:83:00.0", "0000:84:00.0", "0000:85:00.0"]
    _seed(_scale_domains(pcis), ["cfg1"])
    state = {pci: "nvme" for pci in pcis}
    monkeypatch.setattr(test_mod.inventory_mod, "enumerate_drives", _fake_live_driver(state))

    def _fake_run_fio(rw, pattern, bs, targets, dry_run):
        if targets[0].pci_bus_id == "0000:84:00.0":
            return [], ["boom"]
        return (
            [
                test_mod.FioJobResult(
                    domain=t.domain,
                    alias=t.alias,
                    pci_bus_id=t.pci_bus_id,
                    pattern=pattern,
                    iops=1.0,
                    bandwidth_bytes_s=1.0,
                )
                for t in targets
            ],
            [],
        )

    monkeypatch.setattr(test_mod, "_run_fio", _fake_run_fio)

    res = test_mod.run_cycle_tests("cfg1", modes=["fio"], dry_run=True)

    assert not res.ok
    assert [s.drive.pci_bus_id for s in res.steps] == pcis
    assert not res.steps[1].result.ok
    assert res.steps[0].result.ok
    assert res.steps[2].result.ok


def test_cycle_respects_domain_and_drives_filters(runtime_dir, monkeypatch):
    pcis = ["0000:83:00.0", "0000:84:00.0", "0000:85:00.0"]
    _seed(_scale_domains(pcis), ["cfg1"])
    monkeypatch.setattr(
        test_mod.inventory_mod,
        "enumerate_drives",
        lambda: [
            Drive(alias=f"nvme{i}", linux_device=f"/dev/nvme{i}n1", serial=f"S{i}", pci_bus_id=pci, driver="nvme")
            for i, pci in enumerate(pcis)
        ],
    )

    res = test_mod.run_cycle_tests("cfg1", modes=["fio"], drives=["0000:84:00.0"], dry_run=True)

    assert res.pool_size == 1
    assert [s.drive.pci_bus_id for s in res.steps] == ["0000:84:00.0"]


def test_dry_run_never_calls_bind_or_unbind(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1", pci="0000:83:00.0")
    _seed([d1], ["cfg1"])

    state = {"0000:83:00.0": "nvme"}
    monkeypatch.setattr(test_mod.inventory_mod, "enumerate_drives", _fake_live_driver(state))
    bind_fake, bind_calls = _recording_bind(state)
    unbind_fake, unbind_calls = _recording_unbind(state)
    monkeypatch.setattr(binding, "bind_drives", bind_fake)
    monkeypatch.setattr(binding, "unbind_drives", unbind_fake)

    res = test_mod.run_tests("cfg1", modes=["unvme"], dry_run=True)

    assert res.dry_run
    # bind_drives IS called (to plan/print the transition) but with dry_run=True,
    # so it never mutates live state.
    for call in bind_calls + unbind_calls:
        assert call[2] is True  # dry_run flag forwarded
    assert state["0000:83:00.0"] == "nvme"


# --------------------------------------------------------------------------- #
# Host-tooling preflight: SCADA_UNVME_BENCH / scada-load-modules
# --------------------------------------------------------------------------- #
def test_unvme_leg_requires_scada_unvme_bench(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1", pci="0000:83:00.0")
    _seed([d1], ["cfg1"])
    monkeypatch.delenv("SCADA_UNVME_BENCH", raising=False)

    res = test_mod.run_tests("cfg1", modes=["unvme"], dry_run=False)

    assert not res.ok
    assert any("SCADA_UNVME_BENCH not set" in e for e in res.errors)


def test_unvme_bench_override_must_be_absolute(monkeypatch):
    monkeypatch.setenv("SCADA_UNVME_BENCH", "relative/sol_benchmark")
    with pytest.raises(ValueError, match="SCADA_UNVME_BENCH must be an absolute path"):
        test_mod._sol_benchmark_bin_path()


@pytest.mark.parametrize(
    "cpus,drives,pattern,expected",
    [
        (192, 1, "randread4K", 16),
        (192, 8, "randread4K", 16),
        (192, 24, "randread4K", 8),
        (192, 400, "randread4K", 1),
        (4, 1, "randread4K", 4),
        (1, 3, "randread4K", 1),
        (192, 0, "randread4K", 16),
        (192, 1, "seqread1M", 4),
        (192, 1, "randread1M", 4),
        (192, 32, "randread1M", 4),
        (64, 32, "randread1M", 2),
    ],
)
def test_fio_numjobs_is_capped_per_drive(monkeypatch, cpus, drives, pattern, expected):
    monkeypatch.setattr(test_mod, "FIO_MAX_TOTAL_JOBS", cpus)
    jobs = test_mod._fio_numjobs(drives, pattern)
    assert jobs == expected
    assert 100 // jobs >= 6  # --size/--offset_increment slices stay non-zero
