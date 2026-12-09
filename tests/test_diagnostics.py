# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Doctor checks, ordered to match run_doctor's actual sequence: host checks,
domain checks, logs, then the --fix / --check entry points."""

from __future__ import annotations

import json
import subprocess

import pytest

from scadactl import cli, diagnostics, checks_pci
from scadactl.checks import Check, Status
from scadactl.models import Registry, RegistryDomain, RegistryDrive


# --------------------------------------------------------------------------- #
# tri-state Status (WARN)
# --------------------------------------------------------------------------- #
def test_format_check_line_marks_warn_distinctly_from_ok_and_fail():
    ok_line = diagnostics.format_check_line(Check(Status.OK, name="x"))
    warn_line = diagnostics.format_check_line(Check(Status.WARN, name="x"))
    fail_line = diagnostics.format_check_line(Check(Status.FAIL, name="x"))

    assert "[OK  ]" in ok_line
    assert "[WARN]" in warn_line
    assert "[FAIL]" in fail_line


def test_format_check_line_colorizes_warn_yellow():
    line = diagnostics.format_check_line(Check(Status.WARN, name="x"), colorize=True)

    assert diagnostics._YELLOW in line


def test_format_check_lines_shows_fix_for_warn():
    check = Check(Status.WARN, name="x", fix="do the thing", fix_bdfs=["0000:81:00.0"], id="pci-acs")

    lines = diagnostics.format_check_lines(check)

    assert any("fix (manual)" in line for line in lines)
    assert any("fix (auto)" in line for line in lines)


def test_format_check_lines_puts_newline_separated_detail_items_on_own_lines():
    check = Check(Status.FAIL, "enabled on:\n0000:00:00.0 [A]\n0002:00:00.0 [B]\n(Total 2 checked)", name="x")

    lines = diagnostics.format_check_lines(check)

    assert lines[0].endswith("x: enabled on:")
    assert [line.strip() for line in lines[1:4]] == ["0000:00:00.0 [A]", "0002:00:00.0 [B]", "(Total 2 checked)"]
    assert len({len(line) - len(line.lstrip()) for line in lines[1:4]}) == 1  # aligned continuation lines


def test_doctor_report_ok_true_when_only_warn():
    report = diagnostics.DoctorReport(host_checks=[Check(Status.OK, name="a"), Check(Status.WARN, name="b")])

    assert report.ok


def test_doctor_report_ok_false_when_any_fail():
    report = diagnostics.DoctorReport(host_checks=[Check(Status.WARN, name="a"), Check(Status.FAIL, name="b")])

    assert not report.ok


# --------------------------------------------------------------------------- #
# host checks
# --------------------------------------------------------------------------- #
def test_nvidia_driver_variant_open_from_proc(tmp_path, monkeypatch):
    proc_version = tmp_path / "version"
    proc_version.write_text("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.65.06  Release Build\n")
    monkeypatch.setattr(diagnostics, "_NVIDIA_PROC_VERSION", str(proc_version))

    status, method = diagnostics._nvidia_driver_variant()

    assert status == Status.OK
    assert "version" in method


def test_nvidia_driver_variant_proprietary_from_proc(tmp_path, monkeypatch):
    proc_version = tmp_path / "version"
    proc_version.write_text("NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.65.06  Release Build\n")
    monkeypatch.setattr(diagnostics, "_NVIDIA_PROC_VERSION", str(proc_version))

    status, method = diagnostics._nvidia_driver_variant()

    assert status == Status.FAIL


def test_nvidia_driver_variant_falls_back_to_modinfo(tmp_path, monkeypatch):
    # /proc/driver/nvidia/version absent (module not currently loaded).
    monkeypatch.setattr(diagnostics, "_NVIDIA_PROC_VERSION", str(tmp_path / "nonexistent"))
    monkeypatch.setattr("shutil.which", lambda name: "/usr/sbin/modinfo")
    monkeypatch.setattr(
        diagnostics.subprocess,
        "run",
        lambda *a, **k: diagnostics.subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="filename: /lib/.../nvidia.ko\nlicense: Dual MIT/GPL\n",
        ),
    )

    status, method = diagnostics._nvidia_driver_variant()

    assert status == Status.OK
    assert method == "modinfo nvidia"


def test_nvidia_driver_variant_modinfo_reports_proprietary(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "_NVIDIA_PROC_VERSION", str(tmp_path / "nonexistent"))
    monkeypatch.setattr("shutil.which", lambda name: "/usr/sbin/modinfo")
    monkeypatch.setattr(
        diagnostics.subprocess,
        "run",
        lambda *a, **k: diagnostics.subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="license: NVIDIA\n",
        ),
    )

    status, method = diagnostics._nvidia_driver_variant()

    assert status == Status.FAIL


def test_nvidia_driver_variant_none_when_module_not_found(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "_NVIDIA_PROC_VERSION", str(tmp_path / "nonexistent"))
    monkeypatch.setattr("shutil.which", lambda name: None)

    assert diagnostics._nvidia_driver_variant() is None


def test_check_nvidia_driver_variant_ok_when_open(monkeypatch):
    monkeypatch.setattr(diagnostics, "_nvidia_driver_variant", lambda: (Status.OK, "cat /proc/..."))

    check = diagnostics._check_nvidia_driver_variant()

    assert check.status == Status.OK
    assert "open" in check.detail


def test_check_nvidia_driver_variant_fails_when_proprietary(monkeypatch):
    monkeypatch.setattr(diagnostics, "_nvidia_driver_variant", lambda: (Status.FAIL, "modinfo nvidia"))

    check = diagnostics._check_nvidia_driver_variant()

    assert check.status == Status.FAIL
    assert "proprietary" in check.detail
    assert check.fix


def test_check_nvidia_driver_variant_ok_when_module_not_found(monkeypatch):
    monkeypatch.setattr(diagnostics, "_nvidia_driver_variant", lambda: None)

    check = diagnostics._check_nvidia_driver_variant()

    assert check.status == Status.OK
    assert "not found" in check.detail


def test_check_dmabuf_present(monkeypatch):
    monkeypatch.setattr(diagnostics.os.path, "exists", lambda p: p == "/dev/udmabuf")

    check = diagnostics._check_dmabuf()

    assert check.status == Status.OK
    assert "present" in check.detail


def test_check_dmabuf_missing(monkeypatch):
    monkeypatch.setattr(diagnostics.os.path, "exists", lambda p: False)

    check = diagnostics._check_dmabuf()

    assert check.status == Status.FAIL
    assert "missing" in check.detail
    assert check.fix


def test_list_nvme_controllers_filters_namespaces(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "_NVME_SYSFS_CLASS", str(tmp_path))
    for name in ("nvme0", "nvme1", "nvme0n1"):  # nvme0n1 is a namespace, not a controller
        (tmp_path / name).mkdir()

    assert diagnostics._list_nvme_controllers() == ["nvme0", "nvme1"]


def test_nvme_capacity_bytes_sums_namespaces(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "_NVME_SYSFS_CLASS", str(tmp_path))
    device_dir = tmp_path / "nvme0"
    for ns, sectors in (("nvme0n1", "1000"), ("nvme0n2", "2000")):
        ns_dir = device_dir / ns
        ns_dir.mkdir(parents=True)
        (ns_dir / "size").write_text(sectors)

    assert diagnostics._nvme_capacity_bytes("nvme0") == 3000 * 512


def test_check_nvme_smart_health_no_controllers(monkeypatch):
    monkeypatch.setattr(diagnostics, "_list_nvme_controllers", lambda: [])

    check = diagnostics._check_nvme_smart_health()

    assert check.status == Status.OK
    assert "no kernel-bound NVMe controllers" in check.detail


def test_check_nvme_smart_health_requires_nvme_cli(monkeypatch):
    monkeypatch.setattr(diagnostics, "_list_nvme_controllers", lambda: ["nvme0"])
    monkeypatch.setattr("shutil.which", lambda name: None)

    check = diagnostics._check_nvme_smart_health()

    assert check.status == Status.FAIL
    assert "nvme-cli" in check.detail


@pytest.mark.parametrize(
    "critical_warning,percentage_used,written_bytes,status,detail",
    [
        pytest.param(1, 0, 0, Status.FAIL, "critical_warning set on nvme0", id="critical-warning"),
        pytest.param(0, 97, 5_000_000, Status.FAIL, "nvme0 (percent_used=97%, may be near EOL)", id="near-eol"),
        pytest.param(
            0,
            10,
            500_000,
            Status.FAIL,
            "nvme0 (only written 0.50x capacity, may need preconditioning)",
            id="unpreconditioned",
        ),
        pytest.param(0, 10, 3_000_000, Status.OK, "no SMART health concerns", id="clean"),
    ],
)
def test_check_nvme_smart_health(monkeypatch, critical_warning, percentage_used, written_bytes, status, detail):
    monkeypatch.setattr(diagnostics, "_list_nvme_controllers", lambda: ["nvme0"])
    monkeypatch.setattr("shutil.which", lambda name: "/usr/sbin/nvme")
    monkeypatch.setattr(diagnostics.checks, "resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(diagnostics, "_nvme_capacity_bytes", lambda device: 1_000_000)
    monkeypatch.setattr(
        diagnostics,
        "_nvme_smart_log",
        lambda nvme_cli, use_sudo, device: {
            "critical_warning": critical_warning,
            "percentage_used": percentage_used,
            "media_errors": 0,
            "data_units_written_bytes": written_bytes,
        },
    )

    check = diagnostics._check_nvme_smart_health()

    assert check.status == status
    assert detail in check.detail


def test_check_nvme_smart_health_lists_every_reason_per_device(monkeypatch):
    monkeypatch.setattr(diagnostics, "_list_nvme_controllers", lambda: ["nvme0", "nvme1"])
    monkeypatch.setattr("shutil.which", lambda name: "/usr/sbin/nvme")
    monkeypatch.setattr(diagnostics.checks, "resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(diagnostics, "_nvme_capacity_bytes", lambda device: 1_000_000)
    logs = {
        "nvme0": {
            "critical_warning": 0,
            "percentage_used": 97,
            "media_errors": 3,
            "data_units_written_bytes": 5_000_000,
        },
        "nvme1": {
            "critical_warning": 0,
            "percentage_used": 10,
            "media_errors": 0,
            "data_units_written_bytes": 5_000_000,
        },
    }
    monkeypatch.setattr(diagnostics, "_nvme_smart_log", lambda nvme_cli, use_sudo, device: logs[device])
    logs["nvme1"]["media_errors"] = 1

    check = diagnostics._check_nvme_smart_health()

    assert check.detail == (
        "SMART health concerns on:\n"
        "nvme0 (media_errors=3, unrecovered data integrity errors; percent_used=97%, may be near EOL),\n"
        "nvme1 (media_errors=1, unrecovered data integrity errors)"
    )


def _smart_proc(monkeypatch, stdout, returncode=0):
    seen = {}

    def fake_run(cmd, *args, **kwargs):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(args=cmd, returncode=returncode, stdout=stdout, stderr="")

    monkeypatch.setattr(diagnostics.checks, "run", fake_run)
    return seen


def test_nvme_smart_log_parses_json(monkeypatch):
    seen = _smart_proc(
        monkeypatch,
        json.dumps(
            {
                "critical_warning": 0,
                "percent_used": 12,
                "media_errors": 3,
                "data_units_written": 2_000,
            }
        ),
    )

    log = diagnostics._nvme_smart_log("/usr/sbin/nvme", False, "nvme0")

    assert seen["cmd"] == ["/usr/sbin/nvme", "smart-log", "/dev/nvme0", "-o", "json"]
    assert log == {
        "critical_warning": 0,
        "percentage_used": 12,
        "media_errors": 3,
        "data_units_written_bytes": 2_000 * diagnostics._NVME_DATA_UNIT_BYTES,
    }


@pytest.mark.parametrize(
    "stdout,returncode",
    [
        pytest.param("not json", 0, id="invalid-json"),
        pytest.param("[1, 2]", 0, id="not-an-object"),
        pytest.param("{}", 1, id="nonzero-exit"),
    ],
)
def test_nvme_smart_log_unreadable(monkeypatch, stdout, returncode):
    _smart_proc(monkeypatch, stdout, returncode)

    assert diagnostics._nvme_smart_log("/usr/sbin/nvme", False, "nvme0") is None


# --------------------------------------------------------------------------- #
# domain checks
# --------------------------------------------------------------------------- #
def _domain():
    return RegistryDomain(
        name="gpu0_domain",
        config="scada",
        gpu_uuid="GPU-1",
        gpu_pci_bus_id="0008:01:00.0",
        host_cuda_visible_devices="0",
        socket="/nonexistent.sock",
        pid=None,
        drives=[
            RegistryDrive(
                linux_device_before_bind="/dev/nvme0n1",
                serial="S111",
                pci_bus_id="0006:06:00.0",
                unvme_device="/dev/unvme1",
            ),
            RegistryDrive(
                linux_device_before_bind="/dev/nvme1n1",
                serial="S222",
                pci_bus_id="0006:07:00.0",
                unvme_device="/dev/unvme2",
            ),
        ],
    )


def test_detailed_status_shows_configured_socket_group_and_keeps_columns_aligned():
    domain = _domain()
    domain.socket_group = "scada-users"
    domain.gpu_uuid = "GPU-" + "a" * 36
    domain.socket = "/var/run/scada/a-long-domain-name/scadad.swap.gpu0.sock"
    lines = diagnostics.render_status(Registry(domains=[domain]), details=True).splitlines()
    header = next(line for line in lines if line.startswith("domain"))
    row = lines[lines.index(header) + 1]
    assert row[header.index("profiler") :].startswith(domain.profiler_endpoint_mode)
    assert "    socket_group=scada-users" in lines
    domain.socket_group = None
    assert "    socket_group=(root only)" in diagnostics.render_status(Registry(domains=[domain]), details=True)


def _unvme_check(checks, dev):
    return next(c for c in checks if c.name.endswith(f"unvme {dev}"))


def test_doctor_unvme_verified_by_serial(monkeypatch):
    # sysfs reports matching serials -> verified, no dependence on nvme inventory.
    sysfs = {
        "unvme1": {"serial": "S111", "pci_bdf": "0006:06:00.0"},
        "unvme2": {"serial": "S222", "pci_bdf": "0006:07:00.0"},
    }
    monkeypatch.setattr(diagnostics.identity_mod, "read_unvme_sysfs_identity", lambda name: sysfs.get(name))
    checks = diagnostics._check_domain(_domain())
    assert _unvme_check(checks, "/dev/unvme1").status == Status.OK
    assert _unvme_check(checks, "/dev/unvme2").status == Status.OK


def test_doctor_unvme_serial_mismatch(monkeypatch):
    sysfs = {"unvme1": {"serial": "WRONG"}, "unvme2": {"serial": "S222"}}
    monkeypatch.setattr(diagnostics.identity_mod, "read_unvme_sysfs_identity", lambda name: sysfs.get(name))
    checks = diagnostics._check_domain(_domain())
    assert _unvme_check(checks, "/dev/unvme1").status == Status.FAIL
    assert "mismatch" in _unvme_check(checks, "/dev/unvme1").detail
    assert _unvme_check(checks, "/dev/unvme2").status == Status.OK


def test_doctor_unvme_pci_bdf_fallback(monkeypatch):
    # No serial on device -> verify by pci_bdf.
    sysfs = {"unvme1": {"pci_bdf": "0006:06:00.0"}, "unvme2": {"pci_bdf": "0006:07:00.0"}}
    monkeypatch.setattr(diagnostics.identity_mod, "read_unvme_sysfs_identity", lambda name: sysfs.get(name))
    d = _domain()
    for drv in d.drives:
        drv.serial = None  # force the BDF path
    checks = diagnostics._check_domain(d)
    assert _unvme_check(checks, "/dev/unvme1").status == Status.OK


def test_doctor_unvme_no_sysfs_identity(monkeypatch):
    monkeypatch.setattr(diagnostics.identity_mod, "read_unvme_sysfs_identity", lambda name: None)
    checks = diagnostics._check_domain(_domain())
    assert _unvme_check(checks, "/dev/unvme1").status == Status.FAIL


# --------------------------------------------------------------------------- #
# logs (doctor --logs)
# --------------------------------------------------------------------------- #
def test_collect_logs_newest_first(monkeypatch, tmp_path):
    import os
    from scadactl.models import Registry, RegistryDomain

    d = RegistryDomain(
        name="gpu0_domain",
        config="scada",
        gpu_uuid="GPU-1",
        gpu_pci_bus_id="0",
        host_cuda_visible_devices="0",
        socket="s",
    )
    reg = Registry(active_configs=["scada"], domains=[d])

    log_dir = tmp_path / "scada" / "gpu0_domain"
    log_dir.mkdir(parents=True)
    old = log_dir / "scada-swap-domain.gpu0.20260101-000000.log"
    new = log_dir / "scada-swap-domain.gpu0.20260627-120000.log"
    old.write_text("old")
    new.write_text("new")
    os.utime(old, (1_000_000, 1_000_000))
    os.utime(new, (2_000_000, 2_000_000))

    monkeypatch.setattr(diagnostics.launcher, "domain_log_dir", lambda config, domain: str(log_dir))
    logs = diagnostics.collect_logs(reg)
    assert logs["gpu0_domain"][0].endswith("20260627-120000.log")  # newest first
    assert logs["gpu0_domain"][1].endswith("20260101-000000.log")


# --------------------------------------------------------------------------- #
# doctor --fix
# --------------------------------------------------------------------------- #
def test_resolve_fix_ids_all_returns_every_known_id():
    ids, unknown = diagnostics.resolve_fix_ids("all")

    fixable = {check_id for check_id, spec in diagnostics._CHECKS.items() if spec.fix_fn is not None}
    assert set(ids) == fixable
    assert unknown == []


def test_resolve_fix_ids_filters_known_from_unknown():
    ids, unknown = diagnostics.resolve_fix_ids("pci-acs,bogus")

    assert ids == ["pci-acs"]
    assert unknown == ["bogus"]


def test_resolve_fix_ids_all_unknown_returns_no_known_ids():
    ids, unknown = diagnostics.resolve_fix_ids("aa")

    assert ids == []
    assert unknown == ["aa"]


def test_run_fix_ids_reports_already_ok_without_calling_run_fix(monkeypatch):
    def fix_fn(bdfs, dry_run):
        raise AssertionError("fix function should not be called when the check already passes")

    monkeypatch.setattr(
        diagnostics,
        "_CHECKS",
        {"pci-acs": diagnostics.CheckSpec("PCIe ACS", lambda: checks_pci.Check(Status.OK), fix_fn)},
    )

    results = diagnostics.run_fix_ids(["pci-acs"], dry_run=True)

    assert results == [
        {
            "id": "pci-acs",
            "name": "PCIe ACS",
            "commands": [],
            "status": Status.OK,
            "detail": "already OK, nothing to fix",
        }
    ]


def test_run_fix_ids_reports_not_fixable_when_gate_unmet(monkeypatch):
    failing_ungated = checks_pci.Check(Status.FAIL, fix="disable ACS in the BIOS")
    monkeypatch.setattr(
        diagnostics,
        "_CHECKS",
        {"pci-acs": diagnostics.CheckSpec("PCIe ACS", lambda: failing_ungated, checks_pci.fix_pci_acs)},
    )

    results = diagnostics.run_fix_ids(["pci-acs"], dry_run=True)

    assert results[0]["status"] == Status.FAIL
    assert "not auto-fixable" in results[0]["detail"]
    assert results[0]["commands"] == []


@pytest.mark.parametrize("status", [Status.WARN, Status.FAIL], ids=["warn", "fail"])
@pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "execute"])
def test_run_fix_ids_dispatches_fix_with_bdfs_and_dry_run(monkeypatch, status, dry_run):
    check = Check(status, fix_bdfs=["0000:81:00.0"])
    calls = []

    def fix_fn(bdfs, dry_run):
        calls.append((bdfs, dry_run))
        return ["cmd"], True, "ok"

    monkeypatch.setattr(diagnostics, "_CHECKS", {"pci-acs": diagnostics.CheckSpec("PCIe ACS", lambda: check, fix_fn)})

    results = diagnostics.run_fix_ids(["pci-acs"], dry_run=dry_run)

    assert calls == [(["0000:81:00.0"], dry_run)]
    assert results == [
        {
            "id": "pci-acs",
            "name": "PCIe ACS",
            "commands": ["cmd"],
            "status": Status.OK,
            "detail": "ok",
        }
    ]


# --------------------------------------------------------------------------- #
# doctor --check
# --------------------------------------------------------------------------- #
def test_run_check_ids_returns_check_without_fixing(monkeypatch):
    def fix_fn(bdfs, dry_run):
        raise AssertionError("fix function should never be called by run_check_ids")

    failing = checks_pci.Check(Status.FAIL, fix_bdfs=["0000:81:00.0"])
    monkeypatch.setattr(
        diagnostics, "_CHECKS", {"pci-mrrs": diagnostics.CheckSpec("PCIe MRRS", lambda: failing, fix_fn)}
    )

    results = diagnostics.run_check_ids(["pci-mrrs"])

    assert results == [failing]


def test_run_check_ids_passes_progress_through_for_bdf_checks(monkeypatch):
    seen = []

    def fake_check(on_bdf=None):
        if on_bdf:
            on_bdf("0000:81:00.0")
        return checks_pci.Check(Status.OK)

    monkeypatch.setattr(diagnostics, "_CHECKS", {"pci-acs": diagnostics.CheckSpec("PCIe ACS", fake_check)})

    results = diagnostics.run_check_ids(["pci-acs"], on_progress=lambda cid, detail: seen.append((cid, detail)))

    assert results[0].status == Status.OK
    assert seen == [("pci-acs", "0000:81:00.0")]


def test_run_check_ids_calls_on_start_and_on_result(monkeypatch):
    check = checks_pci.Check(Status.OK)
    monkeypatch.setattr(diagnostics, "_CHECKS", {"pci-ats": diagnostics.CheckSpec("PCIe ATS", lambda: check)})
    starts, finals = [], []

    diagnostics.run_check_ids(
        ["pci-ats"],
        on_start=lambda cid: starts.append(cid),
        on_result=lambda cid, c: finals.append((cid, c)),
    )

    assert starts == ["pci-ats"]
    assert finals == [("pci-ats", check)]


# --------------------------------------------------------------------------- #
# CLI dispatch: scadactl doctor
# --------------------------------------------------------------------------- #
def test_doctor_list_ids_prints_checkable_checks_without_running_full_pass(capsys, monkeypatch):
    def unexpected_doctor_pass(*args, **kwargs):
        raise AssertionError("doctor pass should not run")

    monkeypatch.setattr(diagnostics, "print_doctor_streaming", unexpected_doctor_pass)

    rc = cli.main(["doctor", "--list-ids"])

    out = capsys.readouterr().out
    assert rc == 0
    assert out.splitlines() == list(diagnostics._CHECKS)


def test_doctor_check_accepts_a_fixless_id(capsys, monkeypatch):
    # dmabuf has no --fix action, but must still be individually --check-able.
    monkeypatch.setitem(
        diagnostics._CHECKS,
        "dmabuf",
        diagnostics.CheckSpec("dmabuf", lambda: diagnostics.Check(diagnostics.Status.OK, "present")),
    )

    rc = cli.main(["doctor", "--check", "dmabuf"])

    out = capsys.readouterr().out
    assert rc == 0
    assert "dmabuf" in out


# --------------------------------------------------------------------------- #
# doctor --json
# --------------------------------------------------------------------------- #
def test_check_to_dict_uses_enum_name_for_status():
    check = Check(Status.WARN, "d", method="m", fix="f", fix_bdfs=["b"], id="i", name="n")

    assert check.to_dict() == {
        "id": "i",
        "name": "n",
        "status": "WARN",
        "detail": "d",
        "method": "m",
        "fix": "f",
    }


def test_doctor_json_full_pass(capsys, monkeypatch):
    report = diagnostics.DoctorReport(
        host_checks=[Check(Status.WARN, name="a")], domain_checks=[Check(Status.FAIL, name="b")]
    )
    monkeypatch.setattr(diagnostics, "run_doctor", lambda *a, **k: report)
    monkeypatch.setattr(cli.registry_mod, "read_registry", lambda: Registry(domains=[]))
    monkeypatch.setattr(diagnostics, "collect_logs", lambda reg: {"dom": ["/x.log"]})

    rc = cli.main(["doctor", "--json", "--logs"])

    out = json.loads(capsys.readouterr().out)
    assert rc == 1  # a FAIL check
    assert out["host_checks"][0]["status"] == "WARN"
    assert out["domain_checks"][0]["status"] == "FAIL"
    assert out["logs"] == {"dom": ["/x.log"]}


def test_doctor_json_check_has_id_and_name_and_no_progress(capsys, monkeypatch):
    monkeypatch.setitem(
        diagnostics._CHECKS,
        "dmabuf",
        diagnostics.CheckSpec("dmabuf", lambda: Check(Status.FAIL, "missing")),
    )
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: True, raising=False)

    rc = cli.main(["doctor", "--check", "dmabuf", "--json"])

    out = json.loads(capsys.readouterr().out)  # stdout is exactly one JSON document
    assert rc == 1
    assert out == {
        "host_checks": [
            {"id": "dmabuf", "name": "dmabuf", "status": "FAIL", "detail": "missing", "method": "", "fix": ""}
        ]
    }


def test_doctor_json_fix(capsys, monkeypatch):
    check = Check(Status.FAIL, fix_bdfs=["0000:81:00.0"])
    monkeypatch.setattr(
        diagnostics,
        "_CHECKS",
        {"pci-acs": diagnostics.CheckSpec("PCIe ACS", lambda: check, lambda bdfs, dry_run: (["cmd"], False, "boom"))},
    )

    rc = cli.main(["doctor", "--fix", "pci-acs", "--dry-run", "--json"])

    out = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert out == {
        "dry_run": True,
        "fixes": [{"id": "pci-acs", "name": "PCIe ACS", "status": "FAIL", "commands": ["cmd"], "detail": "boom"}],
    }
