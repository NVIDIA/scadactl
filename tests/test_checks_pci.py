# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess

import pytest

from scadactl import checks_pci


_real_pci_device_label = checks_pci._pci_device_label
_real_c2c_attached_gpus = checks_pci._c2c_attached_gpus


@pytest.fixture(autouse=True)
def _no_lspci_names(monkeypatch):
    """Keep detail strings independent of the host's lspci; tests wanting names opt back in."""
    monkeypatch.setattr(checks_pci, "_pci_device_label", lambda bdf, use_sudo=False: bdf)
    monkeypatch.setattr(checks_pci, "_c2c_attached_gpus", lambda bdfs: [])


def _proc(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


_NO_CAPABILITY = (
    "setpci: 0000:81:00.0: Instance #0 of Capability 0010 not found - there are no capabilities with that id."
)


# --------------------------------------------------------------------------- #
# IOMMU
# --------------------------------------------------------------------------- #
def test_iommu_unclear_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_SYS_IOMMU_GROUPS", str(tmp_path / "nonexistent-groups"))
    monkeypatch.setattr(checks_pci, "_SYS_IOMMU_DEVICES", str(tmp_path / "nonexistent-devices"))

    check = checks_pci.check_iommu()

    assert check.status == checks_pci.Status.FAIL
    assert "state=unclear" in check.detail
    assert "groups=0" in check.detail
    assert "sysfs /sys/kernel/iommu_groups/*/type" in check.method


def _write_group_types(tmp_path, types):
    groups_dir = tmp_path / "iommu_groups"
    for i, t in enumerate(types):
        group_dir = groups_dir / str(i)
        group_dir.mkdir(parents=True)
        (group_dir / "type").write_text(t)
    return groups_dir


def test_iommu_live_state_on_passes(tmp_path, monkeypatch):
    groups_dir = _write_group_types(tmp_path, ["DMA-FQ", "DMA-FQ"])
    monkeypatch.setattr(checks_pci, "_SYS_IOMMU_GROUPS", str(groups_dir))

    check = checks_pci.check_iommu()

    assert check.status == checks_pci.Status.OK
    assert "state=on" in check.detail
    assert "groups=2" in check.detail


def test_iommu_live_state_passthrough_fails(tmp_path, monkeypatch):
    groups_dir = _write_group_types(tmp_path, ["identity", "identity"])
    monkeypatch.setattr(checks_pci, "_SYS_IOMMU_GROUPS", str(groups_dir))

    check = checks_pci.check_iommu()

    assert check.status == checks_pci.Status.FAIL
    assert "state=passthrough" in check.detail


def test_iommu_live_state_mixed_fails(tmp_path, monkeypatch):
    groups_dir = _write_group_types(tmp_path, ["identity", "DMA-FQ"])
    monkeypatch.setattr(checks_pci, "_SYS_IOMMU_GROUPS", str(groups_dir))

    check = checks_pci.check_iommu()

    assert check.status == checks_pci.Status.FAIL
    assert "state=mixed (on + passthrough)" in check.detail


def test_iommu_live_state_off_when_groups_dir_empty_fails(tmp_path, monkeypatch):
    groups_dir = tmp_path / "empty-groups"
    groups_dir.mkdir()
    monkeypatch.setattr(checks_pci, "_SYS_IOMMU_GROUPS", str(groups_dir))

    check = checks_pci.check_iommu()

    assert check.status == checks_pci.Status.FAIL
    assert "state=off" in check.detail
    assert "groups=0" in check.detail


# --------------------------------------------------------------------------- #
# shared helpers used by ACS/ATS's "empty, PM-suspended bridge" gate
# --------------------------------------------------------------------------- #
def test_sysfs_bdf_adds_domain_when_missing():
    assert checks_pci._sysfs_bdf("3f:02.0") == "0000:3f:02.0"
    assert checks_pci._sysfs_bdf("0000:3f:02.0") == "0000:3f:02.0"


def test_is_pci_runtime_suspended_true(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    power_dir = tmp_path / "0000:3f:02.0" / "power"
    power_dir.mkdir(parents=True)
    (power_dir / "runtime_status").write_text("suspended\n")

    assert checks_pci._is_pci_runtime_suspended("3f:02.0") is True


def test_is_pci_runtime_suspended_false_when_active(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    power_dir = tmp_path / "0000:81:00.0" / "power"
    power_dir.mkdir(parents=True)
    (power_dir / "runtime_status").write_text("active\n")

    assert checks_pci._is_pci_runtime_suspended("0000:81:00.0") is False


def test_is_pci_runtime_suspended_false_when_unreadable(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path / "nonexistent"))

    assert checks_pci._is_pci_runtime_suspended("3f:02.0") is False


def test_bridge_subtree_has_endpoint_true_for_endpoint_itself(monkeypatch):
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="00"))  # header type 0x00

    assert checks_pci._bridge_subtree_has_endpoint("setpci", "40:00.0", use_sudo=False) is True


def test_bridge_subtree_has_endpoint_false_for_empty_bridge_chain(monkeypatch):
    # 3f:02.0 -> 41:00.0 -> 42:00.0 -> (nothing): every node is a bridge (header
    # type 0x01), and the leaf has no children at all.
    tree = {"3f:02.0": ["41:00.0"], "41:00.0": ["42:00.0"], "42:00.0": []}
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="01"))  # all bridges
    monkeypatch.setattr(checks_pci, "_sysfs_children", lambda bdf: tree.get(bdf, []))

    assert checks_pci._bridge_subtree_has_endpoint("setpci", "3f:02.0", use_sudo=False) is False


def test_bridge_subtree_has_endpoint_true_when_nested_endpoint_present(monkeypatch):
    # 3e:00.0 -> 3f:00.0 -> 40:00.0 (a real endpoint): must not be treated as empty.
    tree = {"3e:00.0": ["3f:00.0"], "3f:00.0": ["40:00.0"], "40:00.0": []}
    headers = {"3e:00.0": "01", "3f:00.0": "01", "40:00.0": "00"}

    def fake_run(cmd):
        bdf = cmd[cmd.index("-s") + 1]
        return _proc(stdout=headers[bdf])

    monkeypatch.setattr(checks_pci, "_run", fake_run)
    monkeypatch.setattr(checks_pci, "_sysfs_children", lambda bdf: tree.get(bdf, []))

    assert checks_pci._bridge_subtree_has_endpoint("setpci", "3e:00.0", use_sudo=False) is True


def test_is_dead_bridge_requires_suspended_and_empty(monkeypatch):
    monkeypatch.setattr(checks_pci, "_sysfs_children", lambda bdf: [])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="01"))  # bridge

    monkeypatch.setattr(checks_pci, "_is_pci_runtime_suspended", lambda bdf: False)
    assert checks_pci._is_dead_bridge("setpci", "3f:02.0", use_sudo=False) is False  # active, not dead

    monkeypatch.setattr(checks_pci, "_is_pci_runtime_suspended", lambda bdf: True)
    assert checks_pci._is_dead_bridge("setpci", "3f:02.0", use_sudo=False) is True  # suspended + empty


def test_is_dead_bridge_false_for_suspended_endpoint(monkeypatch):
    # A real, currently-idle GPU/NVMe/NIC: suspended, but it IS the endpoint,
    # not an empty bridge -- must never be treated as "safe to skip".
    monkeypatch.setattr(checks_pci, "_is_pci_runtime_suspended", lambda bdf: True)
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="00"))  # header type 0x00

    assert checks_pci._is_dead_bridge("setpci", "40:00.0", use_sudo=False) is False


@pytest.mark.parametrize(
    "check_fn",
    [
        "check_pci_acs",
        "check_pci_ats",
        "check_pci_mrrs",
        "check_pci_relaxed_ordering",
        "check_pci_10bit_tags",
    ],
)
def test_pci_checks_report_unavailable_without_privilege(monkeypatch, check_fn):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, True))

    check = getattr(checks_pci, check_fn)()

    assert check.status == checks_pci.Status.FAIL
    assert "sudo" in check.detail


@pytest.mark.parametrize(
    "check_fn",
    [
        "check_pci_acs",
        "check_pci_ats",
        "check_pci_mrrs",
        "check_pci_relaxed_ordering",
        "check_pci_10bit_tags",
    ],
)
@pytest.mark.parametrize("result", [None, _proc(returncode=1)])
def test_pci_checks_fail_when_discovery_fails(monkeypatch, check_fn, result):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "which", lambda name: None)
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: result)

    check = getattr(checks_pci, check_fn)()

    assert check.status == checks_pci.Status.FAIL
    assert "lspci failed" in check.detail
    assert "pciutils" in check.fix
    assert not check.fix_bdfs


@pytest.mark.parametrize(
    "check_fn",
    [
        "check_pci_acs",
        "check_pci_ats",
        "check_pci_mrrs",
        "check_pci_relaxed_ordering",
        "check_pci_10bit_tags",
    ],
)
def test_pci_checks_no_devices_after_successful_discovery(monkeypatch, check_fn):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc())

    check = getattr(checks_pci, check_fn)()

    assert check.status == checks_pci.Status.OK
    assert "no PCI device(s) found" in check.detail


@pytest.mark.parametrize(
    "check_fn",
    [
        "check_pci_acs",
        "check_pci_ats",
        "check_pci_mrrs",
        "check_pci_relaxed_ordering",
        "check_pci_10bit_tags",
    ],
)
@pytest.mark.parametrize(
    "result",
    [
        None,
        _proc(returncode=1, stderr="Permission denied"),
        _proc(stdout="invalid"),
        _proc(),
    ],
)
def test_pci_checks_fail_on_register_probe_errors(monkeypatch, check_fn, result):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    monkeypatch.setattr(checks_pci, "_is_pci_runtime_suspended", lambda bdf: False)

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")
        if reg == "0A.w":
            return _proc(stdout="0108")
        return result

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = getattr(checks_pci, check_fn)()

    assert check.status == checks_pci.Status.FAIL
    assert "setpci" in check.detail
    assert "0000:81:00.0" in check.detail
    assert not check.fix_bdfs


@pytest.mark.parametrize(
    "check_fn",
    [
        "check_pci_acs",
        "check_pci_ats",
        "check_pci_mrrs",
        "check_pci_relaxed_ordering",
        "check_pci_10bit_tags",
    ],
)
def test_pci_checks_skip_explicitly_absent_capabilities(monkeypatch, check_fn):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    monkeypatch.setattr(checks_pci, "_is_pci_runtime_suspended", lambda bdf: False)

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")
        if reg == "0A.w":
            return _proc(stdout="0108")
        return _proc(returncode=1, stderr=_NO_CAPABILITY)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = getattr(checks_pci, check_fn)()

    assert check.status == checks_pci.Status.OK


@pytest.mark.parametrize(
    "check_fn,failed_reg",
    [
        ("check_pci_mrrs", "0A.w"),
        ("check_pci_mrrs", "CAP_EXP+0x08.w"),
        ("check_pci_10bit_tags", "CAP_EXP+0x24.l"),
        ("check_pci_10bit_tags", "CAP_EXP+0x28.w"),
    ],
)
def test_pci_checks_fail_when_later_register_read_fails(monkeypatch, check_fn, failed_reg):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    registers = {
        "0E.b": "00",
        "0A.w": "0108",
        "CAP_EXP+0x04.l": "00000002",
        "CAP_EXP+0x08.w": "2000",
        "CAP_EXP+0x24.l": "00020000",
    }

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == failed_reg:
            return _proc(returncode=1, stderr="Permission denied")
        return _proc(stdout=registers[reg])

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = getattr(checks_pci, check_fn)()

    assert check.status == checks_pci.Status.FAIL
    assert failed_reg in check.detail
    assert not check.fix_bdfs


# --------------------------------------------------------------------------- #
# PCIe ACS
# --------------------------------------------------------------------------- #
def test_pci_acs_no_relevant_devices(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: [])

    check = checks_pci.check_pci_acs()

    assert check.status == checks_pci.Status.OK
    assert "no PCI device(s)" in check.detail


def test_pci_acs_flags_enabled_device(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0", "0000:c1:00.0"])

    def fake_run(cmd):
        bdf = cmd[cmd.index("-s") + 1]
        value = "001d" if bdf == "0000:81:00.0" else "0000"
        return _proc(stdout=value)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_acs()

    assert check.status == checks_pci.Status.FAIL
    assert "0000:81:00.0" in check.detail
    assert "0000:c1:00.0" not in check.detail


def test_pci_acs_names_flagged_devices(monkeypatch):
    monkeypatch.setattr(checks_pci, "_pci_device_label", _real_pci_device_label)
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0002:00:00.0"])

    def fake_run(cmd):
        if cmd[0].endswith("lspci"):
            return _proc(stdout="0002:00:00.0 PCI bridge: NVIDIA Corporation Device 22b2 (rev a1)\n")
        return _proc(stdout="001d")

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_acs()

    assert "enabled on:\n0002:00:00.0 [NVIDIA Corporation Device 22b2]\n(Total" in check.detail
    assert check.fix_bdfs == ["0002:00:00.0"]


@pytest.mark.parametrize(
    "returncode, lspci_out, expected",
    [
        (0, "0000:81:00.0 3D controller: NVIDIA Corporation GB200 (rev a1)\n", "81:00.0 [NVIDIA Corporation GB200]"),
        (0, "", "81:00.0"),  # lspci has no name for it
        (1, "", "81:00.0"),  # lspci failed
    ],
)
def test_pci_device_label(monkeypatch, returncode, lspci_out, expected):
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(returncode=returncode, stdout=lspci_out))
    assert _real_pci_device_label("81:00.0") == expected


def test_pci_acs_ignores_bits_outside_req_cmplt_redir(monkeypatch):
    # bit 0 (SVE) set, but ReqRedir/CmpltRedir (bits 2-3) clear -> not flagged.
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="0001"))

    check = checks_pci.check_pci_acs()

    assert check.status == checks_pci.Status.OK


def test_pci_acs_flags_only_req_cmplt_redir_bits(monkeypatch):
    # bit 2 (ReqRedir) set alone -> flagged, even with nothing else set.
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="0004"))

    check = checks_pci.check_pci_acs()

    assert check.status == checks_pci.Status.FAIL
    assert "0000:81:00.0" in check.detail


def test_pci_acs_all_disabled(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="0000"))

    check = checks_pci.check_pci_acs()

    assert check.status == checks_pci.Status.OK
    assert "(Total 1 ACS-capable PCI device(s) checked)" in check.detail
    assert "setpci -s <bdf> ECAP_ACS+0x6.w" in check.method


def test_pci_acs_skips_dead_bridge(monkeypatch):
    # Register still reads as ACS-enabled, but the device is an empty,
    # PM-suspended bridge -- skipped entirely rather than flagged.
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["3f:02.0"])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="001d"))
    monkeypatch.setattr(checks_pci, "_is_dead_bridge", lambda setpci, bdf, use_sudo: True)

    check = checks_pci.check_pci_acs()

    assert check.status == checks_pci.Status.OK
    assert "3f:02.0" not in check.detail


def test_pci_acs_check_carries_fix_bdfs(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="001d"))

    check = checks_pci.check_pci_acs()

    assert check.fix_bdfs == ["0000:81:00.0"]


def test_fix_pci_acs_dry_run_does_not_execute(monkeypatch):
    calls = []
    monkeypatch.setattr(checks_pci, "_run", lambda *a, **k: calls.append(a) or _proc())

    commands, ok, message = checks_pci.fix_pci_acs(["0000:81:00.0"], dry_run=True)

    assert not calls
    assert ok
    assert commands == ["setpci -s 0000:81:00.0 ECAP_ACS+0x6.w=0000:000c"]


def test_fix_pci_acs_requires_privilege(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, True))

    _, ok, message = checks_pci.fix_pci_acs(["0000:81:00.0"], dry_run=False)

    assert not ok
    assert "sudo" in message


@pytest.mark.parametrize(
    "fix_name,bdf,expected_write",
    [
        ("fix_pci_acs", "0000:81:00.0", "ECAP_ACS+0x6.w=0000:000c"),
        ("fix_pci_ats", "0000:81:00.0", "ECAP_ATS+0x6.w=8000:8000"),
        ("fix_pci_relaxed_ordering", "01:00.0", "CAP_EXP+0x08.w=0010:0010"),
        ("fix_pci_10bit_tags", "01:00.0", "CAP_EXP+0x28.w=1000:1000"),
    ],
)
def test_setpci_write_fixes_execute_expected_write(monkeypatch, fix_name, bdf, expected_write):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    calls = []

    def fake_run(cmd):
        calls.append(cmd)
        return _proc()

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    commands, ok, message = getattr(checks_pci, fix_name)([bdf], dry_run=False)

    assert ok
    assert commands == [f"setpci -s {bdf} {expected_write}"]
    assert calls[0][-1] == expected_write


# --------------------------------------------------------------------------- #
# PCIe ATS
# --------------------------------------------------------------------------- #
def test_pci_ats_flags_disabled_device(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0", "0000:83:00.0"])

    def fake_run(cmd):
        bdf = cmd[cmd.index("-s") + 1]
        # bit 15 set = enabled; only 81:00.0 has it enabled
        value = "8000" if bdf == "0000:81:00.0" else "0000"
        return _proc(stdout=value)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_ats()

    assert check.status == checks_pci.Status.FAIL
    assert "0000:83:00.0" in check.detail
    assert "0000:81:00.0" not in check.detail


def test_pci_ats_no_capable_devices(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(returncode=1, stderr=_NO_CAPABILITY))

    check = checks_pci.check_pci_ats()

    assert check.status == checks_pci.Status.OK
    assert "no ATS-capable" in check.detail


def test_pci_ats_all_enabled(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="8000"))

    check = checks_pci.check_pci_ats()

    assert check.status == checks_pci.Status.OK
    assert "(Total 1 ATS-capable PCI device(s) checked)" in check.detail
    assert "setpci -s <bdf> ECAP_ATS+0x6.w" in check.method


def test_pci_ats_skips_dead_bridge(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["3f:02.0"])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="0000"))
    monkeypatch.setattr(checks_pci, "_is_dead_bridge", lambda setpci, bdf, use_sudo: True)

    check = checks_pci.check_pci_ats()

    assert check.status == checks_pci.Status.OK
    assert "no ATS-capable" in check.detail


def test_pci_ats_check_carries_fix_bdfs(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="0000"))

    check = checks_pci.check_pci_ats()

    assert check.fix_bdfs == ["0000:81:00.0"]


# --------------------------------------------------------------------------- #
# PCIe MRRS
# --------------------------------------------------------------------------- #
def test_pci_mrrs_no_relevant_devices(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: [])

    check = checks_pci.check_pci_mrrs()

    assert check.status == checks_pci.Status.OK
    assert "no PCI device(s)" in check.detail


def test_pci_mrrs_fails_when_header_type_is_unreadable(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(returncode=1))

    check = checks_pci.check_pci_mrrs()

    assert check.status == checks_pci.Status.FAIL
    assert "0E.b" in check.detail


def test_pci_mrrs_skips_bridge_ports(monkeypatch):
    # Header type 0x01 (PCI-to-PCI bridge/switch port) -> excluded even though
    # it has a well-formed CAP_EXP structure with a mismatched MRRS.
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:80:00.0"])

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="01")
        if reg == "CAP_EXP+0x04.l":
            return _proc(stdout="00000002")
        if reg == "CAP_EXP+0x08.w":
            return _proc(stdout="5000")
        return _proc(returncode=1)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_mrrs()

    assert check.status == checks_pci.Status.OK
    assert "no PCIe endpoint device(s) found" in check.detail


def test_pci_mrrs_skips_non_requester_class(monkeypatch):
    # Header type 0x00 (non-bridge) but class 0600 (Host bridge) / 0880
    # (System peripheral) -- Intel chipset/uncore telemetry functions whose
    # MRRS field is hardware read-only, not a real Requester endpoint.
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["00:14.4"])

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")
        if reg == "0A.w":
            return _proc(stdout="0600")  # Host bridge
        if reg == "CAP_EXP+0x04.l":
            return _proc(stdout="00000001")
        if reg == "CAP_EXP+0x08.w":
            return _proc(stdout="0000")
        return _proc(returncode=1)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_mrrs()

    assert check.status == checks_pci.Status.OK
    assert "no PCIe endpoint device(s) found" in check.detail


def test_pci_mrrs_still_flags_suspended_endpoint(monkeypatch):
    # Unlike ACS/ATS, MRRS never evaluates bridges (the requester-class
    # filter already excludes everything that isn't storage/network/
    # display), so a suspended endpoint is a real, if idle, device and must
    # still be reported -- not silently skipped.
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["3f:02.0"])
    monkeypatch.setattr(checks_pci, "_is_pci_runtime_suspended", lambda bdf: True)

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")
        if reg == "0A.w":
            return _proc(stdout="0200")  # network -- a Requester class
        if reg == "CAP_EXP+0x04.l":
            return _proc(stdout="00000002")
        if reg == "CAP_EXP+0x08.w":
            return _proc(stdout="5000")
        return _proc(returncode=1)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_mrrs()

    assert check.status == checks_pci.Status.FAIL
    assert "3f:02.0" in check.detail


def test_pci_mrrs_flags_mismatched_device(monkeypatch):
    # GPU: MPS supported encoding 2 (512B), MRRS set to encoding 5 (4096B) -> mismatch.
    # NVMe: MPS supported encoding 1 (256B), MRRS matches at encoding 1 -> ok.
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0", "0000:c1:00.0"])

    def fake_run(cmd):
        bdf = cmd[cmd.index("-s") + 1]
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")
        if reg == "0A.w":
            return _proc(stdout="0200")  # network -- a Requester class
        if reg == "CAP_EXP+0x04.l":
            return _proc(stdout="00000002" if bdf == "0000:81:00.0" else "00000001")
        if reg == "CAP_EXP+0x08.w":
            return _proc(stdout="5000" if bdf == "0000:81:00.0" else "1000")
        return _proc(returncode=1)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_mrrs()

    assert check.status == checks_pci.Status.FAIL
    assert "0000:81:00.0" in check.detail
    assert "0000:c1:00.0" not in check.detail
    assert check.fix_bdfs == ["0000:81:00.0"]


def test_pci_mrrs_all_matched(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")
        if reg == "0A.w":
            return _proc(stdout="0108")  # storage -- a Requester class
        if reg == "CAP_EXP+0x04.l":
            return _proc(stdout="00000002")
        if reg == "CAP_EXP+0x08.w":
            return _proc(stdout="2000")
        return _proc(returncode=1)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_mrrs()

    assert check.status == checks_pci.Status.OK
    assert "(Total 1 storage/network/display PCIe endpoint(s) checked)" in check.detail
    assert "setpci -s <bdf> CAP_EXP+0x04.l" in check.method


def test_fix_pci_mrrs_reports_read_failure_without_writing(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    calls = []

    def fake_run(cmd):
        calls.append(cmd)
        return None

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    commands, ok, message = checks_pci.fix_pci_mrrs(["0000:81:00.0"], dry_run=False)

    assert not ok
    assert commands == []
    assert "setpci failed" in message
    assert len(calls) == 1
    assert calls[0][-1] == "CAP_EXP+0x04.l"


def test_fix_pci_mrrs_dry_run_does_not_write(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    write_calls = []

    def fake_run(cmd):
        if "=" in cmd[-1]:
            write_calls.append(cmd)
            return _proc()
        return _proc(stdout="00000002")

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    commands, ok, message = checks_pci.fix_pci_mrrs(["0000:81:00.0"], dry_run=True)

    assert ok
    assert not write_calls
    assert commands == ["setpci -s 0000:81:00.0 CAP_EXP+0x08.w=2000:7000"]


def test_fix_pci_mrrs_requires_privilege(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, True))

    _, ok, message = checks_pci.fix_pci_mrrs(["0000:81:00.0"], dry_run=False)

    assert not ok
    assert "sudo" in message


def test_fix_pci_mrrs_executes_setpci_write(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    write_calls = []

    def fake_run(cmd):
        if "=" in cmd[-1]:
            write_calls.append(cmd)
            return _proc()
        return _proc(stdout="00000002")

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    commands, ok, message = checks_pci.fix_pci_mrrs(["0000:81:00.0"], dry_run=False)

    assert ok
    assert commands == ["setpci -s 0000:81:00.0 CAP_EXP+0x08.w=2000:7000"]
    assert len(write_calls) == 1
    assert write_calls[0][-1] == "CAP_EXP+0x08.w=2000:7000"


# --------------------------------------------------------------------------- #
# PCIe Relaxed Ordering
# --------------------------------------------------------------------------- #
def test_pci_relaxed_ordering_no_relevant_devices(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="0600"))  # Host bridge class

    check = checks_pci.check_pci_relaxed_ordering()

    assert check.status == checks_pci.Status.OK
    assert "no storage/network/display PCIe endpoint(s) found" in check.detail


def test_pci_relaxed_ordering_includes_non_nvidia_display_controller(monkeypatch):
    # Any storage/network/display endpoint is checked, not just NVMe/NVIDIA.
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["04:00.0"])

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")  # endpoint
        if reg == "0A.w":
            return _proc(stdout="0300")  # VGA compatible controller
        if reg == "CAP_EXP+0x08.w":
            return _proc(stdout="0000")
        return _proc(returncode=1)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_relaxed_ordering()

    assert check.status == checks_pci.Status.WARN
    assert check.fix_bdfs == ["04:00.0"]


def test_pci_relaxed_ordering_flags_disabled_device(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["01:00.0"])

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")  # endpoint
        if reg == "0A.w":
            return _proc(stdout="0108")  # NVMe
        if reg == "CAP_EXP+0x08.w":
            return _proc(stdout="0000")  # relaxed ordering NOT set
        return _proc(returncode=1)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_relaxed_ordering()

    assert check.status == checks_pci.Status.WARN
    assert "relaxed ordering disabled on:\n01:00.0\n" in check.detail
    assert check.fix_bdfs == ["01:00.0"]


def test_pci_relaxed_ordering_enabled_on_all(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["01:00.0"])

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")  # endpoint
        if reg == "0A.w":
            return _proc(stdout="0108")
        if reg == "CAP_EXP+0x08.w":
            return _proc(stdout="0010")  # relaxed ordering enabled
        return _proc(returncode=1)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_relaxed_ordering()

    assert check.status == checks_pci.Status.OK
    assert "(Total 1 storage/network/display PCIe endpoint(s) checked)" in check.detail


@pytest.mark.parametrize("check_fn", ["check_pci_relaxed_ordering", "check_pci_10bit_tags"])
def test_tuning_checks_skip_endpoints_without_pcie_capability(monkeypatch, check_fn):
    # A class-matching endpoint with no CAP_EXP can't be evaluated, so it isn't counted.
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["04:00.0"])

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")
        if reg == "0A.w":
            return _proc(stdout="0300")
        return _proc(returncode=1, stderr=_NO_CAPABILITY)  # no CAP_EXP registers

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = getattr(checks_pci, check_fn)()

    assert check.status == checks_pci.Status.OK
    assert "no storage/network/display PCIe endpoint(s) found" in check.detail


# --------------------------------------------------------------------------- #
# PCIe 10-bit Tags
# --------------------------------------------------------------------------- #
def test_pci_10bit_tags_no_relevant_devices(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["0000:81:00.0"])
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: _proc(stdout="0600"))  # Host bridge class

    check = checks_pci.check_pci_10bit_tags()

    assert check.status == checks_pci.Status.OK
    assert "no storage/network/display PCIe endpoint(s) found" in check.detail


def test_pci_10bit_tags_identifies_nvme_by_class(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["01:00.0"])

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")  # endpoint
        if reg == "0A.w":
            return _proc(stdout="0108")  # NVMe
        if reg == "CAP_EXP+0x08.w":
            return _proc(stdout="0000")  # PCIe-capable
        if reg == "CAP_EXP+0x24.l":
            return _proc(stdout="00000000")  # 10-bit tag requester not supported
        if reg == "CAP_EXP+0x28.w":
            return _proc(stdout="0000")
        return _proc(returncode=1)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_10bit_tags()

    assert check.status == checks_pci.Status.OK
    assert (
        "no device supports 10-bit tag requests (Total 1 storage/network/display PCIe endpoint(s) checked)"
        in check.detail
    )


def test_pci_10bit_tags_flags_disabled_only_when_supported(monkeypatch):
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["01:00.0"])

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")  # endpoint
        if reg == "0A.w":
            return _proc(stdout="0108")
        if reg == "CAP_EXP+0x08.w":
            return _proc(stdout="0000")  # PCIe-capable
        if reg == "CAP_EXP+0x24.l":
            return _proc(stdout="00020000")  # 10-bit tag requester supported
        if reg == "CAP_EXP+0x28.w":
            return _proc(stdout="0000")  # but not enabled
        return _proc(returncode=1)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_10bit_tags()

    assert check.status == checks_pci.Status.WARN
    assert "10-bit tags disabled (but supported) on:\n01:00.0\n" in check.detail
    assert check.fix_bdfs == ["01:00.0"]


def test_pci_10bit_tags_does_not_flag_unsupported(monkeypatch):
    # devcap2 bit17 unset -> not supported -> devctl2 bit12 being 0 is expected, not flagged.
    monkeypatch.setattr(checks_pci, "_resolve_sudo", lambda: (False, False))
    monkeypatch.setattr(checks_pci, "_all_pci_bdfs", lambda use_sudo: ["01:00.0"])

    def fake_run(cmd):
        reg = cmd[-1]
        if reg == "0E.b":
            return _proc(stdout="00")  # endpoint
        if reg == "0A.w":
            return _proc(stdout="0108")
        if reg == "CAP_EXP+0x08.w":
            return _proc(stdout="0000")  # PCIe-capable
        if reg == "CAP_EXP+0x24.l":
            return _proc(stdout="00000000")  # not supported
        if reg == "CAP_EXP+0x28.w":
            return _proc(stdout="0000")
        return _proc(returncode=1)

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    check = checks_pci.check_pci_10bit_tags()

    assert check.status == checks_pci.Status.OK


# --------------------------------------------------------------------------- #
# PCIe link speed
# --------------------------------------------------------------------------- #
def _sysfs_dev(root, bdf, pci_class, vendor, cur, max_speed, parent=None):
    """Create a fake sysfs device; nests under `parent` dir so realpath reveals topology."""
    base = parent if parent is not None else root
    d = base / bdf
    d.mkdir()
    (d / "class").write_text(pci_class + "\n")
    (d / "vendor").write_text(vendor + "\n")
    (d / "current_link_speed").write_text(cur + "\n")
    (d / "max_link_speed").write_text(max_speed + "\n")
    if parent is not None:
        (root / bdf).symlink_to(d)
    return d


def _root_port(tmp_path, bdf="0000:00:01.0", max_speed="32.0 GT/s PCIe"):
    return _sysfs_dev(tmp_path, bdf, "0x060400", "0x8086", max_speed, max_speed)


def test_pci_generation_ok_when_all_match_platform(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    port = _root_port(tmp_path)
    _sysfs_dev(tmp_path, "0000:01:00.0", "0x030200", "0x10de", "32.0 GT/s PCIe", "32.0 GT/s PCIe", parent=port)
    _sysfs_dev(tmp_path, "0000:02:00.0", "0x010802", "0x144d", "32.0 GT/s PCIe", "32.0 GT/s PCIe")

    check = checks_pci.check_pci_generation()

    assert check.status == checks_pci.Status.OK
    assert "(PCIe Gen5)" in check.detail
    assert "Total 2 device(s) checked" in check.detail


def test_pci_generation_platform_is_highest_root_port(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    _root_port(tmp_path, "0000:00:01.0", "16.0 GT/s PCIe")
    _root_port(tmp_path, "0000:80:01.0", "32.0 GT/s PCIe")
    _sysfs_dev(tmp_path, "0000:01:00.0", "0x010802", "0x144d", "16.0 GT/s PCIe", "16.0 GT/s PCIe")

    check = checks_pci.check_pci_generation()

    assert check.status == checks_pci.Status.WARN
    assert "platform is PCIe Gen5" in check.detail
    assert "01:00.0 (Gen4)" in check.detail
    assert not check.fix_bdfs


def test_pci_generation_ignores_non_root_ports_for_platform(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    port = _root_port(tmp_path, max_speed="16.0 GT/s PCIe")
    # A downstream switch port advertising Gen5 must not raise the platform value.
    sw = _sysfs_dev(tmp_path, "0000:01:00.0", "0x060400", "0x1000", "16.0 GT/s PCIe", "32.0 GT/s PCIe", parent=port)
    _sysfs_dev(tmp_path, "0000:02:00.0", "0x030200", "0x10de", "16.0 GT/s PCIe", "32.0 GT/s PCIe", parent=sw)

    check = checks_pci.check_pci_generation()

    assert check.status == checks_pci.Status.OK
    assert "(PCIe Gen4)" in check.detail


def test_pci_generation_ignores_other_devices_and_unknown_speed(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    _root_port(tmp_path)
    _sysfs_dev(tmp_path, "0000:03:00.0", "0x020000", "0x15b3", "2.5 GT/s PCIe", "32.0 GT/s PCIe")  # NIC
    _sysfs_dev(tmp_path, "0000:04:00.0", "0x030000", "0x1a03", "2.5 GT/s PCIe", "32.0 GT/s PCIe")  # non-NVIDIA VGA
    _sysfs_dev(tmp_path, "0000:05:00.0", "0x030200", "0x10de", "Unknown", "Unknown")

    check = checks_pci.check_pci_generation()

    assert check.status == checks_pci.Status.OK
    assert "no GPU/NVMe device(s) reporting link speed" in check.detail


def test_pci_generation_skips_when_no_root_port_reports_speed(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    _sysfs_dev(tmp_path, "0000:01:00.0", "0x010802", "0x144d", "16.0 GT/s PCIe", "16.0 GT/s PCIe")

    check = checks_pci.check_pci_generation()

    assert check.status == checks_pci.Status.OK
    assert "platform PCIe version not reported" in check.detail


def test_pci_generation_unreadable_sysfs_warns(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path / "nonexistent"))

    assert checks_pci.check_pci_generation().status == checks_pci.Status.WARN


def test_pci_link_speed_ok_at_device_max(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    _sysfs_dev(tmp_path, "0000:01:00.0", "0x030200", "0x10de", "32.0 GT/s PCIe", "32.0 GT/s PCIe")
    _sysfs_dev(tmp_path, "0000:02:00.0", "0x010802", "0x144d", "16.0 GT/s PCIe", "16.0 GT/s PCIe")

    check = checks_pci.check_pci_link_speed()

    assert check.status == checks_pci.Status.OK
    assert "Total 2 device(s) checked" in check.detail


def test_pci_link_speed_warns_below_device_max(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    _sysfs_dev(tmp_path, "0000:01:00.0", "0x010802", "0x144d", "8.0 GT/s PCIe", "16.0 GT/s PCIe")

    check = checks_pci.check_pci_link_speed()

    assert check.status == checks_pci.Status.WARN
    assert "01:00.0 (current link Gen3, supports Gen4)" in check.detail
    assert not check.fix_bdfs


def test_pci_link_speed_ignores_other_devices_and_unknown_speed(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    _sysfs_dev(tmp_path, "0000:03:00.0", "0x020000", "0x15b3", "2.5 GT/s PCIe", "32.0 GT/s PCIe")  # NIC
    _sysfs_dev(tmp_path, "0000:05:00.0", "0x030200", "0x10de", "Unknown", "Unknown")

    check = checks_pci.check_pci_link_speed()

    assert check.status == checks_pci.Status.OK
    assert "no GPU/NVMe device(s) reporting link speed" in check.detail


def test_pci_link_speed_unreadable_sysfs_warns(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path / "nonexistent"))

    assert checks_pci.check_pci_link_speed().status == checks_pci.Status.WARN


# --------------------------------------------------------------------------- #
# PCIe link width
# --------------------------------------------------------------------------- #
def _width_dev(root, bdf, pci_class, vendor, cur, max_width, parent=None):
    d = _sysfs_dev(root, bdf, pci_class, vendor, "16.0 GT/s PCIe", "16.0 GT/s PCIe", parent=parent)
    (d / "current_link_width").write_text(f"{cur}\n")
    (d / "max_link_width").write_text(f"{max_width}\n")
    return d


def test_pci_link_width_ok_at_full_width(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    port = _width_dev(tmp_path, "0000:00:01.0", "0x060400", "0x8086", 16, 16)
    _width_dev(tmp_path, "0000:01:00.0", "0x030200", "0x10de", 16, 16, parent=port)
    _width_dev(tmp_path, "0000:02:00.0", "0x010802", "0x144d", 4, 4)

    check = checks_pci.check_pci_link_width()

    assert check.status == checks_pci.Status.OK
    assert "Total 2 device(s) checked" in check.detail


def test_pci_link_width_warns_when_narrower_than_capability(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    port = _width_dev(tmp_path, "0000:00:01.0", "0x060400", "0x8086", 16, 16)
    _width_dev(tmp_path, "0000:01:00.0", "0x030200", "0x10de", 8, 16, parent=port)

    check = checks_pci.check_pci_link_width()

    assert check.status == checks_pci.Status.WARN
    assert "01:00.0 (current link x8, supports x16)" in check.detail
    assert not check.fix_bdfs


def test_pci_link_width_ignores_other_devices_and_unreported(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    _width_dev(tmp_path, "0000:03:00.0", "0x020000", "0x15b3", 1, 16)  # NIC
    _width_dev(tmp_path, "0000:04:00.0", "0x030200", "0x10de", 0, 0)  # unreported

    check = checks_pci.check_pci_link_width()

    assert check.status == checks_pci.Status.OK
    assert "no GPU/NVMe device(s) reporting link width" in check.detail


def test_pci_link_width_unreadable_sysfs_warns(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path / "nonexistent"))

    assert checks_pci.check_pci_link_width().status == checks_pci.Status.WARN


# --------------------------------------------------------------------------- #
# C2C-attached GPUs are skipped by the link gen/speed/width checks
# --------------------------------------------------------------------------- #
def _c2c_gpu_below_platform(tmp_path):
    """A GPU at Gen4 x1 of Gen5 x16 behind a Gen5 root port."""
    port = _root_port(tmp_path)
    gpu = _sysfs_dev(tmp_path, "0009:01:00.0", "0x030200", "0x10de", "16.0 GT/s PCIe", "32.0 GT/s PCIe", parent=port)
    (gpu / "current_link_width").write_text("1\n")
    (gpu / "max_link_width").write_text("16\n")


def _mark_c2c(monkeypatch, *bdfs):
    monkeypatch.setattr(checks_pci, "_c2c_attached_gpus", lambda all_bdfs: [b for b in all_bdfs if b in bdfs])


def test_c2c_attached_gpus_detects_via_nvidia_smi(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    _sysfs_dev(tmp_path, "0009:01:00.0", "0x030200", "0x10de", "16.0 GT/s PCIe", "32.0 GT/s PCIe")
    _sysfs_dev(tmp_path, "0019:01:00.0", "0x030200", "0x10de", "32.0 GT/s PCIe", "32.0 GT/s PCIe")
    _sysfs_dev(tmp_path, "0000:02:00.0", "0x010802", "0x144d", "16.0 GT/s PCIe", "16.0 GT/s PCIe")
    monkeypatch.setattr(checks_pci, "which", lambda name: "/usr/bin/nvidia-smi")
    queried = []

    def fake_run(cmd):
        queried.append(cmd[cmd.index("-i") + 1])
        if cmd[cmd.index("-i") + 1] == "0009:01:00.0":
            return _proc(stdout="GPU 0: GH200\n\t C2C Link 0: 44.712 GB/s\n")
        return _proc(returncode=6, stdout="No devices were found\n")

    monkeypatch.setattr(checks_pci, "_run", fake_run)

    result = _real_c2c_attached_gpus(["0000:02:00.0", "0009:01:00.0", "0019:01:00.0"])

    assert result == ["0009:01:00.0"]
    assert queried == ["0009:01:00.0", "0019:01:00.0"]  # the NVMe drive is never asked


@pytest.mark.parametrize(
    "smi, run_result",
    [
        pytest.param(None, None, id="no-nvidia-smi"),
        pytest.param("/usr/bin/nvidia-smi", None, id="command-failed"),
        pytest.param("/usr/bin/nvidia-smi", _proc(stdout="GPU 0: H100\n"), id="no-c2c-links"),
        pytest.param("/usr/bin/nvidia-smi", _proc(returncode=6, stdout="No devices were found\n"), id="no-devices"),
    ],
)
def test_c2c_attached_gpus_treats_anything_else_as_pcie(tmp_path, monkeypatch, smi, run_result):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    _sysfs_dev(tmp_path, "0009:01:00.0", "0x030200", "0x10de", "16.0 GT/s PCIe", "32.0 GT/s PCIe")
    monkeypatch.setattr(checks_pci, "which", lambda name: smi)
    monkeypatch.setattr(checks_pci, "_run", lambda cmd: run_result)

    assert _real_c2c_attached_gpus(["0009:01:00.0"]) == []


@pytest.mark.parametrize("check_fn", ["check_pci_generation", "check_pci_link_speed", "check_pci_link_width"])
def test_link_checks_skip_c2c_gpu_and_say_so(tmp_path, monkeypatch, check_fn):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    _c2c_gpu_below_platform(tmp_path)
    _mark_c2c(monkeypatch, "0009:01:00.0")

    check = getattr(checks_pci, check_fn)()

    assert check.status == checks_pci.Status.OK
    assert "Skipped C2C-attached GPU(s), PCIe link not applicable:\n0009:01:00.0" in check.detail


def test_pci_link_speed_skips_c2c_gpu_but_still_flags_others(tmp_path, monkeypatch):
    monkeypatch.setattr(checks_pci, "_PCI_SYSFS_DEVICES", str(tmp_path))
    _c2c_gpu_below_platform(tmp_path)
    _sysfs_dev(tmp_path, "0000:02:00.0", "0x010802", "0x144d", "8.0 GT/s PCIe", "16.0 GT/s PCIe")
    _mark_c2c(monkeypatch, "0009:01:00.0")

    check = checks_pci.check_pci_link_speed()

    assert check.status == checks_pci.Status.WARN
    assert "02:00.0 (current link Gen3, supports Gen4)" in check.detail
    assert "0009:01:00.0 (current" not in check.detail
    assert "(Total 1 GPU/NVMe device(s) checked)\nSkipped C2C-attached GPU(s)" in check.detail
