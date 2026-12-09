# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""backend/binding.py: bind command construction and BOUND-line parsing."""

from __future__ import annotations

import pytest

from scadactl.backend import binding

_DRIVE_HOLDERS = binding.drive_holders  # the autouse fixture stubs these module attributes
_LOADED_UNVME_MODULES = binding.loaded_unvme_modules
_UNLOAD_SCRIPT_INSTALLED = binding.unload_script_installed


def test_bind_drives_dry_run_includes_print_result():
    res = binding.bind_drives(["0000:01:00.0"], dry_run=True)
    assert res.ok
    assert "--non-interactive" in res.stdout
    assert "--print-result" in res.stdout


def test_parse_bound_set_maps_pci_to_dev_node():
    stdout = "BOUND 0000:01:00.0 unvme3\nBOUND 0000:02:00.0 unvme5\n"
    bound, unvme_by_pci = binding._parse_bound_set(stdout)
    assert bound == ["0000:01:00.0", "0000:02:00.0"]
    assert unvme_by_pci == {
        "0000:01:00.0": "/dev/unvme3",
        "0000:02:00.0": "/dev/unvme5",
    }


def test_parse_bound_set_empty_falls_back():
    bound, unvme_by_pci = binding._parse_bound_set("")
    assert bound == []
    assert unvme_by_pci == {}


def test_bind_drives_populates_result_from_bound_lines(monkeypatch):
    import subprocess

    def fake_run(cmd, dry_run):
        return subprocess.CompletedProcess(cmd, 0, stdout="BOUND 0000:01:00.0 unvme3\n", stderr="")

    monkeypatch.setattr(binding, "_run", fake_run)
    res = binding.bind_drives(["0000:01:00.0"], dry_run=False)
    assert res.ok
    assert res.bound_pci == ["0000:01:00.0"]
    assert res.unvme_by_pci == {"0000:01:00.0": "/dev/unvme3"}


def test_bind_drives_no_bound_lines_yields_empty_set(monkeypatch):
    import subprocess

    # Script exits 0 but emits no BOUND lines (all binds failed via `|| true`).
    # bound_pci must stay EMPTY -- not fall back to the requested set -- so apply's
    # completeness check can tell "nothing confirmed" from "all confirmed".
    def fake_run(cmd, dry_run):
        return subprocess.CompletedProcess(cmd, 0, stdout="no results here\n", stderr="")

    monkeypatch.setattr(binding, "_run", fake_run)
    res = binding.bind_drives(["0000:01:00.0", "0000:02:00.0"], dry_run=False)
    assert res.ok
    assert res.bound_pci == []
    assert res.unvme_by_pci == {}


def test_unbind_drives_reports_only_drives_confirmed_on_nvme(monkeypatch):
    import subprocess

    # Counterpart of the BOUND set: released_pci comes from the resulting sysfs
    # driver, not from the script's exit status.
    monkeypatch.setattr(binding, "_run", lambda cmd, dry_run: subprocess.CompletedProcess(cmd, 0, "", ""))
    drivers = {"0000:01:00.0": "nvme", "0000:02:00.0": "unvme", "0000:03:00.0": None}
    monkeypatch.setattr(binding, "_pci_driver", drivers.get)
    monkeypatch.setattr(binding, "_unvme_nodes_remain", lambda: True)
    res = binding.unbind_drives(list(drivers), dry_run=False)
    assert res.ok
    assert res.released_pci == ["0000:01:00.0"]
    assert res.loaded_modules == []


@pytest.mark.parametrize("nodes_remain, expected", [(True, []), (False, ["unvme"])])
def test_unbind_drives_reports_modules_only_once_no_unvme_drive_remains(monkeypatch, nodes_remain, expected):
    import subprocess

    # The script unloads the modules only when its targeted release left no
    # /dev/unvme* behind; a module still loaded is only a failure in that case.
    monkeypatch.setattr(binding, "_run", lambda cmd, dry_run: subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(binding, "_pci_driver", lambda pci: "nvme")
    monkeypatch.setattr(binding, "_unvme_nodes_remain", lambda: nodes_remain)
    monkeypatch.setattr(binding, "loaded_unvme_modules", lambda: ["unvme"])
    res = binding.unbind_drives(["0000:01:00.0"], dry_run=False)
    assert res.loaded_modules == expected


def test_unbind_drives_dry_run_reports_all_released():
    res = binding.unbind_drives(["0000:01:00.0"], dry_run=True)
    assert res.ok
    assert res.released_pci == ["0000:01:00.0"]


def test_unbind_all_reports_modules_still_loaded(monkeypatch):
    import subprocess

    monkeypatch.setattr(binding, "_run", lambda cmd, dry_run: subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(binding, "loaded_unvme_modules", _LOADED_UNVME_MODULES)
    monkeypatch.setattr(binding.os.path, "isdir", lambda p: p == "/sys/module/unvme")
    res = binding.unbind_all(dry_run=False)
    assert res.ok
    assert res.loaded_modules == ["unvme"]


def test_relative_script_override_is_rejected(monkeypatch):
    monkeypatch.setenv("SCADA_LOAD_SCRIPT", "scripts/scada-load-modules")
    with pytest.raises(ValueError, match="SCADA_LOAD_SCRIPT must be an absolute path"):
        binding.load_script_path()


def test_absolute_script_override_is_accepted(monkeypatch):
    monkeypatch.setenv("SCADA_LOAD_SCRIPT", "/opt/scada/bin/scada-load-modules")
    assert binding.load_script_path() == "/opt/scada/bin/scada-load-modules"


def test_unbind_all_releases_drives_on_unvme_by_pci_before_the_full_teardown(monkeypatch):
    import subprocess

    # The no-argument form only rebinds drives in the script's bookkeeping; a
    # drive bound some other way (e.g. adopted) is released by PCI first.
    calls = []
    monkeypatch.setattr(
        binding, "_run", lambda cmd, dry_run: calls.append(cmd[1:]) or subprocess.CompletedProcess(cmd, 0, "", "")
    )
    monkeypatch.setattr(binding, "_pci_driver", lambda pci: "nvme")
    monkeypatch.setattr(binding, "loaded_unvme_modules", lambda: [])
    res = binding.unbind_all(["0000:01:00.0", "0000:02:00.0"], dry_run=False)
    assert calls == [["0000:01:00.0", "0000:02:00.0"], []]
    assert res.ok and res.released_pci == ["0000:01:00.0", "0000:02:00.0"]


def test_unbind_all_skips_the_rmmod_when_a_drive_did_not_return(monkeypatch):
    import subprocess

    calls = []
    monkeypatch.setattr(
        binding, "_run", lambda cmd, dry_run: calls.append(cmd[1:]) or subprocess.CompletedProcess(cmd, 1, "", "stuck")
    )
    monkeypatch.setattr(binding, "_pci_driver", lambda pci: None)
    monkeypatch.setattr(binding, "loaded_unvme_modules", lambda: ["unvme"])
    res = binding.unbind_all(["0000:01:00.0"], dry_run=False)
    assert calls == [["0000:01:00.0"]]
    assert not res.ok and res.released_pci == []


def test_unbind_all_dry_run_shows_both_steps():
    res = binding.unbind_all(["0000:01:00.0"], dry_run=True)
    assert res.ok and res.released_pci == ["0000:01:00.0"]
    assert res.stdout.endswith("scada-unload-modules 0000:01:00.0 && /usr/sbin/scada-unload-modules")


def test_unvme_bound_pci_lists_the_driver_bindings(monkeypatch):
    monkeypatch.undo()  # the autouse fixture stubs this out
    monkeypatch.setattr(
        binding.glob,
        "glob",
        lambda pattern: ["/sys/bus/pci/drivers/unvme/0000:02:00.0", "/sys/bus/pci/drivers/unvme/0000:01:00.0"],
    )
    assert binding.unvme_bound_pci() == ["0000:01:00.0", "0000:02:00.0"]


def _unvme_class(monkeypatch, nodes):
    """Fake /sys/class/unvme: unvmeN -> the PCI address it publishes."""
    monkeypatch.setattr(binding.identity, "list_unvme_sysfs_names", lambda: sorted(nodes))
    monkeypatch.setattr(binding.identity, "read_unvme_sysfs_identity", lambda name: {"pci_bdf": nodes[name]})


def test_unload_script_installed(monkeypatch, tmp_path):
    script = tmp_path / "scada-unload-modules"
    monkeypatch.setenv("SCADA_UNLOAD_SCRIPT", str(script))
    assert not _UNLOAD_SCRIPT_INSTALLED()
    script.write_text("#!/bin/sh\n")
    assert _UNLOAD_SCRIPT_INSTALLED()


@pytest.mark.parametrize(
    "rc, stdout, stderr, expected",
    [
        (0, " 4242 4343", "/dev/unvme1:", [4242, 4343]),
        (1, "", "", []),
        # fuser exits 1 for a missing path too: any message means it could not tell.
        (1, "", "Specified filename /dev/unvme1 does not exist.", None),
        (2, "", "", None),
    ],
)
def test_drive_holders_reports_pids_from_fuser(monkeypatch, rc, stdout, stderr, expected):
    import subprocess

    _unvme_class(monkeypatch, {"unvme1": "0000:01:00.0"})
    monkeypatch.setattr(binding, "_is_char_device", lambda path: True)
    monkeypatch.setattr(binding.shutil, "which", lambda name: "/usr/bin/fuser")
    monkeypatch.setattr(
        binding.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, rc, stdout, stderr)
    )
    assert _DRIVE_HOLDERS(["0000:01:00.0", "0000:09:00.0"]) == {"0000:01:00.0": ("/dev/unvme1", expected)}


def test_drive_holders_unknown_when_the_dev_node_is_missing(monkeypatch):
    # sysfs still lists the drive, but /dev/unvme1 is absent (or not a character
    # device): fuser would report "idle", so use is unknown and the release refused.
    _unvme_class(monkeypatch, {"unvme1": "0000:01:00.0"})
    monkeypatch.setattr(binding.shutil, "which", lambda name: "/usr/bin/fuser")
    monkeypatch.setattr(binding.subprocess, "run", lambda *a, **k: pytest.fail("must not run fuser on a missing node"))
    monkeypatch.setattr(binding, "_is_char_device", lambda path: False)
    assert _DRIVE_HOLDERS(["0000:01:00.0"]) == {"0000:01:00.0": ("/dev/unvme1", None)}


def test_is_char_device(tmp_path):
    assert binding._is_char_device("/dev/null")
    assert not binding._is_char_device(str(tmp_path))
    assert not binding._is_char_device(str(tmp_path / "missing"))


def test_drive_holders_unknown_without_fuser_or_node(monkeypatch):
    _unvme_class(monkeypatch, {"unvme1": "0000:01:00.0"})
    monkeypatch.setattr(binding.shutil, "which", lambda name: None)
    # 0000:02:00.0 is on unvme but has no /dev node: use cannot be determined either.
    monkeypatch.setattr(binding, "_pci_driver", lambda pci: "unvme")
    assert _DRIVE_HOLDERS(["0000:01:00.0", "0000:02:00.0"]) == {
        "0000:01:00.0": ("/dev/unvme1", None),
        "0000:02:00.0": (None, None),
    }
