# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Interactive wizard display uses host-visible NVMe names."""

from __future__ import annotations

import pytest

from scadactl import wizard as wizard_mod
from scadactl.wizard import ConfigWizard


def test_drive_table_uses_lsblk_name(inventory, capsys):
    wizard = ConfigWizard(inventory, "demo")

    wizard._print_drive_table([inventory.drives[0]], inventory.gpus[0])

    output = capsys.readouterr().out
    assert "host device name" in output
    assert "nvme2n1" in output
    assert "nvme0" not in output


def test_drive_display_name_uses_namespace_basename(inventory):
    wizard = ConfigWizard(inventory, "demo")

    assert wizard._drive_display_name(inventory.drives[0]) == "nvme2n1"


def test_select_drives_accepts_lsblk_name(inventory, monkeypatch):
    wizard = ConfigWizard(inventory, "demo")
    monkeypatch.setattr(wizard_mod, "_prompt", lambda *args, **kwargs: "nvme2n1")

    selected = wizard._select_drives(inventory.gpus[0])

    assert [d.serial for d in selected] == ["S111"]


@pytest.mark.parametrize(
    ("available", "reason", "warning_label"),
    [
        (False, "mounted at /boot/efi", "unavailable - mounted at /boot/efi"),
        (None, None, "unknown"),
        (True, None, None),
    ],
)
def test_selected_drive_availability_warning(inventory, monkeypatch, capsys, available, reason, warning_label):
    drive = inventory.drives[0]
    drive.available = available
    drive.unavailable_reason = reason
    wizard = ConfigWizard(inventory, "demo")
    monkeypatch.setattr(wizard_mod, "_prompt", lambda *args, **kwargs: "nvme2n1")

    selected = wizard._select_drives(inventory.gpus[0])

    assert selected == [drive]
    output = capsys.readouterr().out
    if warning_label is None:
        assert "WARNING:" not in output
    else:
        assert f"WARNING: nvme2n1 is not available ({warning_label}); selecting it anyway." in output


@pytest.mark.parametrize(("tty", "no_color", "colored"), [(True, None, True), (True, "1", False), (False, None, False)])
def test_selected_drive_warning_respects_terminal_and_no_color(inventory, monkeypatch, capsys, tty, no_color, colored):
    inventory.drives[0].available = False
    wizard = ConfigWizard(inventory, "demo")
    monkeypatch.setattr(wizard_mod, "_prompt", lambda *args, **kwargs: "nvme2n1")
    monkeypatch.setattr(wizard_mod.sys.stdout, "isatty", lambda: tty)
    if no_color is None:
        monkeypatch.delenv("NO_COLOR", raising=False)
    else:
        monkeypatch.setenv("NO_COLOR", no_color)

    assert wizard._select_drives(inventory.gpus[0]) == [inventory.drives[0]]

    output = capsys.readouterr().out
    assert "WARNING:" in output
    assert ("\033[33m" in output) == colored
