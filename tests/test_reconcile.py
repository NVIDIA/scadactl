# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconciliation planning: classify each desired domain into apply's action."""

from __future__ import annotations

import pytest

from scadactl import apply as apply_mod
from scadactl import config as config_mod
from scadactl import registry as registry_mod
from scadactl import reconcile as rec
from scadactl.reconcile import DomainAction
from scadactl.models import (
    Config,
    Domain,
    Drive,
    DriveRef,
    GPU,
    Inventory,
    Registry,
    RegistryDomain,
    RegistryDrive,
)

ALIVE = lambda rd: True  # noqa: E731 - test-only liveness stubs
DEAD = lambda rd: False  # noqa: E731
FREE = lambda dev: False  # noqa: E731 - device confirmed not in use
HELD = lambda dev: True  # noqa: E731 - device in active use
UNKNOWN = lambda dev: None  # noqa: E731 - usage indeterminate (no fuser/probe error)


def _inventory(driver="nvme") -> Inventory:
    gpus = [
        GPU(alias="gpu0", smi_index=0, uuid="GPU-1111", pci_bus_id="0000:81:00.0", name="H100"),
        GPU(alias="gpu1", smi_index=1, uuid="GPU-2222", pci_bus_id="0000:82:00.0", name="H100"),
    ]
    drives = [
        Drive(
            alias="nvme0",
            linux_device="/dev/unvme0" if driver == "unvme" else "/dev/nvme2n1",
            serial="S111",
            pci_bus_id="0000:83:00.0",
            driver=driver,
        ),
        Drive(
            alias="nvme1",
            linux_device="/dev/unvme1" if driver == "unvme" else "/dev/nvme3n1",
            serial="S222",
            pci_bus_id="0000:84:00.0",
            driver=driver,
        ),
    ]
    return Inventory(gpus=gpus, drives=drives)


def _config() -> Config:
    return Config(
        name="c",
        domains=[
            Domain(
                name="d0",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                drives=[DriveRef(serial="S111", pci_bus_id="0000:83:00.0")],
            ),
            Domain(
                name="d1",
                gpu_uuid="GPU-2222",
                gpu_pci_bus_id="0000:82:00.0",
                drives=[DriveRef(serial="S222", pci_bus_id="0000:84:00.0")],
            ),
        ],
    )


def _plan(config, inventory, existing, **kw):
    desired = apply_mod.build_registry_domains(config, inventory)
    return rec.plan_reconciliation(config, inventory, existing, desired, **kw)


def _active_registry(config, inventory) -> Registry:
    """A registry with `config` active and its domains recorded (matching desired)."""
    desired = apply_mod.build_registry_domains(config, inventory)
    return registry_mod.reconcile_add_config(Registry(), config.name, desired)


def _bind_targets(config, inventory):
    """The drives apply binds: those of the config not yet on unvme."""
    return apply_mod._module_up_targets(apply_mod.build_registry_domains(config, inventory), inventory)[1]


# --------------------------------------------------------------------------- #
def test_fresh_apply_builds_all_and_binds_all():
    plan = _plan(_config(), _inventory("nvme"), Registry())
    assert plan.ok and not plan.active
    assert [d.action for d in plan.domains] == [DomainAction.BUILD, DomainAction.BUILD]
    assert _bind_targets(_config(), _inventory("nvme")) == ["0000:83:00.0", "0000:84:00.0"]
    assert plan.adopt_pci() == []
    assert len(plan.actionable()) == 2


def test_unchanged_reapply_is_all_noop():
    cfg, inv = _config(), _inventory("unvme")  # already bound + running
    plan = _plan(cfg, inv, _active_registry(cfg, inv), is_alive=ALIVE)
    assert plan.ok and plan.active
    assert all(d.action == DomainAction.NOOP for d in plan.domains)
    assert plan.actionable() == []
    assert plan.adopt_pci() == [] and _bind_targets(cfg, inv) == []


def test_dead_managed_domain_self_heals():
    cfg, inv = _config(), _inventory("unvme")
    reg = _active_registry(cfg, inv)
    # d0 dead, d1 alive.
    alive = lambda rd: rd.name != "d0"  # noqa: E731
    plan = _plan(cfg, inv, reg, is_alive=alive)
    by = {d.name: d for d in plan.domains}
    assert by["d0"].action == DomainAction.SELF_HEAL
    assert by["d1"].action == DomainAction.NOOP
    # Drives already bound to unvme -> self-heal rebinds nothing.
    assert _bind_targets(cfg, inv) == []


def test_self_heal_rebinds_a_drive_that_fell_back_to_nvme():
    cfg = _config()
    inv = _inventory("unvme")
    inv.drives[0].driver = "nvme"  # d0's drive lost its unvme binding
    inv.drives[0].linux_device = "/dev/nvme2n1"
    plan = _plan(cfg, inv, _active_registry(cfg, inv), is_alive=DEAD)
    by = {d.name: d for d in plan.domains}
    assert by["d0"].action == DomainAction.SELF_HEAL
    assert _bind_targets(cfg, inv) == ["0000:83:00.0"]


def test_active_config_with_changed_definition_is_incompatible():
    cfg, inv = _config(), _inventory("unvme")
    reg = _active_registry(cfg, inv)
    reg.domains[0].server_env = {"SCADA_NUM_QUEUE_PAIRS": "16"}  # drifted from file
    plan = _plan(cfg, inv, reg, is_alive=ALIVE)
    assert not plan.ok
    assert any("different definition for domain d0" in e for e in plan.errors)
    assert any("stop it" in e for e in plan.errors)


def test_active_config_builds_a_domain_with_no_record():
    # d1 has no record (left out by `apply --domains d0`, or added to the file): it is built.
    cfg, inv = _config(), _inventory("nvme")
    reg = _active_registry(cfg, inv)
    reg.domains = [d for d in reg.domains if d.name != "d1"]  # registry only has d0
    plan = _plan(cfg, inv, reg, is_alive=ALIVE)
    assert plan.ok and plan.active
    assert [(d.name, d.action) for d in plan.domains] == [("d0", DomainAction.NOOP), ("d1", DomainAction.BUILD)]


def test_active_config_with_removed_domain_is_incompatible():
    cfg, inv = _config(), _inventory("unvme")
    reg = _active_registry(cfg, inv)
    cfg.domains = cfg.domains[:1]  # the file no longer defines d1, which runs
    plan = _plan(cfg, inv, reg, is_alive=ALIVE)
    assert not plan.ok
    assert any("domain(s) it no longer defines (d1)" in e for e in plan.errors)


def _grouped_registry(config, inventory, groups, running=None) -> Registry:
    """`config` active with `groups`, running the domains named in `running` (None: all)."""
    desired = [d for d in apply_mod.build_registry_domains(config, inventory) if running is None or d.name in running]
    return registry_mod.reconcile_add_config(Registry(), config.name, desired, domain_groups=groups)


@pytest.mark.parametrize(
    "groups",
    [
        {"pair": ["d1"]},  # d0 left the group
        {"pair": ["d1", "d0"]},  # member order: clients get the domains in this order
        {"duo": ["d0", "d1"]},  # renamed
        {"pair": ["d0", "d1"], "solo0": ["d0"]},  # a new name for a running domain
    ],
)
def test_active_config_with_changed_groups_is_incompatible(groups):
    cfg, inv = _config(), _inventory("unvme")
    reg = _grouped_registry(cfg, inv, {"pair": ["d0", "d1"]})
    cfg.domain_groups = groups
    plan = _plan(cfg, inv, reg, is_alive=ALIVE)
    assert not plan.ok
    assert plan.errors == [
        "config 'c' is active with different domain groups for its running domains "
        f"(registered: {{'pair': ['d0', 'd1']}}; requested: {registry_mod.groups_of(groups, {'d0', 'd1'})}); "
        "stop it (scadactl stop --config c) then apply the new version"
    ]


def test_group_changes_that_touch_no_running_domain_are_allowed():
    # Only d0 runs. A new group of d1, and `all` gaining d1, leave d0's groups as they were.
    cfg, inv = _config(), _inventory("nvme")
    reg = _grouped_registry(cfg, inv, {"all": ["d0", "d1"]}, running=["d0"])
    cfg.domain_groups = {"all": ["d0", "d1"], "solo1": ["d1"]}
    plan = _plan(cfg, inv, reg, is_alive=ALIVE)
    assert plan.ok, plan.errors
    assert [(d.name, d.action) for d in plan.domains] == [("d0", DomainAction.NOOP), ("d1", DomainAction.BUILD)]


def test_empty_groups_from_an_older_registry_are_not_a_change():
    # A partial stop must not leave an empty group like "solo0": [] behind.
    cfg, inv = _config(), _inventory("nvme")
    reg = _grouped_registry(cfg, inv, {"pair": ["d0", "d1"]}, running=["d1"])
    reg.configs[0].domain_groups = {"pair": ["d1"], "solo0": []}
    cfg.domain_groups = {"pair": ["d0", "d1"], "solo0": ["d0"]}
    assert _plan(cfg, inv, reg, is_alive=ALIVE).ok


def test_two_domains_naming_one_device_differently_conflict():
    # Validation compares selectors as written; the plan compares what they resolve to.
    cfg, inv = _config(), _inventory("nvme")
    cfg.domains[0].gpu_pci_bus_id = ""  # d0: GPU by UUID, drive by serial
    cfg.domains[0].drives = [DriveRef(serial="S111", pci_bus_id="")]
    cfg.domains[1].gpu_uuid = ""  # d1: the same GPU and drive by PCI
    cfg.domains[1].gpu_pci_bus_id = "0000:81:00.0"
    cfg.domains[1].drives = [DriveRef(serial="", pci_bus_id="0000:83:00.0")]

    plan = _plan(cfg, inv, Registry())

    assert plan.errors == [
        "domains d0 and d1 both use GPU GPU-1111; a device belongs to one domain",
        "domains d0 and d1 both use drive 0000:83:00.0; a device belongs to one domain",
    ]


def test_resource_owned_by_other_active_config_conflicts():
    cfg, inv = _config(), _inventory("nvme")
    other = Registry(
        active_configs=["other"],
        domains=[
            RegistryDomain(
                name="o0",
                config="other",
                gpu_uuid="GPU-9",
                gpu_pci_bus_id="0000:aa:00.0",
                host_cuda_visible_devices="0",
                socket="/s",
                drives=[RegistryDrive(linux_device_before_bind=None, serial="S111", pci_bus_id="0000:83:00.0")],
            )
        ],
    )
    plan = _plan(cfg, inv, other)
    assert not plan.ok
    assert any("managed by active config 'other'" in e for e in plan.errors)
    assert any("stop --config other" in e for e in plan.errors)


def test_unmanaged_idle_unvme_drive_is_adopted():
    # e.g. the state `apply --module-only` leaves: bound, no registry owner, idle.
    cfg = _config()
    inv = _inventory("unvme")
    plan = _plan(cfg, inv, Registry(), device_in_use=FREE)
    assert plan.ok and not plan.active
    assert [d.action for d in plan.domains] == [DomainAction.ADOPT, DomainAction.ADOPT]
    assert plan.adopt_pci() == ["0000:83:00.0", "0000:84:00.0"]
    # Adopted drives keep their binding: nothing to unbind or rebind.
    assert _bind_targets(cfg, inv) == []


def test_unmanaged_unvme_drive_in_use_blocks_apply():
    cfg = _config()
    inv = _inventory("unvme")
    plan = _plan(cfg, inv, Registry(), device_in_use=HELD)
    assert not plan.ok
    assert any("held by a running process with no registry record" in e for e in plan.errors)


def test_unmanaged_unvme_drive_with_unknown_use_blocks_apply():
    # Fail closed: if we cannot establish a bound-but-unmanaged drive is idle
    # (no fuser / probe error -> None), refuse to adopt rather than take over a
    # possibly-in-use device.
    cfg = _config()
    inv = _inventory("unvme")
    plan = _plan(cfg, inv, Registry(), device_in_use=UNKNOWN)
    assert not plan.ok
    assert plan.adopt_pci() == []
    assert any("usage cannot be determined" in e for e in plan.errors)


def test_device_in_use_reads_the_stop_side_holder_probe(monkeypatch):
    for pids, expected in ((None, None), ([], False), ([4242], True)):
        monkeypatch.setattr(rec.binding, "holder_pids", lambda dev, pids=pids: pids)
        assert rec._device_in_use("/dev/unvme0") is expected


def test_mixed_adopt_and_bind():
    cfg = _config()
    inv = _inventory("nvme")
    inv.drives[0].driver = "unvme"  # d0 orphan-bound; d1 fresh
    inv.drives[0].linux_device = "/dev/unvme0"
    plan = _plan(cfg, inv, Registry(), device_in_use=FREE)
    by = {d.name: d for d in plan.domains}
    assert by["d0"].action == DomainAction.ADOPT
    assert by["d0"].adopt_pci == ["0000:83:00.0"]
    assert by["d1"].action == DomainAction.BUILD and by["d1"].adopt_pci == []
    assert _bind_targets(cfg, inv) == ["0000:84:00.0"]


def test_unprivileged_preview_does_not_trust_the_usage_probe(monkeypatch):
    # As non-root, fuser cannot see root's processes, so "idle" would be a guess:
    # a dry run adopts with a note instead of claiming the drive is idle.
    def _probe(dev):
        raise AssertionError("must not probe usage without root")

    monkeypatch.setattr(rec.os, "geteuid", lambda: 1000)
    cfg, inv = _config(), _inventory("unvme")
    plan = _plan(cfg, inv, Registry(), device_in_use=_probe)
    assert plan.ok
    assert [d.action for d in plan.domains] == [DomainAction.ADOPT, DomainAction.ADOPT]
    assert all("not verifiable without root" in " ".join(d.reasons) for d in plan.domains)


def test_only_selected_domains_are_planned(inventory, make_config):
    cfg = make_config()
    plan = rec.plan_reconciliation(
        config_mod.DomainSelection.of(cfg, ["d1"]),
        inventory,
        Registry(),
        apply_mod.build_registry_domains(cfg, inventory),
    )
    assert [(d.name, d.action) for d in plan.domains] == [("d1", DomainAction.BUILD)]


def test_stop_command_quotes_the_config_name():
    assert rec.stop_command("my cfg", ["d0", "d1"]) == "scadactl stop --config 'my cfg' --domains d0,d1"
    assert rec.stop_command("cfg") == "scadactl stop --config cfg"
