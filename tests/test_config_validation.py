# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Config validation: positive case + each documented failure/warn case, and domain names."""

from __future__ import annotations

import collections.abc

import pytest

from scadactl import config as config_mod
from scadactl.models import Domain, DriveRef, Config
from scadactl.config import (
    validate_composition,
    validate_config,
)


def _good_config() -> Config:
    return Config(
        name="baseline",
        mps_enabled=True,
        server_env={"SCADA_NUM_QUEUE_PAIRS": "64"},
        domains=[
            Domain(
                name="gpu0_domain",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                drives=[DriveRef(serial="S111", pci_bus_id="0000:83:00.0")],
            ),
            Domain(
                name="gpu1_domain",
                gpu_uuid="GPU-2222",
                gpu_pci_bus_id="0000:82:00.0",
                drives=[DriveRef(serial="S222", pci_bus_id="0000:84:00.0")],
            ),
        ],
        domain_groups={"all": ["gpu0_domain", "gpu1_domain"]},
    )


def test_valid_config_passes(inventory):
    res = validate_config(_good_config(), inventory=inventory)
    assert res.ok, res.errors
    assert res.errors == []


def test_profiler_endpoint_mode_rejects_unknown_value(inventory):
    p = _good_config()
    p.profiler_endpoint_mode = "anything_goes"
    res = validate_config(p, inventory=inventory)
    assert any("profiler.endpoint_mode" in e for e in res.errors)


def test_legacy_nsys_requires_one_domain(inventory):
    p = _good_config()
    p.profiler_endpoint_mode = "legacy_nsys"
    res = validate_config(p, inventory=inventory)
    assert any("requires exactly one domain" in e for e in res.errors)


def test_legacy_nsys_is_exclusive_across_active_configs(inventory):
    from scadactl.models import Registry, RegistryDomain

    existing = Registry(
        domains=[
            RegistryDomain(
                name="existing",
                config="other",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                host_cuda_visible_devices="0",
                socket="/var/run/scada/scadad.swap.gpu0.sock",
                profiler_socket="/tmp/scada_profiler_socket",
                profiler_endpoint_mode="legacy_nsys",
            )
        ]
    )
    p = _good_config()
    p.domains = p.domains[:1]
    p.profiler_endpoint_mode = "legacy_nsys"
    res = validate_config(p, inventory=inventory, registry=existing)
    assert any("already owned" in e for e in res.errors)


def test_unknown_gpu_uuid(inventory):
    p = _good_config()
    p.domains[0].gpu_uuid = "GPU-NOPE"
    p.domains[0].gpu_pci_bus_id = "0000:81:00.0"  # keep pci valid to isolate uuid
    res = validate_config(p, inventory=inventory)
    assert not res.ok
    assert any("unknown GPU UUID" in e for e in res.errors)


def test_unknown_drive_serial(inventory):
    p = _good_config()
    p.domains[0].drives[0].serial = "S-NOPE"
    res = validate_config(p, inventory=inventory)
    assert not res.ok
    assert any("unknown drive serial" in e for e in res.errors)


def test_unknown_gpu_pci(inventory):
    p = _good_config()
    p.domains[0].gpu_pci_bus_id = "0000:ff:00.0"
    res = validate_config(p, inventory=inventory)
    assert any("unknown GPU PCI bus id" in e for e in res.errors)


def test_unresolvable_alias(inventory):
    p = _good_config()
    p.domains[0].gpu_uuid = "gpu9"  # alias that cannot resolve
    p.domains[0].gpu_pci_bus_id = "gpu9"
    res = validate_config(p, inventory=inventory)
    assert not res.ok
    assert any("cannot be resolved" in e for e in res.errors)


def test_duplicate_domain_names(inventory):
    p = _good_config()
    p.domains[1].name = "gpu0_domain"
    res = validate_config(p, inventory=inventory)
    assert any("duplicate domain name" in e for e in res.errors)


def test_duplicate_drive_ownership(inventory):
    p = _good_config()
    p.domains[1].drives[0] = DriveRef(serial="S111", pci_bus_id="0000:83:00.0")
    res = validate_config(p, inventory=inventory)
    assert any("owned by multiple domains" in e for e in res.errors)


def test_duplicate_drive_within_one_domain(inventory):
    p = _good_config()
    p.domains[0].drives = [
        DriveRef(serial="S111", pci_bus_id="0000:83:00.0"),
        DriveRef(serial="S111", pci_bus_id="0000:83:00.0"),
    ]
    res = validate_config(p, inventory=inventory)
    assert not res.ok
    assert any("listed more than once in domain" in e for e in res.errors)
    # Assert EXACTLY ONE such error
    assert len([e for e in res.errors if "listed more than once in domain" in e]) == 1


def test_domain_with_no_drives(inventory):
    p = _good_config()
    p.domains[0].drives = []
    res = validate_config(p, inventory=inventory)
    assert any("has no drives" in e for e in res.errors)


def test_missing_socket_group(inventory):
    p = _good_config()
    p.domains[0].socket_group = "definitely-not-a-real-group-xyz"
    res = validate_config(p, inventory=inventory)
    assert any("socket group" in e for e in res.errors)


def test_non_power_of_two_drive_count_is_allowed(inventory):
    # SCADA's storage layer accepts arbitrary drive counts, so a non-power-of-two
    # count must validate cleanly -- no error and no power-of-two warning.
    p = _good_config()
    # 3 drives, none overlapping domain[1]'s S222 drive, all matching serial/PCI
    # pairs, so nothing else trips.
    p.domains[0].drives = [
        DriveRef(serial="S111", pci_bus_id="0000:83:00.0"),
        DriveRef(serial="S333", pci_bus_id="0000:c3:00.0"),
        DriveRef(serial="S444", pci_bus_id="0000:c4:00.0"),
    ]
    res = validate_config(p, inventory=inventory)
    assert res.ok, res.errors
    assert not any("power" in w.lower() for w in res.warnings)


def test_serial_pci_mismatch(inventory):
    p = _good_config()
    p.domains[0].drives[0] = DriveRef(serial="S111", pci_bus_id="0000:84:00.0")
    res = validate_config(p, inventory=inventory)
    assert not res.ok
    assert any("identify different drives" in e for e in res.errors)


def test_gpu_uuid_pci_mismatch(inventory):
    # GPU-1111 is gpu0's UUID but 0000:c1:00.0 is gpu2's PCI: a pair that points
    # at two different GPUs must be rejected (runtime selection follows the UUID).
    # (gpu2's PCI, not gpu1's, so this doesn't also trip duplicate-GPU with dom[1].)
    p = _good_config()
    p.domains[0].gpu_uuid = "GPU-1111"
    p.domains[0].gpu_pci_bus_id = "0000:c1:00.0"
    res = validate_config(p, inventory=inventory)
    assert not res.ok
    assert any("identify different GPUs" in e for e in res.errors)


def test_duplicate_gpu_ownership(inventory):
    p = _good_config()
    p.domains[1].gpu_uuid = "GPU-1111"
    p.domains[1].gpu_pci_bus_id = "0000:81:00.0"
    res = validate_config(p, inventory=inventory)
    assert any("owned by multiple domains" in e for e in res.errors)


def test_unstable_alias_warning(inventory):
    # Drive referenced by alias in a persisted field -> warning (not error w/o inv? with inv it's also unknown)
    p = _good_config()
    p.domains[0].drives[0] = DriveRef(serial="nvme0", pci_bus_id="0000:83:00.0")
    res = validate_config(p)  # no inventory: only the alias-warning fires
    assert any("alias" in w for w in res.warnings)


def test_resource_in_use_warning(inventory):
    from scadactl.models import (
        Registry,
        RegistryDomain,
        RegistryDrive,
    )

    reg = Registry(
        active_configs=["other"],
        domains=[
            RegistryDomain(
                name="other_dom",
                config="other",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                host_cuda_visible_devices="0",
                socket="/var/run/scada/x.sock",
                drives=[RegistryDrive(linux_device_before_bind=None, serial="S111")],
            )
        ],
    )
    res = validate_config(_good_config(), inventory=inventory, registry=reg)
    assert any("already in use" in w for w in res.warnings)


def test_registry_domain_name_collision_hard_errors_for_other_config(inventory):
    from scadactl.models import Registry, RegistryDomain, RegistryDrive

    reg = Registry(
        active_configs=["a"],
        domains=[
            RegistryDomain(
                name="gpu0_domain",
                config="a",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                host_cuda_visible_devices="0",
                socket="/var/run/scada/a.sock",
                drives=[RegistryDrive(linux_device_before_bind=None, serial="S111")],
            )
        ],
    )

    # A different config ("b") reusing the same domain name is a hard error.
    config_b = Config(
        name="b",
        domains=[
            Domain(
                name="gpu0_domain",
                gpu_uuid="GPU-2222",
                gpu_pci_bus_id="0000:82:00.0",
                drives=[DriveRef(serial="S222", pci_bus_id="0000:84:00.0")],
            ),
        ],
    )
    res = validate_config(config_b, inventory=inventory, registry=reg)
    assert not res.ok
    assert any("already owned by active config" in e for e in res.errors)

    # Reapplying the SAME config ("a") with the same domain name must not error.
    config_a = Config(
        name="a",
        domains=[
            Domain(
                name="gpu0_domain",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                drives=[DriveRef(serial="S111", pci_bus_id="0000:83:00.0")],
            ),
        ],
    )
    res_a = validate_config(config_a, inventory=inventory, registry=reg)
    assert res_a.ok, res_a.errors


def test_composition_collision():
    p1 = Config(
        name="a",
        domains=[
            Domain(
                name="d1",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                drives=[DriveRef(serial="S111", pci_bus_id="0000:83:00.0")],
            )
        ],
    )
    p2 = Config(
        name="b",
        domains=[
            Domain(
                name="d2",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                drives=[DriveRef(serial="S999", pci_bus_id="0000:99:00.0")],
            )
        ],
    )
    res = validate_composition([p1, p2])
    assert not res.ok
    assert any("collide on GPU" in e for e in res.errors)


def test_composition_disjoint_ok():
    p1 = Config(
        name="a",
        domains=[
            Domain(
                name="d1",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                drives=[DriveRef(serial="S111", pci_bus_id="0000:83:00.0")],
            )
        ],
    )
    p2 = Config(
        name="b",
        domains=[
            Domain(
                name="d2",
                gpu_uuid="GPU-2222",
                gpu_pci_bus_id="0000:82:00.0",
                drives=[DriveRef(serial="S222", pci_bus_id="0000:84:00.0")],
            )
        ],
    )
    res = validate_composition([p1, p2])
    assert res.ok, res.errors


def test_domain_group_unknown_member(inventory):
    p = _good_config()
    p.domain_groups = {"bad": ["nope"]}
    res = validate_config(p, inventory=inventory)
    assert any("unknown domain" in e for e in res.errors)


def test_composition_collision_by_pci_only():
    # PCI bus id is a stable selector: two configs pinning the same GPU/drive by
    # PCI only (no UUID/serial) must be reported as colliding, not "compatible".
    a = Config(
        name="a",
        domains=[
            Domain(
                name="a0",
                gpu_uuid="",
                gpu_pci_bus_id="0000:81:00.0",
                drives=[DriveRef(serial="", pci_bus_id="0000:83:00.0")],
            )
        ],
    )
    b = Config(
        name="b",
        domains=[
            Domain(
                name="b0",
                gpu_uuid="",
                gpu_pci_bus_id="0000:81:00.0",
                drives=[DriveRef(serial="", pci_bus_id="0000:84:00.0")],
            )
        ],
    )
    res = validate_composition([a, b])
    assert not res.ok
    assert any("0000:81:00.0" in e for e in res.errors)


def test_composition_single_error_when_uuid_and_pci_both_match():
    def _dom(n):
        return Domain(
            name=n,
            gpu_uuid="GPU-1",
            gpu_pci_bus_id="0000:81:00.0",
            drives=[DriveRef(serial="S1", pci_bus_id="0000:83:00.0")],
        )

    res = validate_composition([Config(name="a", domains=[_dom("a0")]), Config(name="b", domains=[_dom("b0")])])
    assert len([e for e in res.errors if "on GPU" in e]) == 1
    assert len([e for e in res.errors if "on drive" in e]) == 1


def test_resolve_rejects_device_without_stable_id():
    import pytest
    from scadactl.config import resolve_domain_aliases
    from scadactl.models import Inventory, GPU, Drive

    # GPU resolvable by alias but with no UUID/PCI -> nothing stable to persist.
    inv = Inventory(
        gpus=[GPU(alias="gpu0", smi_index=0, uuid=None, pci_bus_id=None)],
        drives=[Drive(alias="nvme0", linux_device="/dev/nvme0n1", serial="S1", pci_bus_id="0000:83:00.0")],
    )
    dom = Domain(
        name="d", gpu_uuid="gpu0", gpu_pci_bus_id="gpu0", drives=[DriveRef(serial="nvme0", pci_bus_id="nvme0")]
    )
    with pytest.raises(ValueError, match="no stable identifier"):
        resolve_domain_aliases(dom, inv)

    # GPU is fine, but the drive resolves by alias with no serial/PCI.
    inv2 = Inventory(
        gpus=[GPU(alias="gpu0", smi_index=0, uuid="GPU-1", pci_bus_id="0000:81:00.0")],
        drives=[Drive(alias="nvme0", linux_device="/dev/nvme0n1", serial=None, pci_bus_id=None)],
    )
    dom2 = Domain(
        name="d", gpu_uuid="gpu0", gpu_pci_bus_id="gpu0", drives=[DriveRef(serial="nvme0", pci_bus_id="nvme0")]
    )
    with pytest.raises(ValueError, match="no stable identifier"):
        resolve_domain_aliases(dom2, inv2)


def test_multi_namespace_drive_is_rejected(inventory):
    # A config stores serial + BDF, which both namespaces share.
    from scadactl.models import Drive
    from scadactl import identity

    inventory.drives.append(Drive(alias="", linux_device="/dev/nvme2n2", serial="S111", pci_bus_id="0000:83:00.0"))
    identity.assign_drive_aliases(inventory.drives)

    res = validate_config(_good_config(), inventory=inventory)
    assert any("multiple namespaces" in e for e in res.errors), res.errors


def test_a_selection_is_checked_and_narrowed_once(make_config):
    cfg = make_config(3)

    sel = config_mod.DomainSelection.of(cfg, ["d2", "d0"])

    assert sel.config is cfg
    assert [d.name for d in sel.scoped.domains] == ["d0", "d2"]  # config order
    assert sel.scoped.domain_groups == {"pair": ["d0"]}
    assert "d0" in sel and "d1" not in sel and sel.partial
    every = config_mod.DomainSelection.of(cfg)
    assert every.scoped is cfg and "d1" in every and not every.partial
    assert config_mod.as_selection(cfg) == every and config_mod.as_selection(sel) is sel
    with pytest.raises(ValueError, match=r"config 'cfg' has no domain nope \(domains: d0, d1, d2\)$"):
        config_mod.DomainSelection.of(cfg, ["d0", "nope"])
    with pytest.raises(ValueError, match=r"--domains takes domain names, not groups \(pair: d0, d1\)$"):
        config_mod.DomainSelection.of(cfg, ["pair"])
    # Frozen, but it holds a mutable Config: not a hashable value.
    assert not isinstance(sel, collections.abc.Hashable)
    with pytest.raises(TypeError, match="unhashable type: 'DomainSelection'"):
        hash(sel)


def test_resolve_domains_takes_domain_names_only():
    names, groups = ["d0", "d1", "d2"], {"pair": ["d0", "d1"], "all": ["d0", "d1", "d2"]}

    def resolve(*tokens):
        return config_mod.resolve_domains("cfg", tokens, names, groups)

    assert resolve("d2", "d0", "d2") == ["d2", "d0"]  # deduplicated, in order
    with pytest.raises(ValueError, match=r"^config 'cfg' has no domain nope \(domains: d0, d1, d2\)$"):
        resolve("d0", "nope")
    # A group is not a domain: the hint lists its members.
    with pytest.raises(
        ValueError, match=r"has no domain pair \(.*\); --domains takes domain names, not groups \(pair: d0, d1\)$"
    ):
        resolve("pair")
    # Nor `all`, built in or a group of the config: leave out --domains for every domain.
    with pytest.raises(ValueError, match=r"not groups \(all: d0, d1, d2\); leave out --domains for every domain$"):
        resolve("all")
    with pytest.raises(
        ValueError, match=r"has no domain all \(domains: d0, d1, d2\); leave out --domains for every domain$"
    ):
        config_mod.resolve_domains("cfg", ["all"], names)


def test_validation_refuses_a_group_named_like_a_domain(make_config):
    cfg = make_config()
    cfg.domain_groups = {"d0": ["d1"], "pair": ["d0", "d1"]}

    errors = config_mod.validate_config(cfg).errors

    assert errors == ["domain_group 'd0' has the name of a domain; group and domain names must differ"]


@pytest.mark.parametrize(
    "yaml_text, unquoted",
    [
        ("name: 007", "config name 7"),  # YAML reads 007 as the number 7
        ("name: cfg\ndomains: [{name: 7}]", "domain name 7"),
        ("name: cfg\ndomains: [{name: 007}]", "domain name 7"),
        ("name: cfg\ndomains: [{name: yes}]", "domain name True"),
        ("name: cfg\ndomains: [{name: ~}]", "domain name None"),
        ("name: cfg\ndomain_groups: {7: [d0]}", "domain_group name 7"),
        ("name: cfg\ndomain_groups: {pair: [d0, 1]}", "member 1 of domain_group pair"),
    ],
)
def test_load_refuses_a_name_yaml_does_not_read_as_a_string(tmp_path, yaml_text, unquoted):
    path = tmp_path / "c.yaml"
    path.write_text(f"{yaml_text}\n")

    with pytest.raises(ValueError) as exc:
        config_mod.load_config(str(path))

    assert str(exc.value) == (
        f"config {path}: {unquoted} is not a string; "
        'quote names in YAML (name: "7"), where an unquoted 7, yes or ~ is a number, boolean or null'
    )


def test_load_accepts_quoted_names_and_lists_every_unquoted_one(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text('name: "007"\ndomains: [{name: "7"}, {name: "yes"}]\ndomain_groups: {"0": ["7", "yes"]}\n')

    cfg = config_mod.load_config(str(path))

    assert cfg.name == "007"
    assert [d.name for d in cfg.domains] == ["7", "yes"] and cfg.domain_groups == {"0": ["7", "yes"]}
    path.write_text("name: 1\ndomains: [{name: 0}, {name: d1}]\ndomain_groups: {pair: [0, d1], 3: [d1]}\n")
    with pytest.raises(
        ValueError, match="config name 1, domain name 0, member 0 of domain_group pair, domain_group name 3 are not"
    ):
        config_mod.load_config(str(path))


@pytest.mark.parametrize("name", ["d1,d1", "d 1", "-d1", ".d1", "d1;x", ""])
def test_validation_refuses_a_name_domain_cannot_select(make_config, name):
    # A domain named `d1,d1` cannot be selected: `--domains d1,d1` (or a printed retry) means d1.
    hint = "use letters, digits, '_', '.' or '-', not starting with '-' or '.'"
    cfg = make_config()
    cfg.domains[0].name = name
    cfg.domain_groups = {name: ["d1"]}

    errors = config_mod.validate_config(cfg).errors

    assert f"invalid domain name {name!r}: {hint}" in errors
    assert f"invalid domain_group name {name!r}: {hint}" in errors


def test_validation_reserves_all_for_run(make_config):
    cfg = make_config()
    cfg.domains[0].name = "all"

    errors = config_mod.validate_config(cfg).errors

    assert "domain name 'all' is reserved: 'scadactl run --domains all' selects every domain" in errors
    # A group may be named `all` (config init writes one).
    cfg.domains[0].name = "d0"
    cfg.domain_groups = {"all": ["d1"], "gpu_0.a-b": ["d0"]}
    assert config_mod.validate_config(cfg).ok


def test_composition_allows_one_legacy_nsys_config():
    def _single(name, gpu, pci, serial, drive_pci, mode):
        dom = Domain(
            name=f"{name}0",
            gpu_uuid=gpu,
            gpu_pci_bus_id=pci,
            drives=[DriveRef(serial=serial, pci_bus_id=drive_pci)],
        )
        return Config(name=name, domains=[dom], profiler_endpoint_mode=mode)

    a = _single("a", "GPU-1111", "0000:81:00.0", "S111", "0000:83:00.0", "legacy_nsys")
    b = _single("b", "GPU-2222", "0000:82:00.0", "S222", "0000:84:00.0", "legacy_nsys")
    c = _single("c", "GPU-3333", "0000:c1:00.0", "S333", "0000:c3:00.0", "managed")
    assert validate_composition([a, c]).ok
    assert validate_composition([a, a]).ok  # the same config twice
    assert validate_composition([a, b, c]).errors == [
        "configs share the legacy_nsys profiler endpoint /tmp/scada_profiler_socket (a and b)"
    ]


def test_missing_ids():
    cfg = Config(
        name="a",
        domains=[
            Domain(
                name="a0",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                drives=[DriveRef(serial="S111", pci_bus_id="0000:83:00.0")],
            ),
            Domain(
                name="a1",
                gpu_uuid="",
                gpu_pci_bus_id="0000:82:00.0",
                drives=[DriveRef(serial="S222", pci_bus_id=""), DriveRef(serial="", pci_bus_id="")],
            ),
        ],
    )
    assert config_mod.missing_ids(cfg) == [
        "domain a1: GPU 0000:82:00.0 has no gpu_uuid",
        "domain a1: drive S222 has no pci_bus_id",
        "domain a1: drive has no serial or pci_bus_id",
    ]


def test_missing_ids_needs_only_the_pci_bus_id_of_a_lender_drive():
    # vfio-pci drives have no readable serial, so Lender configs name them by PCI bus id.
    def _lender(drive):
        dom = Domain(
            name="l0", gpu_uuid="GPU-1", gpu_pci_bus_id="0000:81:00.0", storage_backend="lender", drives=[drive]
        )
        return Config(name="l", domains=[dom])

    assert config_mod.missing_ids(_lender(DriveRef(serial="", pci_bus_id="0000:3c:00.0"))) == []
    assert config_mod.missing_ids(_lender(DriveRef(serial="S1", pci_bus_id=""))) == [
        "domain l0: drive S1 has no pci_bus_id"
    ]


def test_domain_needs_a_gpu():
    # e.g. both ids a YAML null, which loads as absent
    cfg = _good_config()
    cfg.domains[0].gpu_uuid = cfg.domains[0].gpu_pci_bus_id = ""
    res = validate_config(cfg)
    assert f"domain {cfg.domains[0].name} has no GPU" in res.errors
