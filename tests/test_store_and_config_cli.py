# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Managed config store + config management commands (list/show/rm/import/compat),
apply-by-name, and the kubectl-style -f convention."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import shlex
import stat
import threading
import time
import types

import pytest

from scadactl import apply as apply_mod, cli, config as config_mod, reconcile as reconcile_mod, store as store_mod
from scadactl.models import Domain, Drive, DriveRef, Config


def _config(name="multi"):
    return Config(
        name=name,
        mps_enabled=True,
        server_env={"SCADA_NUM_QUEUE_PAIRS": "8"},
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


# ---- store module ---- #
def test_store_save_load_list_delete(_isolate_config_store):
    assert store_mod.list_names() == []
    store_mod.save(_config("alpha"))
    store_mod.save(_config("beta"))
    assert store_mod.list_names() == ["alpha", "beta"]
    assert store_mod.exists("alpha")
    loaded = store_mod.load("alpha")
    assert loaded.name == "alpha"
    assert loaded.domains[0].drives[0].serial == "S111"
    store_mod.delete("alpha")
    assert store_mod.list_names() == ["beta"]


def test_store_overwrite_guard(_isolate_config_store):
    store_mod.save(_config("alpha"))
    with pytest.raises(store_mod.StoreError):
        store_mod.save(_config("alpha"))  # exists, no overwrite
    store_mod.save(_config("alpha"), overwrite=True)  # ok


def test_store_load_missing_raises(_isolate_config_store):
    with pytest.raises(store_mod.StoreError):
        store_mod.load("ghost")


def test_save_config_roundtrip(tmp_path):
    path = tmp_path / "cfg.yaml"
    config_mod.save_config(_config("alpha"), str(path))
    loaded = config_mod.load_config(str(path))
    assert loaded.name == "alpha"
    assert loaded.domains[0].drives[0].serial == "S111"


def test_save_config_is_world_readable(tmp_path):
    cfg = _config("test_cfg")
    path = tmp_path / "p.yaml"
    config_mod.save_config(cfg, str(path))
    mode = stat.S_IMODE(os.stat(str(path)).st_mode)
    assert mode == 0o644, oct(mode)
    reloaded = config_mod.load_config(str(path))
    assert reloaded.name == cfg.name


def test_save_config_is_atomic_on_failure(monkeypatch, tmp_path):
    # A crash mid-write must leave the original file intact (never truncated) and
    # no temp file behind: save_config writes to a temp file + os.replace, so a
    # dump error means os.replace never runs and the original survives.
    path = tmp_path / "cfg.yaml"
    config_mod.save_config(_config("orig"), str(path))
    original = path.read_text()

    def _boom(_config):
        raise RuntimeError("dump boom")

    monkeypatch.setattr(config_mod, "dump_config", _boom)
    with pytest.raises(RuntimeError, match="dump boom"):
        config_mod.save_config(_config("replacement"), str(path))

    assert path.read_text() == original  # original untouched
    assert [p.name for p in tmp_path.iterdir()] == ["cfg.yaml"]  # no .config.*.tmp left


def test_config_created_modified_roundtrip():
    p = _config()
    p.created = "2026-06-27 10:00:00"
    p.modified = "2026-06-27 11:00:00"
    p2 = Config.from_dict(p.to_dict())
    assert p2.created == "2026-06-27 10:00:00"
    assert p2.modified == "2026-06-27 11:00:00"


# ---- CLI: list / show / rm / import ---- #
def _stub_inv(monkeypatch, inventory):
    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", lambda: inventory)
    monkeypatch.setattr("scadactl.cli._load_inventory_best_effort", lambda: inventory)


def test_cli_config_list_json(monkeypatch, capsys, inventory):
    store_mod.save(_config("alpha"))
    rc = cli.main(["config", "list", "--json"])
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["name"] == "alpha"
    assert rows[0]["domains"] == 2 and rows[0]["drives"] == 2 and rows[0]["mps"] is True


def test_cli_config_show_by_name_and_file(monkeypatch, capsys, inventory, tmp_path):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    assert cli.main(["config", "show", "alpha"]) == 0
    assert "Config: alpha" in capsys.readouterr().out
    f = tmp_path / "x.yaml"
    config_mod.save_config(_config("fromfile"), str(f))
    assert cli.main(["config", "show", "-f", str(f)]) == 0
    assert "Config: fromfile" in capsys.readouterr().out


def test_cli_config_show_name_and_file_mutually_exclusive(monkeypatch, capsys, inventory, tmp_path):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    f = tmp_path / "x.yaml"
    config_mod.save_config(_config("alpha"), str(f))
    rc = cli.main(["config", "show", "alpha", "-f", str(f)])
    assert rc == 2
    assert "not both" in capsys.readouterr().err


def test_cli_config_rm(capsys):
    store_mod.save(_config("alpha"))
    assert cli.main(["config", "rm", "alpha"]) == 0
    assert not store_mod.exists("alpha")
    assert cli.main(["config", "rm", "ghost"]) == 2  # missing


def test_cli_config_import(tmp_path, capsys):
    f = tmp_path / "x.yaml"
    config_mod.save_config(_config("imported"), str(f))
    assert cli.main(["config", "import", str(f)]) == 0
    assert store_mod.exists("imported")
    stored = store_mod.load("imported")
    assert stored.modified  # import stamps modified
    # re-import without --force fails, with --force succeeds
    assert cli.main(["config", "import", str(f)]) == 2
    assert cli.main(["config", "import", str(f), "--force"]) == 0


# ---- CLI: apply by name / -f, dry-run ---- #
def test_cli_apply_by_name_dry_run(monkeypatch, capsys, inventory, runtime_dir):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    rc = cli.main(["apply", "alpha", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "gpu0_domain" in out


def test_cli_apply_dry_run_commands(monkeypatch, capsys, inventory, runtime_dir):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    rc = cli.main(["apply", "alpha", "--dry-run", "--commands"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Commands:" in out
    assert "scada-load-modules --non-interactive" in out
    assert "manage-scada-domains launch" in out
    assert "CUDA_DEVICE_ORDER=PCI_BUS_ID" in out


def test_cli_apply_dry_run_commands_bind_only_drives_not_yet_on_unvme(monkeypatch, capsys, inventory, runtime_dir):
    # The bind line is exactly what apply runs: --print-result included, and a
    # drive already on unvme (kept/adopted, not rebound) left out.
    _stub_inv(monkeypatch, inventory)
    next(d for d in inventory.drives if d.pci_bus_id == "0000:83:00.0").driver = "unvme"
    monkeypatch.setattr(reconcile_mod, "_device_in_use", lambda dev: False)
    store_mod.save(_config("alpha"))
    assert cli.main(["apply", "alpha", "--dry-run", "--commands"]) == 0
    bind = [line for line in capsys.readouterr().out.splitlines() if "scada-load-modules" in line]
    assert len(bind) == 1
    assert "--non-interactive --print-result" in bind[0]
    assert "0000:84:00.0" in bind[0] and "0000:83:00.0" not in bind[0]


def test_cli_apply_module_only_dry_run_commands(monkeypatch, capsys, inventory, runtime_dir):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    assert cli.main(["apply", "alpha", "--module-only", "--dry-run", "--commands"]) == 0
    out = capsys.readouterr().out
    assert "Commands:" in out
    assert "scada-load-modules --non-interactive --print-result 0000:83:00.0 0000:84:00.0" in out
    # --module-only stops at the bind: no MPS, no launch.
    assert "manage-scada-domains" not in out and "nvidia-cuda-mps-control" not in out


@pytest.mark.parametrize("with_commands", [False, True])
def test_cli_apply_module_only_dry_run_json(monkeypatch, capsys, inventory, runtime_dir, with_commands):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    argv = ["apply", "alpha", "--module-only", "--dry-run", "--json"] + (["--commands"] if with_commands else [])
    assert cli.main(argv) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["config"] == "alpha" and data["module_only"] is True and data["ok"] is True
    assert data["errors"] == []
    assert any(a.startswith("bind 2 drive(s)") for a in data["actions"])
    if with_commands:
        assert data["commands"] == [
            next(c for c in data["commands"] if "scada-load-modules --non-interactive --print-result" in c)
        ]
    else:
        assert "commands" not in data


def _serial_only_config(serial):
    return Config(
        name="serial-only",
        domains=[
            Domain(
                name="gpu0_domain",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                drives=[DriveRef(serial=serial, pci_bus_id="")],
            )
        ],
    )


def test_cli_stop_module_only_errors_on_unresolvable_drive(monkeypatch, capsys, inventory, runtime_dir):
    # A serial-only drive the inventory cannot resolve (e.g. the unvme sysfs
    # identity lacks the serial) must fail -- not report "nothing to unbind" and
    # leave the drive bound.
    from scadactl.backend import binding

    _stub_inv(monkeypatch, inventory)
    store_mod.save(_serial_only_config("S-MISSING"))
    monkeypatch.setattr(binding, "unbind_drives", lambda *a, **k: pytest.fail("must not unbind"))

    rc = cli.main(["stop", "--config", "serial-only", "--module-only", "--dry-run"])

    captured = capsys.readouterr()
    assert rc == 1
    assert "cannot determine drives of config 'serial-only'" in captured.err
    assert "domain gpu0_domain: drive S-MISSING cannot be resolved to a PCI address" in captured.err
    assert "nothing to unbind" not in captured.out


def test_cli_stop_module_only_resolves_serial_only_drive(monkeypatch, capsys, inventory, runtime_dir):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_serial_only_config("S111"))

    rc = cli.main(["stop", "--config", "serial-only", "--module-only", "--dry-run"])

    assert rc == 0
    assert "scada-unload-modules" in capsys.readouterr().out


def test_drive_ref_yaml_null_is_absent_not_the_string_none():
    ref = DriveRef.from_dict({"serial": "S1", "pci_bus_id": None})
    assert ref.pci_bus_id == ""
    assert DriveRef.from_dict({"serial": None, "pci_bus_id": "0000:83:00.0"}).serial == ""
    # Only null is absent: a numeric YAML serial such as 0 is kept.
    assert DriveRef.from_dict({"serial": 0, "pci_bus_id": "0000:83:00.0"}).serial == "0"


def test_domain_yaml_null_gpu_id_is_absent_not_the_string_none():
    dom = Domain.from_dict({"name": "d0", "gpu_uuid": None, "gpu_pci_bus_id": "0000:81:00.0"})
    assert dom.gpu_uuid == ""
    assert Domain.from_dict({"name": "d0", "gpu_uuid": "GPU-1111", "gpu_pci_bus_id": None}).gpu_pci_bus_id == ""
    assert Domain.from_dict({"name": "d0", "gpu_uuid": "GPU-1111"}).gpu_pci_bus_id == ""


def test_cli_config_enable_refuses_a_null_gpu_id(monkeypatch, capsys, inventory, tmp_path):
    # Loaded as the string "None", it would pass as a GPU UUID.
    _stub_inv(monkeypatch, inventory)
    path = tmp_path / "alpha.yaml"
    config_mod.save_config(_config("alpha"), str(path))
    path.write_text(path.read_text().replace("gpu_uuid: GPU-1111", "gpu_uuid: null"))
    assert cli.main(["config", "import", str(path)]) == 0
    assert cli.main(["config", "enable", "alpha"]) == 1
    assert "error: alpha: domain gpu0_domain: GPU 0000:81:00.0 has no gpu_uuid" in capsys.readouterr().err
    assert not store_mod.is_enabled("alpha")


def test_enabled_changes_need_the_inventory(monkeypatch, capsys, inventory, tmp_path):
    # Without it, blocked, unknown and mismatched devices would go unchecked.
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("beta"))
    store_mod.enable("beta")
    next(g for g in inventory.gpus if g.uuid == "GPU-1111").blocked = True  # alpha's

    def boom():
        raise RuntimeError("no NVML")

    monkeypatch.setattr("scadactl.inventory.collect_inventory", boom)
    msg = "cannot check against this host: inventory unavailable (no NVML)"
    assert cli.main(["config", "enable", "alpha"]) == 2
    assert f"error: {msg}" in capsys.readouterr().err
    assert not store_mod.is_enabled("alpha")
    with pytest.raises(store_mod.EnabledError, match=f"config 'beta' is enabled; {re.escape(msg)}"):
        store_mod.save(_config_b("beta"), overwrite=True)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["config", "init", "--empty", "--name", "beta", "--force"]) == 2  # keeps a local copy
    assert len(list(tmp_path.glob("beta-*.yaml"))) == 1
    store_mod.save(_config("alpha"), overwrite=True)  # not enabled: no inventory needed


def test_cli_stop_module_only_passes_force(monkeypatch, capsys, inventory, runtime_dir):
    from scadactl import apply as apply_mod

    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    seen = {}

    def _fake(config_name, dry_run=False, force=False, config=None, domains=None):
        seen.update(config=config_name, force=force)
        return apply_mod.ApplyResult(config=config_name, dry_run=dry_run)

    monkeypatch.setattr(apply_mod, "stop_module_only", _fake)
    assert cli.main(["stop", "--config", "alpha", "--module-only", "--dry-run", "--force"]) == 0
    assert seen == {"config": "alpha", "force": True}


def test_cli_stop_takes_a_config_file(monkeypatch, capsys, inventory, runtime_dir, tmp_path):
    # Like `apply -f FILE`, the config need not be stored.
    from scadactl import apply as apply_mod

    _stub_inv(monkeypatch, inventory)
    path = tmp_path / "beta.yaml"
    path.write_text(config_mod.dump_config(_config("beta")))
    seen = []

    def _fake_module_only(config_name, dry_run=False, force=False, config=None, domains=None):
        seen.append(("module-only", config_name, config.name))
        return apply_mod.ApplyResult(config=config_name, dry_run=dry_run)

    def _fake_stop(config_name, dry_run=False, force=False, domains=None, config=None):
        seen.append(("stop", config_name, force))
        return apply_mod.ApplyResult(config=config_name, dry_run=dry_run)

    monkeypatch.setattr(apply_mod, "stop_module_only", _fake_module_only)
    monkeypatch.setattr(apply_mod, "stop_config", _fake_stop)
    assert cli.main(["stop", "-f", str(path), "--module-only"]) == 0
    assert cli.main(["stop", "-f", str(path), "--force"]) == 0
    assert seen == [("module-only", "beta", "beta"), ("stop", "beta", True)]


def test_cli_apply_unknown_name(monkeypatch, capsys, inventory, runtime_dir):
    _stub_inv(monkeypatch, inventory)
    assert cli.main(["apply", "ghost", "--dry-run"]) == 2


# ---- CLI: compat ---- #
def test_cli_compat_compatible(monkeypatch, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(
        Config(
            name="a",
            domains=[
                Domain(
                    name="a0",
                    gpu_uuid="GPU-1111",
                    gpu_pci_bus_id="0000:81:00.0",
                    drives=[DriveRef(serial="S111", pci_bus_id="0000:83:00.0")],
                )
            ],
        )
    )
    store_mod.save(
        Config(
            name="b",
            domains=[
                Domain(
                    name="b0",
                    gpu_uuid="GPU-2222",
                    gpu_pci_bus_id="0000:82:00.0",
                    drives=[DriveRef(serial="S222", pci_bus_id="0000:84:00.0")],
                )
            ],
        )
    )
    rc = cli.main(["config", "compat", "a", "b"])
    assert rc == 0
    assert "compatible" in capsys.readouterr().out


def test_cli_compat_conflict(monkeypatch, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    dom = Domain(
        name="x0",
        gpu_uuid="GPU-1111",
        gpu_pci_bus_id="0000:81:00.0",
        drives=[DriveRef(serial="S111", pci_bus_id="0000:83:00.0")],
    )
    store_mod.save(Config(name="a", domains=[dom]))
    store_mod.save(Config(name="b", domains=[dom]))
    rc = cli.main(["config", "compat", "a", "b"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "conflict" in out and "GPU-1111" in out


def test_cli_compat_needs_two(capsys):
    store_mod.save(_config("only"))
    assert cli.main(["config", "compat", "only"]) == 2


def test_store_rejects_path_traversal_names():
    # A config name is a bare filename; traversal/separators are refused so
    # `config show '../policy'` can't read (nor `config rm` delete) files
    # outside the store.
    for bad in ("../policy", "a/b", "..", ".", "", "foo/../bar", "x\x00y", "sub/dir/x"):
        with pytest.raises(store_mod.StoreError):
            store_mod._path(bad)
        assert not store_mod.exists(bad)  # a config file may use such a name: not stored
    # An ordinary name is accepted and stays inside the store.
    assert store_mod._path("scada").endswith("/scada.yaml")


def test_cli_config_rm_rejects_traversal(capsys):
    rc = cli.main(["config", "rm", "../policy"])
    assert rc == 2
    assert "invalid config name" in capsys.readouterr().err


def test_stop_all_and_config_mutually_exclusive():
    # argparse rejects both at parse time (exit 2).
    with pytest.raises(SystemExit) as ei:
        cli.main(["stop", "--all", "--config", "x"])
    assert ei.value.code == 2


def test_stop_handler_rejects_all_and_config(capsys):
    import types

    args = types.SimpleNamespace(all=True, config="x", dry_run=False)
    assert cli.cmd_stop(args) == 2
    assert "mutually exclusive" in capsys.readouterr().err


def test_add_domain_invalid_file_errors(monkeypatch, capsys, tmp_path, inventory):
    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", lambda: inventory)
    bad = tmp_path / "bad.yaml"
    bad.write_text("key: [unclosed\n")  # malformed YAML
    rc = cli.main(["config", "add-domain", "--name", "d", "--gpu", "gpu0", "--drives", "nvme0", "-f", str(bad)])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_list_names_surfaces_permission_error(_isolate_config_store, monkeypatch):
    # A store dir that exists but cannot be listed (wrong mode) must NOT be masked
    # as "no configs" -- that contradicts a `config init` that still sees a config.
    # (Tested via monkeypatch because CI runs as root, which bypasses file perms.)
    def _boom(_d):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(store_mod.os, "listdir", _boom)
    with pytest.raises(store_mod.StoreError) as ei:
        store_mod.list_names()
    assert "world-readable" in str(ei.value)


def test_list_names_absent_dir_is_empty(_isolate_config_store, monkeypatch):
    # A genuinely-absent store directory is normal -> [] (not an error).
    def _gone(_d):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(store_mod.os, "listdir", _gone)
    assert store_mod.list_names() == []


def test_cli_config_list_surfaces_unreadable_config(_isolate_config_store, monkeypatch, capsys):
    # A config present in the store but unreadable (e.g. a root-only 0600 file
    # written by an older build) must be surfaced, not silently dropped from the
    # listing while `config init` still reports it exists.
    store_mod.save(_config("readable"))
    store_mod.save(_config("broken"))
    real_load = store_mod.load

    def _load(name):
        if name == "broken":
            raise store_mod.StoreError("cannot read stored config 'broken': [Errno 13] Permission denied")
        return real_load(name)

    monkeypatch.setattr(store_mod, "load", _load)
    rc = cli.main(["config", "list"])
    out = capsys.readouterr()
    assert rc == 0
    assert "readable" in out.out  # the good one still lists
    assert "broken" in out.err and "could not be read" in out.err  # bad one surfaced


def test_save_makes_store_dir_world_readable(_isolate_config_store):
    # Even if the store dir was created with a restrictive mode (umask 077),
    # save() must leave it world-readable so unprivileged `config list` works.
    os.mkdir(store_mod.available_dir(), 0o700)
    store_mod.save(_config("x"))
    mode = stat.S_IMODE(os.stat(store_mod.available_dir()).st_mode)
    assert mode == 0o755, oct(mode)


def test_store_writes_leave_an_existing_config_dir_mode_alone(_isolate_config_store):
    os.chmod(_isolate_config_store, 0o750)
    store_mod.save(_config("x"))
    store_mod.enable("x")
    assert stat.S_IMODE(os.stat(_isolate_config_store).st_mode) == 0o750


def test_store_makes_a_config_dir_it_creates_world_readable(monkeypatch, tmp_path):
    d = tmp_path / "scada"
    monkeypatch.setenv("SCADA_CONFIG_DIR", str(d))
    umask = os.umask(0o077)
    try:
        store_mod.save(_config("x"))
    finally:
        os.umask(umask)
    for p in (str(d), store_mod.available_dir(), store_mod.enabled_dir()):
        assert stat.S_IMODE(os.stat(p).st_mode) == 0o755, p


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_config_import_needs_only_a_writable_store(capsys, tmp_path, _isolate_config_store):
    # Only conf-available/ is writable.
    os.mkdir(store_mod.available_dir())
    os.chmod(_isolate_config_store, 0o555)
    try:
        path = tmp_path / "alpha.yaml"
        config_mod.save_config(_config("alpha"), str(path))
        assert cli.main(["config", "import", str(path)]) == 0
        assert store_mod.list_names() == ["alpha"]
        assert not os.path.exists(store_mod.enabled_dir())
        with pytest.raises(store_mod.StoreError, match="cannot write to .*conf-enabled"):
            store_mod.enable("alpha")
    finally:
        os.chmod(_isolate_config_store, 0o755)


# ---- enabled configs ---- #
def test_save_makes_an_empty_enabled_dir(_isolate_config_store):
    store_mod.save(_config("alpha"))
    assert os.listdir(store_mod.enabled_dir()) == []
    assert stat.S_IMODE(os.stat(store_mod.enabled_dir()).st_mode) == 0o755
    assert store_mod.list_names() == ["alpha"]
    assert not store_mod.is_enabled("alpha")


def test_store_enable_and_disable(_isolate_config_store):
    store_mod.save(_config("alpha"))
    assert store_mod.enable("alpha") is True
    link = os.path.join(store_mod.enabled_dir(), "alpha.yaml")
    assert os.readlink(link) == "../conf-available/alpha.yaml"
    assert config_mod.load_config(link).name == "alpha"
    assert store_mod.is_enabled("alpha")
    assert store_mod.enable("alpha") is False

    assert store_mod.disable("alpha") is True
    assert not os.path.lexists(link)
    assert store_mod.disable("alpha") is False
    assert store_mod.exists("alpha")


def test_enable_into_a_linked_conf_enabled(monkeypatch, inventory, tmp_path):
    _stub_inv(monkeypatch, inventory)
    os.symlink(tmp_path, store_mod.enabled_dir())
    store_mod.save(_config("alpha"))
    assert store_mod.enable("alpha") is True
    assert config_mod.load_config(os.path.join(store_mod.enabled_dir(), "alpha.yaml")).name == "alpha"
    assert cli.main(["config", "list", "--enabled"]) == 0


def test_enabled_link_follows_a_linked_stored_config_through_edits(monkeypatch, inventory, tmp_path):
    _stub_inv(monkeypatch, inventory)
    config_mod.save_config(_config("alpha"), str(tmp_path / "alpha.yaml"))
    os.mkdir(store_mod.available_dir())
    os.symlink(tmp_path / "alpha.yaml", store_mod._path("alpha"))
    assert store_mod.enable("alpha") is True
    edited = _config("alpha")
    edited.mps_enabled = edited.mps_multiuser = False
    config_mod.save_config(edited, str(tmp_path / "edited.yaml"))
    assert cli.main(["config", "import", "--force", str(tmp_path / "edited.yaml")]) == 0  # replaces the stored link
    assert not config_mod.load_config(os.path.join(store_mod.enabled_dir(), "alpha.yaml")).mps_enabled
    assert cli.main(["config", "list", "--enabled"]) == 0


def test_enabled_link_follows_a_re_pointed_conf_available(monkeypatch, inventory, tmp_path):
    _stub_inv(monkeypatch, inventory)
    for version in ("v1", "v2"):
        os.mkdir(tmp_path / version)
        config_mod.save_config(_config("alpha"), str(tmp_path / version / "alpha.yaml"))
    os.symlink(tmp_path / "v1", store_mod.available_dir())
    assert store_mod.enable("alpha") is True
    assert os.readlink(os.path.join(store_mod.enabled_dir(), "alpha.yaml")) == "../conf-available/alpha.yaml"
    os.remove(store_mod.available_dir())
    os.symlink(tmp_path / "v2", store_mod.available_dir())
    assert cli.main(["config", "list", "--enabled"]) == 0


def test_store_enable_and_disable_need_a_stored_config(_isolate_config_store):
    with pytest.raises(store_mod.StoreError, match="no stored config"):
        store_mod.enable("ghost")
    with pytest.raises(store_mod.StoreError, match="no stored config"):
        store_mod.disable("ghost")
    with pytest.raises(store_mod.StoreError, match="invalid config name"):
        store_mod.enable("../policy")
    assert not store_mod.is_enabled("../policy")


def test_store_disable_removes_a_link_left_by_a_removed_config(_isolate_config_store):
    store_mod.save(_config("alpha"))
    store_mod.enable("alpha")
    os.remove(os.path.join(store_mod.available_dir(), "alpha.yaml"))
    assert store_mod.disable("alpha") is True
    assert os.listdir(store_mod.enabled_dir()) == []


def test_store_enable_without_an_enabled_dir(_isolate_config_store):
    store_mod.save(_config("alpha"))
    os.rmdir(store_mod.enabled_dir())
    assert not store_mod.is_enabled("alpha")
    assert store_mod.enable("alpha") is True
    assert store_mod.is_enabled("alpha")


def test_store_delete_refuses_an_enabled_config(_isolate_config_store):
    store_mod.save(_config("alpha"))
    store_mod.enable("alpha")
    with pytest.raises(store_mod.StoreError, match="disable it first: scadactl config disable -- alpha$"):
        store_mod.delete("alpha")
    assert store_mod.exists("alpha")
    store_mod.disable("alpha")
    store_mod.delete("alpha")
    assert not store_mod.exists("alpha")


@pytest.mark.parametrize("name", ["-x", "a b", "it's", "a;rm -rf x", "$(id)"])
def test_cli_config_rm_prints_a_disable_command_that_works(capsys, name):
    store_mod.save(_config(name))
    store_mod.enable(name)
    assert cli.main(["config", "rm", "--", name]) == 2
    cmd = capsys.readouterr().err.strip().split("disable it first: ", 1)[1]
    argv = shlex.split(cmd)
    assert argv[:4] == ["scadactl", "config", "disable", "--"] and argv[4:] == [name]
    assert cli.main(argv[1:]) == 0
    assert not store_mod.is_enabled(name)
    assert cli.main(["config", "rm", "--", name]) == 0


def _config_b(name="beta"):
    """A config on the inventory's other two GPUs and drives: it does not clash with ``_config``."""
    return Config(
        name=name,
        mps_enabled=True,
        domains=[
            Domain(
                name="gpu2_domain",
                gpu_uuid="GPU-3333",
                gpu_pci_bus_id="0000:c1:00.0",
                drives=[DriveRef(serial="S333", pci_bus_id="0000:c3:00.0")],
            ),
            Domain(
                name="gpu3_domain",
                gpu_uuid="GPU-4444",
                gpu_pci_bus_id="0000:c2:00.0",
                drives=[DriveRef(serial="S444", pci_bus_id="0000:c4:00.0")],
            ),
        ],
    )


def _clashing_config(name="clash"):
    """``_config_b`` with its second domain on alpha's GPU-2222."""
    cfg = _config_b(name)
    cfg.domains[1].gpu_uuid, cfg.domains[1].gpu_pci_bus_id = "GPU-2222", "0000:82:00.0"
    return cfg


def test_cli_config_enable_disable_and_list(monkeypatch, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("beta"))
    assert cli.main(["config", "enable", "alpha"]) == 0
    assert cli.main(["config", "enable", "beta"]) == 0
    assert capsys.readouterr().out == "enabled 'alpha'\nenabled 'beta'\n"
    assert cli.main(["config", "enable", "alpha"]) == 0
    assert "'alpha' is already enabled" in capsys.readouterr().out

    assert cli.main(["config", "disable", "beta"]) == 0
    assert capsys.readouterr().out == "disabled 'beta'\n"
    assert cli.main(["config", "disable", "beta"]) == 0
    assert "'beta' is not enabled" in capsys.readouterr().out

    assert cli.main(["config", "list", "--json"]) == 0
    rows = {r["name"]: r for r in json.loads(capsys.readouterr().out)}
    assert rows["alpha"]["enabled"] is True and rows["beta"]["enabled"] is False
    assert cli.main(["config", "list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].split() == ["name", "domains", "drives", "mps", "active", "enabled", "modified"]
    assert out[1].split()[:6] == ["alpha", "2", "2", "on", "-", "yes"]
    assert out[2].split()[:6] == ["beta", "2", "2", "on", "-", "-"]


def test_cli_config_enable_refuses_an_invalid_config(monkeypatch, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    bad = _config("bad")
    bad.domains[0].gpu_uuid = "GPU-9999"
    store_mod.save(bad)
    assert cli.main(["config", "enable", "bad"]) == 1
    err = capsys.readouterr().err
    assert "error: bad: " in err and "GPU-9999" in err
    assert "not enabled; 'bad' is invalid on this host\n" in err
    assert not store_mod.is_enabled("bad")


@pytest.mark.parametrize("name", ["alpha", "my config", "it's"])
def test_cli_config_enable_again_says_a_failing_config_stays_enabled(monkeypatch, capsys, inventory, name):
    # Enabling again only re-checks: the link stays, so it must not say "not enabled".
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config(name))
    store_mod.enable(name)
    _block_gpu0(inventory)  # blocked after it was enabled
    assert cli.main(["config", "enable", "--", name]) == 1
    err = capsys.readouterr().err
    assert "not enabled" not in err
    assert f"'{name}' stays enabled but is invalid on this host; fix it or disable it: " in err
    argv = shlex.split(err.strip().split("disable it: ", 1)[1])
    assert argv == ["scadactl", "config", "disable", "--", name]
    assert cli.main(argv[1:]) == 0
    assert not store_mod.is_enabled(name)


def test_cli_config_enable_ignores_what_runs(monkeypatch, capsys, inventory, runtime_dir, make_config, seed_running):
    # What runs now does not block enabling.
    _stub_inv(monkeypatch, inventory)
    seed_running(make_config())
    other = make_config()
    other.name = "other"
    store_mod.save(other)
    assert cli.main(["config", "validate", "other"]) == 1  # the registry checks refuse it
    assert cli.main(["config", "enable", "other"]) == 0
    assert store_mod.is_enabled("other")


def test_cli_config_enable_refuses_a_clash_with_an_enabled_config(monkeypatch, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_clashing_config())
    assert cli.main(["config", "enable", "alpha"]) == 0
    capsys.readouterr()
    assert cli.main(["config", "enable", "clash"]) == 1
    err = capsys.readouterr().err
    assert "error: composed configs collide on GPU GPU-2222 (alpha and clash)" in err
    assert "not enabled; 'clash' clashes with the enabled configs" in err
    assert not store_mod.is_enabled("clash")


def _pci_only(cfg):
    """``cfg`` with its GPUs and drives given by PCI bus id only."""
    for d in cfg.domains:
        d.gpu_uuid = ""
        for dr in d.drives:
            dr.serial = ""
    return cfg


def _without_pci(cfg):
    """``cfg`` with its GPUs and drives given by UUID and serial only."""
    for d in cfg.domains:
        d.gpu_pci_bus_id = ""
        for dr in d.drives:
            dr.pci_bus_id = ""
    return cfg


def test_cli_config_enable_needs_both_ids(monkeypatch, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_without_pci(_config("alpha")))
    store_mod.save(_pci_only(_config_b("beta")))
    assert cli.main(["config", "enable", "alpha"]) == 1
    err = capsys.readouterr().err
    assert "error: alpha: domain gpu0_domain: GPU GPU-1111 has no gpu_pci_bus_id" in err
    assert "error: alpha: domain gpu0_domain: drive S111 has no pci_bus_id" in err
    assert "not enabled; 'alpha' is incomplete (enabled configs need a domain, and both ids" in err
    assert cli.main(["config", "enable", "beta"]) == 1
    err = capsys.readouterr().err
    assert "error: beta: domain gpu2_domain: GPU 0000:c1:00.0 has no gpu_uuid" in err
    assert "error: beta: domain gpu2_domain: drive 0000:c3:00.0 has no serial" in err
    assert store_mod.enabled_names() == []


def test_enabled_configs_lacking_ids_block_changes(monkeypatch, capsys, inventory, tmp_path):
    # Linked by hand with one id each, a and b hide that they share GPU-2222 (0000:82:00.0).
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_without_pci(_config("a")))
    store_mod.save(_pci_only(_clashing_config("b")))
    store_mod.enable("a")
    store_mod.enable("b")
    assert cli.main(["config", "list", "--enabled"]) == 1
    err = capsys.readouterr().err
    assert "error: enabled config 'a' is invalid: " in err and "GPU GPU-2222 has no gpu_pci_bus_id" in err
    assert "error: enabled config 'b' is invalid: " in err and "GPU 0000:82:00.0 has no gpu_uuid" in err

    store_mod.save(
        Config(
            name="c",
            domains=[
                Domain(
                    name="c0",
                    gpu_uuid="GPU-4444",
                    gpu_pci_bus_id="0000:c2:00.0",
                    drives=[DriveRef(serial="S444", pci_bus_id="0000:c4:00.0")],
                )
            ],
        )
    )
    assert cli.main(["config", "enable", "c"]) == 2
    err = capsys.readouterr().err
    assert (
        "error: cannot check the enabled configs: enabled config 'a' is invalid: "
        "domain gpu0_domain: GPU GPU-1111 has no gpu_pci_bus_id; "
    ) in err
    assert "; fix it, or disable it" in err

    # Disable b, give a both ids (a itself is not compared with its old version), then c can be enabled.
    store_mod.disable("b")
    path = tmp_path / "a.yaml"
    config_mod.save_config(_config("a"), str(path))
    assert cli.main(["config", "import", "--force", str(path)]) == 0
    assert cli.main(["config", "enable", "c"]) == 0
    assert cli.main(["config", "list", "--enabled"]) == 0


def test_cli_config_enable_takes_a_lender_config_by_pci_bus_id(monkeypatch, capsys, inventory, tmp_path):
    # A vfio-pci drive has no serial in the inventory, so add-domain writes it by PCI bus id only.
    lender = Drive(
        alias="nvme4",
        linux_device=None,
        serial=None,
        pci_bus_id="0000:3c:00.0",
        driver="vfio-pci",
        storage_backend="lender",
        available=True,
    )
    inventory.drives.append(lender)
    _stub_inv(monkeypatch, inventory)
    path = str(tmp_path / "lend.yaml")
    argv = ["config", "add-domain", "-f", path, "--config-name", "lend", "--name", "l0", "--gpu", "gpu3"]
    assert cli.main(argv + ["--drives", "nvme4"]) == 0
    assert config_mod.load_config(path).domains[0].drives[0].serial == ""
    assert cli.main(["config", "import", path]) == 0
    assert cli.main(["config", "enable", "lend"]) == 0
    assert store_mod.is_enabled("lend")


def test_cli_config_enable_refuses_a_config_without_domains(monkeypatch, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    assert cli.main(["config", "init", "--empty", "--name", "empty"]) == 0
    assert cli.main(["config", "enable", "empty"]) == 1
    assert "error: empty: no domains" in capsys.readouterr().err
    assert not store_mod.is_enabled("empty")
    store_mod.enable("empty")  # linked by hand
    assert cli.main(["config", "list", "--enabled"]) == 1
    assert "error: enabled config 'empty' is invalid: no domains" in capsys.readouterr().err


def test_cli_config_init_fails_when_the_store_refuses_an_enabled_config(monkeypatch, capsys, inventory, tmp_path):
    # Like import --force: exit 2, but keep the work in a local copy.
    _stub_inv(monkeypatch, inventory)
    monkeypatch.chdir(tmp_path)
    store_mod.save(_config("alpha"))
    store_mod.enable("alpha")
    assert cli.main(["config", "init", "--empty", "--name", "alpha", "--force"]) == 2
    err = capsys.readouterr().err
    assert "error: config 'alpha' is enabled and incomplete: no domains" in err
    assert "writing a local copy to alpha-" in err and "an admin can register" not in err
    assert len(list(tmp_path.glob("alpha-*.yaml"))) == 1
    assert store_mod.load("alpha").to_dict() == _config("alpha").to_dict()
    # Other refusals keep falling back to a local copy with exit 0, as before.
    assert cli.main(["config", "init", "--empty", "--name", "alpha"]) == 0
    assert "already exists in the store" in capsys.readouterr().err


def _replace_entry(name, how):
    """Replace ``enabled/NAME.yaml`` as a hand edit might."""
    link = os.path.join(store_mod.enabled_dir(), f"{name}.yaml")
    stored = os.path.join(store_mod.available_dir(), f"{name}.yaml")
    os.remove(link)
    if how == "a copy":
        with open(stored) as src, open(link, "w") as dst:
            dst.write(src.read())
    elif how == "a link elsewhere":
        os.symlink("../conf-available/beta.yaml", link)
    elif how == "an absolute link":
        os.symlink(stored, link)


@pytest.mark.parametrize("how", ["a copy", "a link elsewhere"])
def test_enabled_entries_must_link_to_their_stored_config(monkeypatch, capsys, inventory, tmp_path, how):
    # Schedulers read the entry, the checks the stored file: they must be the same file.
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("beta"))
    store_mod.enable("alpha")
    _replace_entry("alpha", how)
    stored = os.path.join(store_mod.available_dir(), "alpha.yaml")
    msg = f"enabled/alpha.yaml is not a link to {stored}; disable 'alpha' and enable it again"
    assert cli.main(["config", "list", "--json"]) == 0
    out = capsys.readouterr()
    rows = {r["name"]: r for r in json.loads(out.out)}
    assert rows["alpha"]["enabled"] == "broken" and rows["beta"]["enabled"] is False
    assert "warning: " in out.err and msg in out.err
    assert cli.main(["config", "list"]) == 0
    assert capsys.readouterr().out.splitlines()[1].split()[:6] == ["alpha", "2", "2", "on", "-", "broken"]
    assert cli.main(["config", "list", "--enabled"]) == 1
    assert msg in capsys.readouterr().err
    assert cli.main(["config", "enable", "beta"]) == 2
    assert msg in capsys.readouterr().err
    path = tmp_path / "alpha.yaml"
    config_mod.save_config(_config("alpha"), str(path))
    assert cli.main(["config", "import", "--force", str(path)]) == 2
    assert msg in capsys.readouterr().err
    assert cli.main(["config", "disable", "alpha"]) == 0
    assert cli.main(["config", "enable", "alpha"]) == 0
    assert cli.main(["config", "enable", "beta"]) == 0
    assert cli.main(["config", "list", "--enabled"]) == 0


def test_enabled_entry_may_link_to_its_stored_config_by_absolute_path(monkeypatch, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("beta"))
    store_mod.enable("alpha")
    _replace_entry("alpha", "an absolute link")
    assert cli.main(["config", "list", "--enabled"]) == 0
    assert cli.main(["config", "enable", "beta"]) == 0


def test_dangling_enabled_entry_blocks_changes(monkeypatch, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("beta"))
    store_mod.enable("alpha")
    os.remove(os.path.join(store_mod.available_dir(), "alpha.yaml"))  # by hand, not config rm
    assert cli.main(["config", "list", "--enabled"]) == 1
    assert cli.main(["config", "enable", "beta"]) == 2
    assert "cannot check the enabled configs: no stored config named 'alpha'" in capsys.readouterr().err


def test_a_malformed_stored_config_is_a_store_error(monkeypatch, capsys, inventory):
    # e.g. `mps: true` instead of a mapping: an error, not a traceback, wherever it is read.
    import yaml

    monkeypatch.setattr(os, "geteuid", lambda: 0)
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("beta"))
    store_mod.enable("alpha")
    path = os.path.join(store_mod.available_dir(), "alpha.yaml")
    with open(path) as f:
        data = yaml.safe_load(f)
    data["mps"] = True
    with open(path, "w") as f:
        yaml.safe_dump(data, f)
    assert cli.main(["policy", "block", "--gpus", "gpu3"]) == 2
    assert cli.main(["config", "enable", "beta"]) == 2
    assert cli.main(["config", "list", "--enabled"]) == 1
    assert cli.main(["config", "list"]) == 0
    assert capsys.readouterr().err.count("cannot read stored config 'alpha': ") == 4


def test_store_save_of_an_enabled_config_needs_both_ids(monkeypatch, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.enable("alpha")
    with pytest.raises(store_mod.StoreError) as exc:
        store_mod.save(_without_pci(_config("alpha")), overwrite=True)
    assert str(exc.value).startswith(
        "config 'alpha' is enabled and incomplete: domain gpu0_domain: GPU GPU-1111 has no gpu_pci_bus_id; "
    )
    assert store_mod.load("alpha").domains[0].gpu_pci_bus_id == "0000:81:00.0"
    store_mod.save(_pci_only(_config_b("beta")))  # not enabled: one id is enough


def _no_drives(cfg):
    cfg.domains[0].drives = []
    return cfg


def _unknown_gpu(cfg):
    cfg.domains[0].gpu_uuid = "GPU-9999"
    return cfg


def _bad_backend(cfg):
    cfg.domains[0].storage_backend = "floppy"
    return cfg


def _multiuser_without_mps(cfg):
    cfg.mps_enabled, cfg.mps_multiuser = False, True
    return cfg


@pytest.mark.parametrize(
    "spoil, error",
    [
        (_no_drives, "domain gpu0_domain has no drives"),
        (_unknown_gpu, "unknown GPU UUID GPU-9999"),
        (_bad_backend, "invalid storage_backend 'floppy'"),
        (_multiuser_without_mps, "mps.multiuser requires mps.enabled: true"),
    ],
)
def test_cli_config_import_refuses_an_invalid_enabled_config(monkeypatch, capsys, inventory, tmp_path, spoil, error):
    # Saving an enabled config runs config enable's validation, with the inventory.
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.enable("alpha")
    path = tmp_path / "alpha.yaml"
    config_mod.save_config(spoil(_config("alpha")), str(path))
    assert cli.main(["config", "import", "--force", str(path)]) == 2
    err = capsys.readouterr().err
    assert "config 'alpha' is enabled and invalid: " in err and error in err
    assert store_mod.load("alpha").to_dict() == _config("alpha").to_dict()
    store_mod.disable("alpha")
    assert cli.main(["config", "import", "--force", str(path)]) == 0  # not enabled: stored as before


def _multiuser_not_a_bool(cfg):
    cfg.mps_multiuser = []
    return cfg


@pytest.mark.parametrize(
    "spoil, error",
    [
        (_no_drives, "domain gpu0_domain has no drives"),
        (_bad_backend, "invalid storage_backend 'floppy'"),
        (_multiuser_not_a_bool, "mps.multiuser must be a boolean"),  # crashed composition before
    ],
)
def test_invalid_enabled_config_fails_listing_and_blocks_changes(monkeypatch, capsys, inventory, spoil, error):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(spoil(_config("alpha")))
    store_mod.enable("alpha")  # unchecked, as if linked by hand
    store_mod.save(_config_b("beta"))
    assert cli.main(["config", "list", "--enabled", "--flatten"]) == 1
    err = capsys.readouterr().err
    assert "error: enabled config 'alpha' is invalid: " in err and error in err
    assert cli.main(["config", "enable", "beta"]) == 2
    err = capsys.readouterr().err
    assert "error: cannot check the enabled configs: enabled config 'alpha' is invalid: " in err and error in err
    assert not store_mod.is_enabled("beta")
    assert cli.main(["config", "list", "--json"]) == 0
    rows = {r["name"]: r for r in json.loads(capsys.readouterr().out)}
    assert rows["alpha"]["enabled"] == "broken" and rows["beta"]["enabled"] is False


def _block_gpu0(inventory):
    gpu = next(g for g in inventory.gpus if g.uuid == "GPU-1111")
    gpu.blocked, gpu.block_reason = True, "maintenance"


def test_cli_config_enable_refuses_what_apply_refuses_by_policy(monkeypatch, capsys, inventory, runtime_dir):
    _block_gpu0(inventory)
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    msg = "domain gpu0_domain: GPU gpu0 is blocked by policy (maintenance)"
    assert cli.main(["apply", "alpha", "--module-only", "--dry-run"]) == 1  # what schedulers run
    assert msg in capsys.readouterr().err
    assert cli.main(["config", "enable", "alpha"]) == 1
    err = capsys.readouterr().err
    assert f"error: alpha: {msg}\n" in err and "warning:" not in err
    assert "config validate" not in err  # validate only warns about it
    assert not store_mod.is_enabled("alpha")
    assert cli.main(["config", "validate", "alpha"]) == 0  # validate still only warns
    assert f"warning: {msg}; apply will refuse it without --force" in capsys.readouterr().out


def test_store_save_refuses_an_enabled_config_on_a_blocked_device(monkeypatch, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.enable("alpha")
    _block_gpu0(inventory)  # blocked after it was enabled
    with pytest.raises(store_mod.EnabledError, match="is enabled and invalid: .*GPU gpu0 is blocked by policy"):
        store_mod.save(_config("alpha"), overwrite=True)


def test_cli_config_import_checks_a_config_enabled_meanwhile(monkeypatch, capsys, inventory, tmp_path):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("clash"))
    store_mod.enable("alpha")
    real_lock = store_mod.lock

    @contextlib.contextmanager
    def lock_after_enable():
        # A concurrent `config enable clash` takes the lock first.
        store_mod.enable("clash")
        with real_lock():
            yield

    monkeypatch.setattr(store_mod, "lock", lock_after_enable)
    path = tmp_path / "clash.yaml"
    config_mod.save_config(_clashing_config(), str(path))
    assert cli.main(["config", "import", "--force", str(path)]) == 2
    assert "collide on GPU GPU-2222 (alpha and clash)" in capsys.readouterr().err
    assert store_mod.load("clash").domains[1].gpu_uuid == "GPU-4444"


def _slow_clash_check(monkeypatch, seconds=0.3):
    """Widen the window between the clash check and the write."""
    real = store_mod.enabled_clashes

    def slow(*args, **kwargs):
        clashes = real(*args, **kwargs)
        time.sleep(seconds)
        return clashes

    monkeypatch.setattr(store_mod, "enabled_clashes", slow)


def _race(*argvs):
    """Run the CLI commands at once in threads (flock serializes separate opens); their exit codes."""
    codes = [None] * len(argvs)

    def run(i, argv):
        codes[i] = cli.main(argv)

    threads = [threading.Thread(target=run, args=(i, argv)) for i, argv in enumerate(argvs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    return codes


def test_concurrent_enables_cannot_both_pass_the_clash_check(monkeypatch, inventory):
    _stub_inv(monkeypatch, inventory)
    _slow_clash_check(monkeypatch)
    store_mod.save(_config("alpha"))
    store_mod.save(_clashing_config())
    assert sorted(_race(["config", "enable", "alpha"], ["config", "enable", "clash"])) == [0, 1]
    assert len(store_mod.enabled_names()) == 1


def test_an_enable_and_an_overwrite_cannot_both_pass_the_clash_check(monkeypatch, tmp_path, inventory):
    _stub_inv(monkeypatch, inventory)
    _slow_clash_check(monkeypatch)
    store_mod.save(_config("alpha"))
    store_mod.enable("alpha")
    store_mod.save(_config_b("beta"))
    edited = _config("alpha")  # now on beta's GPU-4444
    edited.domains[1].gpu_uuid, edited.domains[1].gpu_pci_bus_id = "GPU-4444", "0000:c2:00.0"
    f = tmp_path / "alpha.yaml"
    config_mod.save_config(edited, str(f))
    codes = _race(["config", "enable", "beta"], ["config", "import", str(f), "--force"])
    assert codes.count(0) == 1  # the other one sees the winner and is refused
    enabled = [store_mod.load(n) for n in store_mod.enabled_names()]
    assert config_mod.validate_composition(enabled).ok


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_store_refuses_writes_when_it_cannot_tell_what_is_enabled(monkeypatch, capsys, inventory, tmp_path):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("beta"))
    store_mod.enable("alpha")
    store_mod.enable("beta")
    path = tmp_path / "beta.yaml"
    config_mod.save_config(_clashing_config("beta"), str(path))  # onto alpha's GPU-2222
    os.chmod(store_mod.enabled_dir(), 0)
    try:
        with pytest.raises(store_mod.StoreError, match="cannot read .*beta.yaml: .*Permission denied"):
            store_mod.is_enabled("beta")
        assert cli.main(["config", "import", "--force", str(path)]) == 2
        assert cli.main(["config", "rm", "beta"]) == 2
        assert cli.main(["config", "edit", "beta", "--force"]) == 2
        assert cli.main(["config", "disable", "beta"]) == 2
        assert capsys.readouterr().err.count("Permission denied") == 4
        assert cli.main(["config", "list", "--json"]) == 0
        out = capsys.readouterr()
        assert "warning: cannot read" in out.err
        assert [r["enabled"] for r in json.loads(out.out)] == [None, None]
    finally:
        os.chmod(store_mod.enabled_dir(), 0o755)
    assert store_mod.load("beta").domains[1].gpu_uuid == "GPU-4444"
    assert store_mod.enabled_names() == ["alpha", "beta"]


def test_store_changes_need_the_store_lock(capsys):
    store_mod.save(_config("alpha"))
    lock = store_mod.lock_path()
    os.remove(lock)
    os.mkdir(lock)  # cannot be opened for writing, even by root
    with pytest.raises(store_mod.StoreError, match="cannot lock the config store .* \\(need root\\?\\)"):
        store_mod.save(_config("alpha"), overwrite=True)
    with pytest.raises(store_mod.StoreError, match="cannot lock"):
        store_mod.delete("alpha")
    assert cli.main(["config", "enable", "alpha"]) == 2
    assert "error: cannot lock" in capsys.readouterr().err
    assert store_mod.exists("alpha") and not store_mod.is_enabled("alpha")


@pytest.mark.parametrize("umask", [0o200, 0o777])
def test_store_lock_survives_a_restrictive_umask(umask):
    old = os.umask(umask)
    try:
        store_mod.save(_config("alpha"))  # creates the lock
        store_mod.save(_config("alpha"), overwrite=True)
        store_mod.enable("alpha")
    finally:
        os.umask(old)
    lock = store_mod.lock_path()
    assert stat.S_IMODE(os.stat(lock).st_mode) == 0o600
    assert store_mod.is_enabled("alpha")


def test_store_lock_failure_is_a_store_error(monkeypatch, capsys):
    # e.g. a store on a filesystem without flock
    def no_flock(fd, op):
        raise OSError(errno.ENOLCK, "No locks available")

    store_mod.save(_config("alpha"))
    monkeypatch.setattr("fcntl.flock", no_flock)
    with pytest.raises(store_mod.StoreError, match="cannot lock the config store .*No locks available"):
        store_mod.save(_config("alpha"), overwrite=True)
    assert cli.main(["config", "rm", "alpha"]) == 2
    assert cli.main(["config", "enable", "alpha"]) == 2
    assert capsys.readouterr().err.count("error: cannot lock the config store") == 2
    assert store_mod.exists("alpha")


def test_store_reports_its_own_errors_before_locking(monkeypatch, capsys, tmp_path):
    # A typo needs no lock (so no root) and creates no store.
    monkeypatch.setenv("SCADA_CONFIG_DIR", str(tmp_path / "none"))
    assert cli.main(["config", "rm", "typo"]) == 2
    assert cli.main(["config", "enable", "typo"]) == 2
    assert capsys.readouterr().err.count("no stored config named 'typo'") == 2
    assert not (tmp_path / "none").exists()
    # Nor does an existing name, when the store cannot be locked.
    monkeypatch.setenv("SCADA_CONFIG_DIR", str(tmp_path / "store"))
    store_mod.save(_config("alpha"))
    lock = store_mod.lock_path()
    os.remove(lock)
    os.mkdir(lock)
    with pytest.raises(store_mod.StoreError, match="already exists in the store; pass --force"):
        store_mod.save(_config("alpha"))
    assert cli.main(["config", "rm", "typo"]) == 2
    assert "no stored config named 'typo'" in capsys.readouterr().err


def test_store_changes_need_only_the_store(monkeypatch, capsys, inventory, tmp_path):
    # A custom store its user can write needs no access to the runtime dir.
    _stub_inv(monkeypatch, inventory)
    (tmp_path / "file").write_text("")
    monkeypatch.setattr(cli.registry_mod, "runtime_dir", lambda: str(tmp_path / "file" / "run"))
    path = tmp_path / "alpha.yaml"
    config_mod.save_config(_config("alpha"), str(path))
    assert cli.main(["config", "import", str(path)]) == 0
    assert cli.main(["config", "enable", "alpha"]) == 0
    assert cli.main(["config", "import", "--force", str(path)]) == 0
    assert cli.main(["config", "disable", "alpha"]) == 0
    assert cli.main(["config", "rm", "alpha"]) == 0
    lock = store_mod.lock_path()
    assert stat.S_IMODE(os.stat(lock).st_mode) == 0o600
    assert store_mod.list_names() == []


def test_cli_config_enable_refuses_a_second_legacy_nsys_config(monkeypatch, capsys, inventory):
    # Disjoint devices, but both would use the one /tmp/scada_profiler_socket.
    _stub_inv(monkeypatch, inventory)
    for name, cfg in (("nsys_a", _config()), ("nsys_b", _config_b())):
        cfg.name = name
        cfg.domains = cfg.domains[:1]
        cfg.domain_groups = {}
        cfg.profiler_endpoint_mode = "legacy_nsys"
        store_mod.save(cfg)
    assert cli.main(["config", "enable", "nsys_a"]) == 0
    capsys.readouterr()
    assert cli.main(["config", "enable", "nsys_b"]) == 1
    err = capsys.readouterr().err
    assert (
        "error: configs share the legacy_nsys profiler endpoint /tmp/scada_profiler_socket (nsys_a and nsys_b)" in err
    )
    assert store_mod.enabled_names() == ["nsys_a"]


def test_cli_config_enable_takes_one_name(capsys):
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("beta"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["config", "enable", "alpha", "beta"])
    assert exc.value.code == 2
    assert "unrecognized arguments: beta" in capsys.readouterr().err
    assert store_mod.enabled_names() == []


def test_cli_config_enable_needs_the_enabled_configs_readable(monkeypatch, capsys, inventory, _isolate_config_store):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("beta"))
    store_mod.enable("alpha")
    os.remove(os.path.join(store_mod.available_dir(), "alpha.yaml"))  # leaves a dangling link
    assert cli.main(["config", "enable", "beta"]) == 2
    assert "cannot check the enabled configs: no stored config named 'alpha'" in capsys.readouterr().err
    assert not store_mod.is_enabled("beta")


def test_store_save_refuses_an_enabled_config_that_would_clash(monkeypatch, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("clash"))
    store_mod.enable("alpha")
    store_mod.enable("clash")
    with pytest.raises(store_mod.StoreError, match="'clash' is enabled and would clash: .*GPU-2222"):
        store_mod.save(_clashing_config(), overwrite=True)
    assert store_mod.load("clash").domains[1].gpu_uuid == "GPU-4444"
    store_mod.disable("clash")
    store_mod.save(_clashing_config(), overwrite=True)  # not enabled: may clash
    assert store_mod.load("clash").domains[1].gpu_uuid == "GPU-2222"


def test_cli_config_import_force_refuses_a_clash(monkeypatch, tmp_path, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("clash"))
    store_mod.enable("alpha")
    store_mod.enable("clash")
    f = tmp_path / "x.yaml"
    config_mod.save_config(_clashing_config(), str(f))
    assert cli.main(["config", "import", str(f), "--force"]) == 2
    assert "'clash' is enabled and would clash" in capsys.readouterr().err


def test_cli_config_list_enabled_flatten(monkeypatch, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_config_b("beta"))
    store_mod.save(_clashing_config("idle"))  # stored, not enabled
    store_mod.enable("alpha")
    store_mod.enable("beta")

    assert cli.main(["config", "list", "--enabled"]) == 0
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines()] == ["name", "alpha", "beta"]

    assert cli.main(["config", "list", "--enabled", "--flatten"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].split() == ["config", "domain", "gpu_uuid", "gpu_pci_bus_id", "drive_serial", "drive_pci_bus_id"]
    assert [line.split()[:3] for line in out[1:]] == [
        ["alpha", "gpu0_domain", "GPU-1111"],
        ["alpha", "gpu1_domain", "GPU-2222"],
        ["beta", "gpu2_domain", "GPU-3333"],
        ["beta", "gpu3_domain", "GPU-4444"],
    ]
    assert out[1].split()[3:] == ["0000:81:00.0", "S111", "0000:83:00.0"]

    assert cli.main(["config", "list", "--enabled", "--flatten", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [(r["config"], r["domain"]) for r in rows] == [
        ("alpha", "gpu0_domain"),
        ("alpha", "gpu1_domain"),
        ("beta", "gpu2_domain"),
        ("beta", "gpu3_domain"),
    ]
    assert rows[0] == {
        "config": "alpha",
        "domain": "gpu0_domain",
        "gpu_uuid": "GPU-1111",
        "gpu_pci_bus_id": "0000:81:00.0",
        "drives": [{"serial": "S111", "pci_bus_id": "0000:83:00.0"}],
        "mps": True,
        "mps_multiuser": False,
    }


def test_cli_config_list_flatten_puts_each_drive_on_its_own_line(capsys):
    cfg = _config("alpha")
    cfg.domains[0].drives += [
        DriveRef(serial="S333", pci_bus_id="0000:c3:00.0"),
        DriveRef(serial=None, pci_bus_id="0000:c4:00.0"),
    ]
    store_mod.save(cfg)
    assert cli.main(["config", "list", "--flatten"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [line.split() for line in out[1:]] == [
        ["alpha", "gpu0_domain", "GPU-1111", "0000:81:00.0", "S111", "0000:83:00.0"],
        ["S333", "0000:c3:00.0"],
        ["0000:c4:00.0"],
        ["alpha", "gpu1_domain", "GPU-2222", "0000:82:00.0", "S222", "0000:84:00.0"],
    ]
    pci_col = out[0].index("drive_pci_bus_id")
    assert out[2][pci_col:].strip() == "0000:c3:00.0" and out[3][pci_col:].strip() == "0000:c4:00.0"


def test_cli_config_list_enabled_reports_a_clash(monkeypatch, capsys, inventory, _isolate_config_store):
    # Links made by hand skip the enable check; the listing still finds the clash.
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.save(_clashing_config())
    store_mod.enable("alpha")
    os.symlink("../conf-available/clash.yaml", os.path.join(store_mod.enabled_dir(), "clash.yaml"))
    assert cli.main(["config", "list", "--enabled", "--flatten", "--json"]) == 1
    out = capsys.readouterr()
    assert len(json.loads(out.out)) == 4
    assert "error: composed configs collide on GPU GPU-2222 (alpha and clash)" in out.err


def test_cli_config_list_enabled_none(monkeypatch, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    assert cli.main(["config", "list", "--enabled"]) == 0
    assert capsys.readouterr().out == f"no enabled configs in {store_mod.enabled_dir()}\n"
    assert cli.main(["config", "list", "--enabled", "--flatten", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_cli_config_enable_unknown_name(capsys):
    assert cli.main(["config", "enable", "ghost"]) == 2
    assert "no stored config named 'ghost'" in capsys.readouterr().err


def test_cli_config_edit_refuses_an_enabled_config_without_force(monkeypatch, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.enable("alpha")
    monkeypatch.setattr(cli.sys, "stdin", types.SimpleNamespace(isatty=lambda: True))

    class _Wizard:
        SUMMARY = None

        def __init__(self, _inv, _name, config):
            self.config = config

        def run(self, start):
            self.config.server_env = {"SCADA_NUM_QUEUE_PAIRS": "4"}
            return self.config

    monkeypatch.setattr(cli.wizard_mod, "ConfigWizard", _Wizard)
    assert cli.main(["config", "edit", "alpha"]) == 2
    assert "config 'alpha' is enabled; disable it first, or pass --force" in capsys.readouterr().err
    assert store_mod.load("alpha").server_env == {"SCADA_NUM_QUEUE_PAIRS": "8"}

    assert cli.main(["config", "edit", "alpha", "--force"]) == 0
    assert store_mod.load("alpha").server_env == {"SCADA_NUM_QUEUE_PAIRS": "4"}
    assert store_mod.is_enabled("alpha")


_INTO_STORE = {
    "init": ["config", "init", "--empty", "--name", "alpha", "--output"],
    "add-domain": ["config", "add-domain", "--name", "x", "--gpu", "gpu2", "--drives", "nvme3", "-f"],
    "edit": ["config", "edit", "-f"],
}


@pytest.mark.parametrize(
    "where", ["stored", "enabled link", "through a link", "link then ..", "relative link then ..", "the lock"]
)
@pytest.mark.parametrize("command", sorted(_INTO_STORE))
def test_file_writes_into_the_store_are_refused(monkeypatch, capsys, inventory, tmp_path, command, where):
    _stub_inv(monkeypatch, inventory)
    monkeypatch.setattr(cli.sys, "stdin", types.SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(cli.wizard_mod, "ConfigWizard", lambda *a, **k: pytest.fail("the wizard ran"))
    store_mod.save(_config("alpha"))
    store_mod.enable("alpha")
    lock_inode = os.stat(store_mod.lock_path()).st_ino
    root, store = store_mod.config_dir(), store_mod.available_dir()
    os.symlink(store, tmp_path / "store-link")
    # "enabled-link/.." is the config dir, not tmp_path.
    os.symlink(store_mod.enabled_dir(), tmp_path / "enabled-link")
    monkeypatch.chdir(tmp_path)
    path = {
        "stored": os.path.join(store, "alpha.yaml"),
        "enabled link": os.path.join(store_mod.enabled_dir(), "alpha.yaml"),
        "through a link": str(tmp_path / "store-link" / "alpha.yaml"),
        "link then ..": os.path.join(str(tmp_path), "enabled-link", "..", "conf-available", "alpha.yaml"),
        "relative link then ..": os.path.join("enabled-link", "..", "conf-available", "alpha.yaml"),
        "the lock": store_mod.lock_path(),
    }[where]
    dirs = (root, store, store_mod.enabled_dir())
    before = [sorted(os.listdir(d)) for d in dirs]
    assert cli.main(_INTO_STORE[command] + [path]) == 2
    refused = store_mod.enabled_dir() if where == "enabled link" else store
    assert f"is in the config store {os.path.realpath(refused)}; write drafts outside it" in capsys.readouterr().err
    assert store_mod.load("alpha").to_dict() == _config("alpha").to_dict()
    assert os.path.islink(os.path.join(store_mod.enabled_dir(), "alpha.yaml"))
    assert os.stat(store_mod.lock_path()).st_ino == lock_inode
    assert [sorted(os.listdir(d)) for d in dirs] == before


@pytest.mark.parametrize("which", ["conf-available", "conf-enabled"])
@pytest.mark.parametrize("command", ["init", "add-domain"])  # edit -f reads the file first
def test_file_writes_onto_a_linked_store_dir_are_refused(monkeypatch, capsys, inventory, tmp_path, command, which):
    _stub_inv(monkeypatch, inventory)
    entry = os.path.join(store_mod.config_dir(), which)
    os.mkdir(tmp_path / which)
    os.symlink(tmp_path / which, entry)
    assert cli.main(_INTO_STORE[command] + [entry]) == 2
    assert f"is in the config store {os.path.realpath(entry)}; write drafts outside it" in capsys.readouterr().err
    assert os.readlink(entry) == str(tmp_path / which)


def test_init_fallback_copy_is_not_written_into_the_store(monkeypatch, capsys):
    store_mod.save(_config("alpha"))
    monkeypatch.chdir(store_mod.available_dir())
    assert cli.main(["config", "init", "--empty", "--name", "alpha"]) == 2  # already stored
    assert "is in the config store" in capsys.readouterr().err
    assert store_mod.list_names() == ["alpha"]


def test_file_writes_next_to_the_store_are_allowed(monkeypatch, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    drafts = store_mod.available_dir() + "-drafts"  # shares the store's path as a prefix
    os.mkdir(drafts)
    stored = os.path.join(store_mod.available_dir(), "alpha.yaml")
    draft = os.path.join(drafts, "alpha.yaml")
    argv = [
        "config",
        "add-domain",
        "-f",
        stored,
        "--output",
        draft,
        "--name",
        "x",
        "--gpu",
        "gpu2",
        "--drives",
        "nvme3",
    ]
    assert cli.main(argv) == 0  # reads the stored config, writes the draft
    assert len(config_mod.load_config(draft).domains) == 3
    assert len(store_mod.load("alpha").domains) == 2


@pytest.mark.parametrize("force", [False, True])
def test_cli_config_edit_rechecks_enabled_after_the_wizard(monkeypatch, capsys, inventory, force):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    monkeypatch.setattr(cli.sys, "stdin", types.SimpleNamespace(isatty=lambda: True))

    class _Wizard:
        SUMMARY = None

        def __init__(self, _inv, _name, config):
            self.config = config

        def run(self, start):
            store_mod.enable("alpha")  # by another process, while the wizard runs
            self.config.server_env = {"SCADA_NUM_QUEUE_PAIRS": "4"}
            return self.config

    monkeypatch.setattr(cli.wizard_mod, "ConfigWizard", _Wizard)
    argv = ["config", "edit", "alpha"] + (["--force"] if force else [])
    assert cli.main(argv) == (0 if force else 2)
    if not force:
        assert "config 'alpha' is enabled; disable it first, or pass --force" in capsys.readouterr().err
    assert store_mod.load("alpha").server_env == {"SCADA_NUM_QUEUE_PAIRS": "4" if force else "8"}


def test_cli_config_import_needs_force_over_an_enabled_config(monkeypatch, tmp_path, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    store_mod.enable("alpha")
    f = tmp_path / "x.yaml"
    config_mod.save_config(_config("alpha"), str(f))
    assert cli.main(["config", "import", str(f)]) == 2
    assert cli.main(["config", "import", str(f), "--force"]) == 0
    assert store_mod.is_enabled("alpha")


def test_cli_config_rm_refuses_an_enabled_config(monkeypatch, capsys, inventory):
    _stub_inv(monkeypatch, inventory)
    store_mod.save(_config("alpha"))
    assert cli.main(["config", "enable", "alpha"]) == 0
    assert cli.main(["config", "rm", "alpha"]) == 2
    assert "disable it first: scadactl config disable -- alpha" in capsys.readouterr().err
    assert store_mod.exists("alpha")


# --------------------------------------------------------------------------- #
# apply / stop --domains
# --------------------------------------------------------------------------- #
def _write(tmp_path, cfg: Config) -> str:
    path = tmp_path / "cfg.yaml"
    config_mod.save_config(cfg, str(path))
    return str(path)


def _record(monkeypatch):
    """Stub apply_config and stop_config; record the selection the CLI hands each."""
    seen = []
    monkeypatch.setattr(
        apply_mod,
        "apply_config",
        lambda sel, inv, dry_run, force, on_startup_error: (
            seen.append([d.name for d in sel.scoped.domains]) or apply_mod.ApplyResult("cfg")
        ),
    )
    monkeypatch.setattr(
        apply_mod,
        "stop_config",
        lambda name, dry_run, force, domains, config: (
            seen.append((domains, config and config.name)) or apply_mod.ApplyResult(name)
        ),
    )
    return seen


@pytest.mark.parametrize(
    "argv",
    [
        ["apply", "-f", "FILE", "--dry-run", "--domains", "pair"],
        ["stop", "-f", "FILE", "--domains", "pair"],
        ["stop", "--config", "cfg", "--domains", "pair"],  # the stored config
    ],
)
def test_cli_refuses_a_numeric_name_cleanly(runtime_dir, tmp_path, monkeypatch, capsys, argv):
    # An error message, not a traceback.
    seen = _record(monkeypatch)
    path = tmp_path / "c.yaml"
    path.write_text("name: cfg\ndomains: [{name: 0}, {name: 1}]\ndomain_groups: {pair: [0, 1]}\n")
    os.makedirs(cli.store_mod.available_dir(), exist_ok=True)
    with open(cli.store_mod._path("cfg"), "w") as f:
        f.write(path.read_text())

    assert cli.main([str(path) if a == "FILE" else a for a in argv]) == 2

    assert "domain name 0, domain name 1, member 0 of domain_group pair" in capsys.readouterr().err
    assert seen == []


@pytest.mark.parametrize(
    "argv",
    [
        ["apply", "cfg", "--dry-run", "--domains", "d0", "--domains", "d1"],
        ["stop", "--config", "cfg", "--domains", "d0", "--domains", "d1"],
        ["stop", "--config", "cfg", "--domains", "d0", "--domains=d0"],
        ["run", "--domains", "d0", "--domains", "d1", "--", "true"],
        ["env", "--domains", "d0", "--domains", "d1"],
    ],
)
def test_cli_refuses_a_repeated_domain_option(runtime_dir, monkeypatch, capsys, argv):
    # argparse would keep only the last: `stop ... --domains d0 --domains d1` would stop only d1.
    seen = _record(monkeypatch)

    with pytest.raises(SystemExit) as exit_:
        cli.main(argv)

    assert exit_.value.code == 2
    assert "argument --domains: given more than once; list the names in one, e.g. --domains a,b" in (
        capsys.readouterr().err
    )
    assert seen == []


@pytest.mark.parametrize("argv", [["run", "--domain", "d0", "--", "true"], ["env", "--domain", "d0"]])
def test_cli_run_and_env_take_domains_only(runtime_dir, capsys, argv):
    with pytest.raises(SystemExit) as exit_:
        cli.main(argv)

    assert exit_.value.code == 2
    assert "unrecognized arguments: --domain" in capsys.readouterr().err


def test_cli_apply_rejects_an_unknown_domain(runtime_dir, tmp_path, capsys, make_config):
    rc = cli.main(["apply", "-f", _write(tmp_path, make_config()), "--dry-run", "--domains", "d1,nope"])

    assert rc == 2
    assert "config 'cfg' has no domain nope (domains: d0, d1)" in capsys.readouterr().err


def test_cli_apply_takes_domain_names_and_stop_hands_them_on(
    runtime_dir, tmp_path, monkeypatch, capsys, inventory, make_config
):
    monkeypatch.setattr(cli.inventory_mod, "collect_inventory", lambda: inventory)
    seen = _record(monkeypatch)
    cfg = make_config(3)
    path = _write(tmp_path, cfg)
    cli.store_mod.save(cfg)

    assert cli.main(["apply", "-f", path, "--domains", "d2,d0,d2"]) == 0
    assert cli.main(["apply", "-f", path, "--domains", "pair"]) == 2  # a group, not a domain
    assert "--domains takes domain names, not groups (pair: d0, d1)" in capsys.readouterr().err
    assert cli.main(["stop", "-f", path, "--domains", "d1"]) == 0
    assert cli.main(["stop", "--config", "cfg", "--domains", "d1,d2"]) == 0  # with the stored config
    assert cli.main(["stop", "--config", "other", "--domains", "x"]) == 0  # not stored
    assert seen == [
        ["d0", "d2"],  # deduplicated, in config order
        (["d1"], "cfg"),  # -f FILE: checked against the file's domains
        (["d1", "d2"], "cfg"),  # with the stored config, checked under the lock
        (["x"], None),
    ]


def test_cli_stop_leaves_resolution_to_the_locked_stop(runtime_dir, monkeypatch):
    # Reading the registry here, before stop takes the host lock, would race an apply.
    seen = _record(monkeypatch)
    monkeypatch.setattr(cli.registry_mod, "read_registry", lambda: pytest.fail("the CLI read the registry"))

    assert cli.main(["stop", "--config", "cfg"]) == 0
    assert cli.main(["stop", "--config", "cfg", "--domains", "d1,d0"]) == 0
    assert seen == [(None, None), (["d1", "d0"], None)]


def test_cli_stop_file_follows_the_file(runtime_dir, tmp_path, monkeypatch, capsys, make_config, seed_running):
    seed_running(make_config())  # d0 and d1 run
    seen = _record(monkeypatch)
    file = make_config(3)
    file.domains[1].name = "d1x"  # the file passed with -f renamed d1 and added d2
    path = _write(tmp_path, file)

    assert cli.main(["stop", "-f", path, "--domains", "d2,d0"]) == 0  # stop skips d2, which does not run
    assert cli.main(["stop", "-f", path]) == 0  # no --domains: the file's domains
    assert cli.main(["stop", "-f", path, "--domains", "d1"]) == 2  # running d1 is not in this file: left alone
    assert "has no domain d1 (domains: d0, d1x, d2)" in capsys.readouterr().err
    assert seen == [(["d0", "d2"], "cfg"), (["d0", "d1x", "d2"], "cfg")]


def test_cli_stop_reports_an_unreadable_stored_config(runtime_dir, monkeypatch, capsys):
    os.makedirs(cli.store_mod.available_dir())
    with open(cli.store_mod._path("cfg"), "w") as f:
        f.write("domains: [unclosed\n")
    seen = _record(monkeypatch)

    assert cli.main(["stop", "--config", "cfg", "--domains", "d0"]) == 2
    assert "cannot read stored config 'cfg'" in capsys.readouterr().err
    assert seen == []


@pytest.mark.parametrize(
    "argv",
    [["stop", "--domains", "d0"], ["stop", "--all", "--domains", "d0"]],
)
def test_cli_stop_domain_needs_a_config(capsys, argv):
    assert cli.main(argv) == 2
    assert "--domains needs --config NAME or -f FILE" in capsys.readouterr().err
