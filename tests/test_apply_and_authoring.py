# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply dry-run reconcile, config authoring, and CLI dispatch smoke tests."""

from __future__ import annotations

import json

import pytest

from scadactl import apply as apply_mod
from scadactl import cli, client as client_mod, config as config_mod, registry as reg_mod
from scadactl.apply import _wait_for_domain_socket
from scadactl.backend import binding, launcher
from scadactl.backend.binding import BindResult
from scadactl.models import Domain, DriveRef, Config


def _config():
    return Config(
        name="custom-layout",
        mps_enabled=True,
        server_env={"SCADA_NUM_QUEUE_PAIRS": "64"},
        domains=[
            Domain(
                name="gpu0_domain",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                drives=[DriveRef(serial="S111", pci_bus_id="0000:83:00.0")],
                server_env={"SCADA_NUM_QUEUE_PAIRS": "128"},
            ),
        ],
    )


def test_apply_dry_run_no_host_changes(runtime_dir, inventory):
    res = apply_mod.apply_config(_config(), inventory, dry_run=True)
    assert res.ok, res.errors
    # dry-run does NOT write the registry
    import os

    assert not os.path.exists(reg_mod.registry_path())
    # the in-memory registry is built and tagged with the config
    assert res.registry.active_configs == ["custom-layout"]
    d = res.registry.domains[0]
    assert d.host_cuda_visible_devices == "0"
    assert d.server_env["SCADA_NUM_QUEUE_PAIRS"] == "128"
    assert any("publish" in a for a in res.actions)


def test_kernel_dry_run_shows_bdf_when_unvme_mapping_is_unavailable(runtime_dir, inventory):
    res = apply_mod.apply_config(_config(), inventory, dry_run=True)

    assert res.ok, res.errors
    assert any("config '0 0000:83:00.0'" in action for action in res.actions)


def test_kernel_apply_waits_for_socket_after_launch(runtime_dir, inventory, monkeypatch):
    cfg = _config()
    cfg.mps_enabled = False
    readiness_calls = []
    monkeypatch.setattr(
        binding,
        "bind_drives",
        lambda pci_addresses, **kwargs: BindResult(
            returncode=0,
            bound_pci=list(pci_addresses),
            unvme_by_pci={pci: "/dev/unvme0" for pci in pci_addresses},
        ),
    )
    monkeypatch.setattr(
        launcher,
        "launch_domain",
        lambda **kwargs: launcher.LaunchResult(returncode=0, pid=17, log_dir="/tmp/gpu0_domain"),
    )
    monkeypatch.setattr(
        apply_mod,
        "_wait_for_domain_socket",
        lambda *args: readiness_calls.append(args) or "ready",
    )

    res = apply_mod.apply_config(cfg, inventory)

    assert res.ok, res.errors
    assert len(readiness_calls) == 1
    assert readiness_calls[0][0] == res.registry.domains[0].socket


@pytest.mark.parametrize("exited", [False, True])
@pytest.mark.parametrize("reporting_fails", [False, True])
def test_kernel_apply_rolls_back_when_socket_never_becomes_ready(
    runtime_dir, inventory, monkeypatch, tmp_path, exited, reporting_fails
):
    cfg = _config()
    cfg.mps_enabled = False
    stop_calls, unbind_calls = [], []
    reported = []
    log = tmp_path / "server.log"
    log.write_text("CUDA initialization failed\n")
    monkeypatch.setattr(
        binding,
        "bind_drives",
        lambda pci_addresses, **kwargs: BindResult(
            returncode=0,
            bound_pci=list(pci_addresses),
            unvme_by_pci={pci: "/dev/unvme0" for pci in pci_addresses},
        ),
    )
    monkeypatch.setattr(
        binding,
        "unbind_drives",
        lambda pci_addresses, **kwargs: (
            unbind_calls.append((list(pci_addresses), list(reported)))
            or BindResult(returncode=0, released_pci=list(pci_addresses))
        ),
    )
    monkeypatch.setattr(
        launcher,
        "launch_domain",
        lambda **kwargs: launcher.LaunchResult(returncode=0, pid=17, log_dir=str(tmp_path), log_path=str(log)),
    )
    monkeypatch.setattr(
        launcher,
        "stop_domain",
        lambda *args, **kwargs: stop_calls.append(args) or launcher.LaunchResult(returncode=0),
    )
    if exited:
        monkeypatch.setattr(launcher.LaunchResult, "process_exited", lambda self: True)
        monkeypatch.setattr(apply_mod, "_wait_for_domain_socket", _wait_for_domain_socket)
    else:
        monkeypatch.setattr(apply_mod, "_wait_for_domain_socket", lambda *args: "timeout")

    def report(error):
        reported.append(error)
        if reporting_fails:
            raise BrokenPipeError("startup reporter closed")

    res = apply_mod.apply_config(cfg, inventory, on_startup_error=report)

    assert not res.ok
    assert reported == res.errors
    assert unbind_calls == [(["0000:83:00.0"], reported)]
    if exited:
        assert "server exited before becoming ready" in reported[0]
        assert f"server log: {log}" in reported[0]
        assert "CUDA initialization failed" in reported[0]
        assert not stop_calls
    else:
        assert "did not become ready" in reported[0]
        assert stop_calls == [("custom-layout", "gpu0_domain")]


@pytest.mark.parametrize("override, expected", [(None, 30), ("45.5", 45.5), ("invalid", 30)])
def test_domain_ready_timeout(monkeypatch, override, expected):
    if override is None:
        monkeypatch.delenv("SCADA_DOMAIN_READY_TIMEOUT_SEC", raising=False)
    else:
        monkeypatch.setenv("SCADA_DOMAIN_READY_TIMEOUT_SEC", override)
    assert apply_mod._domain_ready_timeout() == expected


def test_apply_carries_domain_groups_into_registry(runtime_dir, inventory):
    from scadactl import client as client_mod

    p = Config(
        name="multi",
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
    res = apply_mod.apply_config(p, inventory, dry_run=True)
    assert res.ok, res.errors
    reg = res.registry
    assert reg.configs[0].domain_groups["all"] == ["gpu0_domain", "gpu1_domain"]
    # the client can now resolve the group name
    assert [d.name for d in client_mod.resolve_selection(reg, "all")] == ["gpu0_domain", "gpu1_domain"]


def test_apply_dry_run_blocks_on_validation_error(runtime_dir, inventory):
    p = _config()
    p.domains[0].gpu_uuid = "GPU-NOPE"
    res = apply_mod.apply_config(p, inventory, dry_run=True)
    assert not res.ok
    assert any("unknown GPU UUID" in e for e in res.errors)


def test_build_registry_domains_drive_identity(inventory):
    domains = apply_mod.build_registry_domains(_config(), inventory)
    drv = domains[0].drives[0]
    assert drv.serial == "S111"
    assert drv.linux_device_before_bind == "/dev/nvme2n1"
    assert drv.model == "PM1735"


def test_authoring_add_domain_writes_stable_ids(inventory):
    prof = config_mod.empty_config("p")
    assert prof.server_env["SCADA_NUM_QUEUE_PAIRS"] == "16"
    config_mod.add_domain(prof, inventory, name="d1", gpu_token="gpu1", drive_tokens=["nvme1"])
    d = prof.domains[0]
    # aliases resolved to stable identifiers
    assert d.gpu_uuid == "GPU-2222"
    assert d.gpu_pci_bus_id == "0000:82:00.0"
    assert d.drives[0].serial == "S222"
    assert d.drives[0].pci_bus_id == "0000:84:00.0"


def test_authoring_add_domain_rejects_empty_drive_selection(inventory):
    config = config_mod.empty_config("p")

    try:
        config_mod.add_domain(config, inventory, name="d1", gpu_token="gpu1", drive_tokens=[])
    except ValueError as exc:
        assert str(exc) == "a domain requires at least one drive"
    else:
        raise AssertionError("expected empty drive selection to fail")


@pytest.mark.parametrize(
    "name, error",
    [
        ("gpu0 domain", "invalid domain name 'gpu0 domain'"),
        ("a,b", "invalid domain name 'a,b'"),
        ("-d1", "invalid domain name '-d1'"),
        ("all", "domain name 'all' is reserved"),
        ("pair", "a domain_group is already named pair"),
        ("d0", "domain name already exists: d0"),
    ],
)
def test_authoring_add_domain_refuses_a_name_validation_refuses(inventory, name, error):
    config = config_mod.empty_config("p")
    config_mod.add_domain(config, inventory, name="d0", gpu_token="gpu0", drive_tokens=["nvme0"])
    config.domain_groups = {"pair": ["d0"]}

    with pytest.raises(ValueError, match=error):
        config_mod.add_domain(config, inventory, name=name, gpu_token="gpu1", drive_tokens=["nvme1"])

    assert [d.name for d in config.domains] == ["d0"]
    assert config_mod.validate_config(config).ok


def test_cli_add_domain_refuses_a_name_and_writes_nothing(runtime_dir, tmp_path, capsys, monkeypatch, inventory):
    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", lambda: inventory)
    path = tmp_path / "new.yaml"

    rc = cli.main(
        ["config", "add-domain", "--name", "gpu0 domain", "--gpu", "gpu0", "--drives", "nvme0", "-f", str(path)]
    )

    assert rc == 2
    assert "error: invalid domain name 'gpu0 domain'" in capsys.readouterr().err
    assert not path.exists()


def test_cli_add_domain_creates_new_file(runtime_dir, tmp_path, capsys, monkeypatch, inventory):
    # add-domain with -f pointing at a nonexistent file should CREATE it,
    # not raise FileNotFoundError.
    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", lambda: inventory)
    path = tmp_path / "new.yaml"
    assert not path.exists()
    rc = cli.main(["config", "add-domain", "--name", "d1", "--gpu", "gpu0", "--drives", "nvme0", "-f", str(path)])
    assert rc == 0
    assert path.exists()
    loaded = config_mod.load_config(str(path))
    assert loaded.domains[0].gpu_uuid == "GPU-1111"


def test_seed_from_resources(inventory):
    prof = config_mod.seed_config_from_resources(inventory, "p", ["gpu0", "gpu1"], ["nvme0", "nvme1"])
    assert len(prof.domains) == 2
    assert prof.domains[0].gpu_uuid == "GPU-1111"
    assert "all" in prof.domain_groups


def test_config_yaml_roundtrip(inventory, tmp_path):
    prof = _config()
    path = tmp_path / "p.yaml"
    config_mod.save_config(prof, str(path))
    loaded = config_mod.load_config(str(path))
    assert loaded.name == "custom-layout"
    assert loaded.mps_enabled is True
    assert loaded.domains[0].server_env["SCADA_NUM_QUEUE_PAIRS"] == "128"
    assert loaded.schema_version == 2


def test_legacy_nsys_config_roundtrip_and_registry_endpoint(inventory, tmp_path):
    prof = _config()
    prof.profiler_endpoint_mode = "legacy_nsys"
    # Legacy mode is intentionally limited to a single domain.
    prof.domains = prof.domains[:1]
    path = tmp_path / "legacy.yaml"
    config_mod.save_config(prof, str(path))
    loaded = config_mod.load_config(str(path))
    assert loaded.profiler_endpoint_mode == "legacy_nsys"
    rd = apply_mod.build_registry_domains(loaded, inventory)[0]
    assert rd.profiler_socket == "/tmp/scada_profiler_socket"
    assert rd.profiler_endpoint_mode == "legacy_nsys"


# ---- CLI dispatch smoke tests ---- #
def test_cli_help_runs(capsys):
    assert cli.main([]) == 0  # prints help, exits 0
    out = capsys.readouterr().out
    assert "inventory" in out and "apply" in out


def test_normalize_command_strips_leading_separator():
    # argparse REMAINDER keeps the '--'; cmd_run must drop a single leading one.
    assert cli._normalize_command(["--", "python", "train.py"]) == ["python", "train.py"]
    assert cli._normalize_command(["python", "train.py"]) == ["python", "train.py"]
    assert cli._normalize_command(["--", "torchrun", "--nproc_per_node=2"]) == ["torchrun", "--nproc_per_node=2"]
    assert cli._normalize_command([]) == []
    assert cli._normalize_command(None) == []


def test_cli_run_missing_command(runtime_dir, capsys):
    # selection ok but only the separator after `--` -> no command
    rc = cli.main(["run", "--domains", "gpu0_domain", "--"])
    assert rc == 2
    assert "no command" in capsys.readouterr().err


def test_cli_status_empty(runtime_dir, capsys):
    rc = cli.main(["status"])
    assert rc == 0
    assert "No active domains" in capsys.readouterr().out


def test_cli_validate(runtime_dir, tmp_path, capsys, monkeypatch, inventory):
    # avoid touching real NVML/nvme by stubbing inventory collection
    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", lambda: inventory)
    path = tmp_path / "p.yaml"
    config_mod.save_config(_config(), str(path))
    rc = cli.main(["config", "validate", "-f", str(path)])
    assert rc == 0
    assert "OK" in capsys.readouterr().out


def test_cli_apply_dry_run_json(runtime_dir, tmp_path, capsys, monkeypatch, inventory):
    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", lambda: inventory)
    path = tmp_path / "p.yaml"
    config_mod.save_config(_config(), str(path))
    rc = cli.main(["apply", "-f", str(path), "--dry-run", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["config"] == "custom-layout"
    assert data["domains"][0]["host_cuda_visible_devices"] == "0"


def test_cli_apply_dry_run_commands_tolerates_missing_inventory(runtime_dir, tmp_path, capsys, monkeypatch):
    # Inventory collection failing -> _load_inventory_best_effort() returns None;
    # apply --dry-run --commands must still render, not crash (regression).
    def _boom():
        raise RuntimeError("inventory exploded")

    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", _boom)
    path = tmp_path / "p.yaml"
    config_mod.save_config(_config(), str(path))
    rc = cli.main(["apply", "-f", str(path), "--dry-run", "--commands"])
    assert "Commands:" in capsys.readouterr().out


def test_cli_apply_dry_run(runtime_dir, tmp_path, capsys, monkeypatch, inventory):
    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", lambda: inventory)
    path = tmp_path / "p.yaml"
    config_mod.save_config(_config(), str(path))
    rc = cli.main(["apply", "-f", str(path), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "gpu0_domain" in out


def _drive_interactive(monkeypatch, inventory, answers):
    """Wire up a fake TTY + scripted ``input()`` for interactive-init tests."""
    import io

    class _Tty(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", lambda: inventory)
    monkeypatch.setattr("sys.stdin", _Tty())
    it = iter(answers)
    monkeypatch.setattr("builtins.input", lambda *a, **k: next(it))


def test_cli_interactive_init_build(runtime_dir, tmp_path, monkeypatch, inventory):
    # 2 domains, MPS kept on (new default), NUM_QUEUE_PAIRS changed to 8.
    _drive_interactive(
        monkeypatch,
        inventory,
        [
            "multi",  # config name
            "gpu0",  # domain 1 GPU
            "nvme0,nvme1",  # its drives
            "",  # root-only socket
            "gpu1",  # domain 2 GPU
            "nvme2,nvme3",  # its drives
            "",  # root-only socket
            "",  # blank GPU -> finish
            "",  # done defining domains? -> yes
            "",  # 'all' group? -> yes
            "",  # enable MPS? -> default yes
            "",  # multiuser MPS? -> default yes
            "n",  # keep default server env? -> no, edit
            "8",  # SCADA_NUM_QUEUE_PAIRS
            "",  # SCADA_QUEUE_SIZE_SQ_GPU -> keep
            "",  # SCADA_QUEUE_SIZE_CQ_GPU -> keep
            "",  # write this config? -> yes
        ],
    )
    out = tmp_path / "multi.yaml"
    rc = cli.main(["config", "init", "-o", str(out)])
    assert rc == 0
    prof = config_mod.load_config(str(out))
    assert prof.name == "multi"
    assert [d.name for d in prof.domains] == ["gpu0_domain", "gpu1_domain"]
    assert prof.domains[0].gpu_uuid == "GPU-1111"
    assert prof.domains[0].drives[0].serial == "S111"
    assert prof.domains[1].drives[1].serial == "S444"
    assert prof.mps_enabled is True
    assert prof.mps_multiuser is True
    assert prof.server_env["SCADA_NUM_QUEUE_PAIRS"] == "8"
    assert prof.server_env["SCADA_QUEUE_SIZE_SQ_GPU"] == "1024"
    assert prof.domain_groups["all"] == ["gpu0_domain", "gpu1_domain"]
    assert prof.profiler_endpoint_mode == "managed"


def test_cli_interactive_init_single_gpu_can_select_legacy_nsys(runtime_dir, tmp_path, monkeypatch, inventory):
    _drive_interactive(
        monkeypatch,
        inventory,
        [
            "single",  # config name
            "gpu0",
            "nvme0",  # one domain
            "",  # root-only socket
            "",
            "",  # finish domains
            "",  # MPS -> default yes
            "",  # multiuser MPS -> default yes
            "legacy_nsys",  # profiler endpoint mode
            "",  # keep server env
            "",  # write config
        ],
    )
    out = tmp_path / "single.yaml"
    assert cli.main(["config", "init", "-o", str(out)]) == 0
    prof = config_mod.load_config(str(out))
    assert prof.profiler_endpoint_mode == "legacy_nsys"


def test_cli_interactive_init_no_gpu_surfaces_warning(runtime_dir, monkeypatch, capsys):
    # With NVML unavailable the inventory is empty but carries a warning; `config
    # init` must surface that reason, not just a bare "no GPUs detected" (the
    # symptom that looks wrong when nvidia-smi clearly shows GPUs).
    import io
    from scadactl.models import Inventory

    class _Tty(io.StringIO):
        def isatty(self):
            return True

    empty = Inventory(
        gpus=[],
        drives=[],
        warnings=["GPU inventory unavailable: NVML bindings are not installed."],
    )
    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", lambda: empty)
    monkeypatch.setattr("sys.stdin", _Tty())

    rc = cli.main(["config", "init", "--name", "x"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "NVML bindings are not installed" in err
    assert "no GPUs detected" in err


def test_cli_interactive_init_edit_mps(runtime_dir, tmp_path, monkeypatch, inventory):
    # Reject the summary, edit MPS off, then confirm.
    _drive_interactive(
        monkeypatch,
        inventory,
        [
            "multi",
            "gpu0",
            "nvme0,nvme1",
            "",  # root-only socket
            "gpu1",
            "nvme2,nvme3",
            "",  # root-only socket
            "",
            "",  # finish domains
            "",  # 'all' group? -> yes
            "",  # MPS? -> yes
            "",  # multiuser MPS? -> yes
            "",  # keep server env? -> yes
            "n",  # write? -> no -> edit menu
            "3",  # edit MPS
            "n",  # enable MPS? -> no
            "",  # write? -> yes
        ],
    )
    out = tmp_path / "m.yaml"
    assert cli.main(["config", "init", "-o", str(out)]) == 0
    prof = config_mod.load_config(str(out))
    assert prof.mps_enabled is False
    assert len(prof.domains) == 2


def test_cli_interactive_init_remove_domain(runtime_dir, tmp_path, monkeypatch, inventory):
    # Build 2, reject, remove one; 'all' group drops since <2 remain.
    _drive_interactive(
        monkeypatch,
        inventory,
        [
            "multi",
            "gpu0",
            "nvme0,nvme1",
            "",  # root-only socket
            "gpu1",
            "nvme2,nvme3",
            "",  # root-only socket
            "",
            "",  # finish domains
            "",  # 'all' group? -> yes
            "",  # MPS? -> yes
            "",  # multiuser MPS? -> yes
            "",  # keep server env? -> yes
            "n",  # write? -> no
            "1",  # edit domains
            "r",  # remove
            "gpu1",  # remove gpu1_domain
            "",  # finish removing
            "",  # write? -> yes
        ],
    )
    out = tmp_path / "m.yaml"
    assert cli.main(["config", "init", "-o", str(out)]) == 0
    prof = config_mod.load_config(str(out))
    assert [d.name for d in prof.domains] == ["gpu0_domain"]
    assert "all" not in prof.domain_groups


def test_cli_interactive_init_modify_pool_filtering(runtime_dir, tmp_path, monkeypatch, inventory):
    # Modify gpu0_domain: a drive held by gpu1_domain is rejected; its own
    # freed drives are selectable.
    _drive_interactive(
        monkeypatch,
        inventory,
        [
            "multi",
            "gpu0",
            "nvme0,nvme1",
            "",  # root-only socket
            "gpu1",
            "nvme2,nvme3",
            "",  # root-only socket
            "",
            "",  # finish domains
            "",  # 'all' group? -> yes
            "",  # MPS? -> yes
            "",  # multiuser MPS? -> yes
            "",  # keep server env? -> yes
            "n",  # write? -> no
            "1",  # edit domains
            "m",  # modify
            "gpu0",  # modify gpu0_domain
            "nvme2",  # held by gpu1_domain -> rejected
            "nvme0",  # accepted (1 drive)
            "",  # keep root-only socket
            "",  # write? -> yes
        ],
    )
    out = tmp_path / "m.yaml"
    assert cli.main(["config", "init", "-o", str(out)]) == 0
    prof = config_mod.load_config(str(out))
    by_name = {d.name: d for d in prof.domains}
    assert [dr.serial for dr in by_name["gpu0_domain"].drives] == ["S111"]
    assert [dr.serial for dr in by_name["gpu1_domain"].drives] == ["S333", "S444"]


def test_per_domain_log_dirs_are_distinct(runtime_dir, inventory):
    from scadactl.backend import launcher

    # two domains in one config must not share a log dir / pidfile
    assert launcher.domain_log_dir("p", "d1") != launcher.domain_log_dir("p", "d2")
    assert launcher.domain_log_dir("p", "d1").endswith("/p/d1")

    p = Config(
        name="multi",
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
    res = apply_mod.apply_config(p, inventory, dry_run=True)
    assert res.ok, res.errors
    launch_actions = [a for a in res.actions if a.startswith("launch domain")]
    assert "log-dir /var/log/scada/multi/d0" in launch_actions[0]
    assert "log-dir /var/log/scada/multi/d1" in launch_actions[1]


def test_read_launched_process_parses_pidfile(tmp_path):
    from scadactl.backend import launcher

    pf = tmp_path / launcher.PIDFILE_NAME
    pf.write_text(
        "# scada-swap-domains pidfile (managed by manage-scada-domains)\n"
        "0\t12345\t/usr/bin/scada-swap-domain\t99887766\n"
        "2\t12346\t/usr/bin/scada-swap-domain\t99887767\n"
    )
    assert launcher._read_launched_process(str(tmp_path), "0") == (12345, "99887766")
    assert launcher._read_launched_process(str(tmp_path), "2") == (12346, "99887767")
    assert launcher._read_launched_process(str(tmp_path), "1") == (None, None)
    assert launcher._read_launched_process(str(tmp_path), "9") == (None, None)


# ---- CLI dry-run reconciliation tests ---- #
def test_cli_apply_dry_run_shows_noop(runtime_dir, tmp_path, capsys, monkeypatch, inventory):
    """An unchanged re-apply of an already-active config is a NO-OP."""
    from scadactl import reconcile as reconcile_mod
    from scadactl import registry as registry_mod

    prof = _config()
    path = tmp_path / "p.yaml"
    config_mod.save_config(prof, str(path))

    # Seed registry with the config active and its domains matching the desired shape.
    desired = apply_mod.build_registry_domains(prof, inventory)
    registry_mod.write_registry(
        registry_mod.reconcile_add_config(registry_mod.Registry(), prof.name, desired, mps_enabled=prof.mps_enabled)
    )

    # All domains alive.
    monkeypatch.setattr(reconcile_mod, "_domain_alive", lambda rd: True)
    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", lambda: inventory)

    rc = cli.main(["apply", "-f", str(path), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "no changes" in out or "no-op" in out


def test_cli_apply_dry_run_notes_adopt(runtime_dir, tmp_path, capsys, monkeypatch):
    """An idle unmanaged unvme drive is reported as adopted (kept as is) in dry-run."""
    from scadactl.models import Inventory, Drive, GPU

    # Build a minimal inventory: 1 GPU + 1 unvme drive (unmanaged orphan).
    orphan_inv = Inventory(
        gpus=[
            GPU(alias="gpu0", smi_index=0, uuid="GPU-1111", pci_bus_id="0000:81:00.0", name="NVIDIA H100 80GB"),
        ],
        drives=[
            Drive(
                alias="nvme0",
                linux_device="/dev/unvme0",
                serial="S111",
                model="PM1735",
                lba_size=4096,
                namespace=1,
                pci_bus_id="0000:83:00.0",
                pcie="gen4 x4",
                driver="unvme",
            ),
        ],
    )

    # Config targeting that GPU and drive.
    prof = Config(
        name="test-adopt",
        domains=[
            Domain(
                name="gpu0_domain",
                gpu_uuid="GPU-1111",
                gpu_pci_bus_id="0000:81:00.0",
                drives=[DriveRef(serial="S111", pci_bus_id="0000:83:00.0")],
            ),
        ],
    )
    path = tmp_path / "p.yaml"
    config_mod.save_config(prof, str(path))

    # Empty registry (drive is unmanaged).
    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", lambda: orphan_inv)
    # Idle, whether or not this host has fuser.
    from scadactl import reconcile as reconcile_mod

    monkeypatch.setattr(reconcile_mod, "_device_in_use", lambda dev: False)

    rc = cli.main(["apply", "-f", str(path), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "will adopt" in out
    assert "0000:83:00.0" in out


def test_cli_apply_dry_run_refuses_incompatible(runtime_dir, tmp_path, capsys, monkeypatch, inventory):
    """An active config with a different definition is REFUSED."""
    from scadactl import reconcile as reconcile_mod
    from scadactl import registry as registry_mod
    from scadactl.models import Registry, RegistryDomain, RegistryDrive

    prof = _config()
    path = tmp_path / "p.yaml"
    config_mod.save_config(prof, str(path))

    # Seed registry with the config active, but mutate one domain's definition
    # (change server_env to differ from what the config has).
    desired = apply_mod.build_registry_domains(prof, inventory)
    reg = registry_mod.reconcile_add_config(registry_mod.Registry(), prof.name, desired)

    # Mutate the first domain to differ from the config's definition.
    if reg.domains:
        reg.domains[0].server_env = {"X": "1"}  # A different server_env.

    registry_mod.write_registry(reg)

    # All domains alive.
    monkeypatch.setattr(reconcile_mod, "_domain_alive", lambda rd: True)
    monkeypatch.setattr("scadactl.cli.inventory_mod.collect_inventory", lambda: inventory)

    rc = cli.main(["apply", "-f", str(path), "--dry-run"])
    assert rc == 1
    out = capsys.readouterr().out
    # Should report incompatibility and refuse.
    assert "different definition" in out.lower() or "incompatible" in out.lower() or "refuse" in out.lower()


def test_cli_apply_requires_root_for_real_run(tmp_path, capsys, monkeypatch):
    # A real (non-dry-run) apply must fail fast for a non-root user with a clear
    # "run as root" message -- BEFORE reading the config or touching the host --
    # rather than a deep, incidental PermissionError (config store or host lock).
    import os

    path = tmp_path / "p.yaml"
    config_mod.save_config(_config(), str(path))
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    called = {"n": 0}
    monkeypatch.setattr(apply_mod, "apply_config", lambda *a, **k: called.__setitem__("n", called["n"] + 1))

    rc = cli.main(["apply", "-f", str(path)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "root" in err and "scadactl apply" in err
    assert called["n"] == 0  # never reached the host-mutating step


def test_cli_apply_dry_run_stays_unprivileged(tmp_path, capsys, monkeypatch, inventory):
    # Dry-run is a read-only preview: it must NOT require root.
    import os

    path = tmp_path / "p.yaml"
    config_mod.save_config(_config(), str(path))
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(cli, "_load_inventory_best_effort", lambda: inventory)

    rc = cli.main(["apply", "-f", str(path), "--dry-run"])

    out = capsys.readouterr()
    assert rc == 0
    assert "must be run as root" not in out.err


def test_cli_stop_requires_root_for_real_run(capsys, monkeypatch):
    import os

    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    stop_calls = {"all": 0, "config": 0}
    monkeypatch.setattr(apply_mod, "stop_all", lambda *a, **k: stop_calls.__setitem__("all", stop_calls["all"] + 1))
    monkeypatch.setattr(
        apply_mod, "stop_config", lambda *a, **k: stop_calls.__setitem__("config", stop_calls["config"] + 1)
    )

    assert cli.main(["stop", "--all"]) == 2
    assert "root" in capsys.readouterr().err
    assert cli.main(["stop", "--config", "demo"]) == 2
    assert "root" in capsys.readouterr().err
    assert stop_calls == {"all": 0, "config": 0}


def test_apply_module_only_binds_without_launch_or_registry(runtime_dir, inventory, monkeypatch):
    import os

    cfg = _config()
    binds = []

    def _bind(pci, dry_run=False, non_interactive=True):
        binds.append(list(pci))
        return BindResult(returncode=0, bound_pci=list(pci))

    monkeypatch.setattr(binding, "bind_drives", _bind)
    monkeypatch.setattr(launcher, "launch_domain", lambda **kw: pytest.fail("must not launch"))
    monkeypatch.setattr(apply_mod.mps, "start", lambda **kw: pytest.fail("must not start MPS"))

    res = apply_mod.apply_module_only(cfg, inventory)

    assert res.ok, res.errors
    assert binds == [["0000:83:00.0"]]
    assert not os.path.exists(reg_mod.registry_path())


def test_apply_module_only_reports_incomplete_bind(runtime_dir, inventory, monkeypatch):
    monkeypatch.setattr(
        binding, "bind_drives", lambda pci, dry_run=False, non_interactive=True: BindResult(returncode=0)
    )

    res = apply_mod.apply_module_only(_config(), inventory)

    assert not res.ok
    assert any("binding incomplete" in e for e in res.errors)


def test_stop_module_only_unbinds_from_apply_module_only_state(runtime_dir, monkeypatch):
    unbinds = []
    monkeypatch.setattr(
        binding,
        "unbind_drives",
        lambda pci, dry_run=False: unbinds.append(list(pci)) or BindResult(returncode=0, released_pci=list(pci)),
    )
    monkeypatch.setattr(launcher, "stop_domain", lambda *a, **k: pytest.fail("must not stop domains"))

    monkeypatch.setattr(apply_mod, "_module_down_targets", lambda name, config=None, domains=None: ["0000:83:00.0"])
    res = apply_mod.stop_module_only("cfg1")

    assert res.ok, res.errors
    assert unbinds == [["0000:83:00.0"]]


@pytest.mark.parametrize("pid,alive,word", [(123, True, "running"), (None, False, "registered")])
def test_stop_module_only_refuses_registered_domain(runtime_dir, monkeypatch, pid, alive, word):
    from scadactl import registry as registry_mod
    from scadactl.models import ConfigEntry, Registry, RegistryDomain, RegistryDrive

    d = RegistryDomain(
        name="d1",
        config="cfg1",
        gpu_uuid="GPU-1",
        gpu_pci_bus_id="0000:81:00.0",
        host_cuda_visible_devices="0",
        socket="/var/run/scada/d1.sock",
        pid=pid,
        drives=[RegistryDrive(linux_device_before_bind="/dev/nvme2n1", serial="S1", pci_bus_id="0000:83:00.0")],
    )
    registry_mod.write_registry(
        Registry(active_configs=["cfg1"], configs=[ConfigEntry(name="cfg1", domains=["d1"])], domains=[d])
    )
    monkeypatch.setattr(binding, "unbind_drives", lambda *a, **k: pytest.fail("must not unbind"))
    monkeypatch.setattr(apply_mod.reconcile_mod, "_domain_alive", lambda d: alive)
    # Refused before the stored config is even read (it may not be stored at all).
    monkeypatch.setattr(
        apply_mod, "_module_down_targets", lambda name, config=None, domains=None: pytest.fail("resolved drives")
    )

    res = apply_mod.stop_module_only("cfg1")

    assert not res.ok
    assert any(word in e for e in res.errors)


def _register_other_config_using(pci):
    """Register config 'other' with a domain on drive ``pci`` (as if it were running)."""
    from scadactl.models import ConfigEntry, Registry, RegistryDomain, RegistryDrive

    d = RegistryDomain(
        name="o1",
        config="other",
        gpu_uuid="GPU-9999",
        gpu_pci_bus_id="0000:aa:00.0",
        host_cuda_visible_devices="3",
        socket="/var/run/scada/o1.sock",
        pid=4242,
        drives=[RegistryDrive(linux_device_before_bind="/dev/nvme9n1", serial="S999", pci_bus_id=pci)],
    )
    reg_mod.write_registry(
        Registry(active_configs=["other"], configs=[ConfigEntry(name="other", domains=["o1"])], domains=[d])
    )


def test_stop_module_only_refuses_a_drive_another_config_uses(runtime_dir, monkeypatch):
    # cfg1 has nothing registered, but its stored drive is the live drive of
    # config 'other': releasing it would pull it out from under a running server.
    _register_other_config_using("0000:83:00.0")
    monkeypatch.setattr(binding, "unbind_drives", lambda *a, **k: pytest.fail("must not unbind"))

    monkeypatch.setattr(apply_mod, "_module_down_targets", lambda name, config=None, domains=None: ["0000:83:00.0"])
    res = apply_mod.stop_module_only("cfg1")

    assert not res.ok
    assert any("drive 0000:83:00.0 is used by domain o1 of config 'other'" in e for e in res.errors)
    assert "nothing unbound" in res.errors


@pytest.mark.parametrize("dry_run", [False, True])
def test_apply_module_only_refuses_a_drive_another_config_uses(runtime_dir, inventory, monkeypatch, dry_run):
    _register_other_config_using("0000:83:00.0")
    monkeypatch.setattr(binding, "bind_drives", lambda *a, **k: pytest.fail("must not bind"))

    res = apply_mod.apply_module_only(_config(), inventory, dry_run=dry_run)

    assert not res.ok
    assert any("drive 0000:83:00.0 is used by domain o1 of config 'other'" in e for e in res.errors)
    assert "nothing bound" in res.errors


def test_apply_module_only_ignores_drives_of_unrelated_configs(runtime_dir, inventory, monkeypatch):
    _register_other_config_using("0000:99:00.0")
    monkeypatch.setattr(
        binding,
        "bind_drives",
        lambda pci, dry_run=False, non_interactive=True: BindResult(returncode=0, bound_pci=list(pci)),
    )

    assert apply_mod.apply_module_only(_config(), inventory).ok


def test_apply_module_only_reports_per_drive_state(runtime_dir, inventory, monkeypatch):
    monkeypatch.setattr(
        binding,
        "bind_drives",
        lambda pci, dry_run=False, non_interactive=True: BindResult(
            returncode=0, bound_pci=list(pci), unvme_by_pci={p: "/dev/unvme0" for p in pci}
        ),
    )
    res = apply_mod.apply_module_only(_config(), inventory)
    assert any("0000:83:00.0: bound to unvme (/dev/unvme0)" in a for a in res.actions)

    for d in inventory.drives:
        d.driver = "unvme"
    res = apply_mod.apply_module_only(_config(), inventory)
    assert any("0000:83:00.0: already bound to unvme" in a for a in res.actions)
    assert any("already bound to unvme; nothing to do" in a for a in res.actions)


# --------------------------------------------------------------------------- #
# apply --domains
# --------------------------------------------------------------------------- #
def _sel(cfg: Config, names=None) -> config_mod.DomainSelection:
    return config_mod.DomainSelection.of(cfg, names)


def _names(reg):
    return [d.name for d in reg.domains]


def test_apply_one_domain_records_only_that_domain(runtime_dir, inventory, make_config, host):
    res = apply_mod.apply_config(_sel(make_config(), ["d1"]), inventory)

    assert res.ok, res.errors
    assert host.launched == ["d1"] and host.bound == [["0000:84:00.0"]]
    reg = reg_mod.read_registry()
    assert _names(reg) == ["d1"]
    assert reg.active_configs == ["cfg"]
    assert reg.configs[0].domains == ["d1"]
    assert reg.configs[0].domain_groups == {"pair": ["d1"]}


def test_apply_the_rest_after_a_partial_apply(runtime_dir, inventory, make_config, host):
    assert apply_mod.apply_config(_sel(make_config(), ["d1"]), inventory).ok

    res = apply_mod.apply_config(make_config(), inventory)

    assert res.ok, res.errors
    assert host.launched == ["d1", "d0"]  # d1 already running: left alone
    assert host.bound == [["0000:84:00.0"], ["0000:83:00.0"]]
    reg = reg_mod.read_registry()
    assert _names(reg) == ["d0", "d1"]
    assert reg.configs[0].domains == ["d0", "d1"]
    assert reg.configs[0].domain_groups == {"pair": ["d0", "d1"]}


def test_listing_every_domain_is_the_same_as_no_domain(runtime_dir, inventory, make_config, host):
    outcomes = []
    for domains in (None, ["d1", "d0"]):
        reg_mod.write_registry(reg_mod.Registry())
        host.install()
        res = apply_mod.apply_config(_sel(make_config(), domains), inventory)
        outcomes.append((res.ok, res.actions, host.bound, host.launched, res.registry.to_dict()))
    assert outcomes[0] == outcomes[1]


def test_a_domain_added_to_the_file_of_an_active_config_is_built(runtime_dir, inventory, make_config, host):
    assert apply_mod.apply_config(_sel(make_config(2), ["d0"]), inventory).ok

    res = apply_mod.apply_config(_sel(make_config(3), ["d2"]), inventory)

    assert res.ok, res.errors
    assert host.launched == ["d0", "d2"]
    assert _names(reg_mod.read_registry()) == ["d0", "d2"]


def test_a_changed_running_domain_is_refused_even_unselected(runtime_dir, inventory, make_config, host):
    assert apply_mod.apply_config(make_config(), inventory).ok
    edited = make_config()
    edited.domains[1].server_env = {"SCADA_NUM_QUEUE_PAIRS": "16"}

    res = apply_mod.apply_config(_sel(edited, ["d0"]), inventory)

    assert not res.ok
    assert any("different definition for domain d1" in e for e in res.errors)
    assert host.launched == ["d0", "d1"]


def test_a_domain_that_is_not_running_may_change(runtime_dir, inventory, make_config, host):
    assert apply_mod.apply_config(_sel(make_config(), ["d0"]), inventory).ok
    edited = make_config()
    edited.domains[1].server_env = {"SCADA_NUM_QUEUE_PAIRS": "16"}

    res = apply_mod.apply_config(_sel(edited, ["d1"]), inventory)

    assert res.ok, res.errors
    assert host.launched == ["d0", "d1"]
    assert reg_mod.read_registry().domains[1].server_env == {"SCADA_NUM_QUEUE_PAIRS": "16"}


def test_a_domain_added_on_a_running_siblings_gpu_is_refused(runtime_dir, inventory, make_config, host):
    cfg = make_config()
    cfg.domains[0].gpu_pci_bus_id = ""  # d0 names its GPU by UUID only
    assert apply_mod.apply_config(cfg, inventory).ok
    cfg.domains.append(Domain("d2", "", "0000:81:00.0", drives=[DriveRef(serial="S333", pci_bus_id="0000:c3:00.0")]))

    res = apply_mod.apply_config(_sel(cfg, ["d2"]), inventory)

    assert res.errors == ["domains d0 and d2 both use GPU GPU-1111; a device belongs to one domain"]
    assert host.launched == ["d0", "d1"]


def test_a_noop_apply_of_some_domains_speaks_for_those_only(runtime_dir, inventory, make_config, host):
    assert apply_mod.apply_config(make_config(), inventory).ok

    some = apply_mod.apply_config(_sel(make_config(), ["d0"]), inventory)
    every = apply_mod.apply_config(_sel(make_config(), ["d1", "d0"]), inventory)

    assert "domain(s) d0 of config cfg already running; nothing to do" in some.actions
    assert "config cfg already reconciled; 2 domain(s) running, nothing to do" in every.actions


def test_a_group_change_of_running_domains_is_refused(runtime_dir, inventory, make_config, host):
    # d0 runs as "pair"; the file moves "pair" to d1 and names d0 "solo0". Publishing that
    # with d1 would silently point clients of "pair" at another domain.
    assert apply_mod.apply_config(_sel(make_config(), ["d0"]), inventory).ok
    edited = make_config()
    edited.domain_groups = {"pair": ["d1"], "solo0": ["d0"]}

    res = apply_mod.apply_config(_sel(edited, ["d1"]), inventory)

    assert any("active with different domain groups for its running domains" in e for e in res.errors)
    assert host.launched == ["d0"]
    assert reg_mod.read_registry().configs[0].domain_groups == {"pair": ["d0"]}


def test_a_group_change_is_refused_even_when_nothing_else_changed(runtime_dir, inventory, make_config, host):
    # Without the check this apply would be a no-op that silently ignores the edit.
    assert apply_mod.apply_config(make_config(), inventory).ok
    edited = make_config()
    edited.domain_groups = {"pair": ["d1"]}

    res = apply_mod.apply_config(edited, inventory)

    assert not res.ok
    assert any("different domain groups" in e for e in res.errors)


def test_validation_and_policy_cover_only_the_selected_domains(runtime_dir, inventory, make_config, host):
    cfg = make_config()
    cfg.domains[0].drives = [DriveRef(serial="S-GONE", pci_bus_id="")]  # d0's drive left the host
    inventory.gpus[0].blocked, inventory.gpus[0].block_reason = True, "reserved"  # and its GPU is blocked

    assert apply_mod.apply_config(_sel(cfg, ["d1"]), inventory).ok
    refused = apply_mod.apply_config(_sel(cfg, ["d0"]), inventory)
    assert any("unknown drive serial S-GONE" in e for e in refused.errors)


def test_rules_across_domains_still_cover_the_whole_config(runtime_dir, inventory, make_config, host):
    cfg = make_config()
    cfg.domains[0].drives = list(cfg.domains[1].drives)  # d0 and d1 share a drive

    res = apply_mod.apply_config(_sel(cfg, ["d1"]), inventory)

    assert any("owned by multiple domains" in e for e in res.errors)
    assert host.launched == []


def test_apply_module_only_binds_only_the_selected_domains(runtime_dir, inventory, make_config, host):
    res = apply_mod.apply_module_only(_sel(make_config(), ["d1"]), inventory)

    assert res.ok, res.errors
    assert host.bound == [["0000:84:00.0"]]
    assert reg_mod.read_registry().domains == []


def test_apply_module_only_refuses_a_drive_a_running_sibling_uses(runtime_dir, inventory, make_config, host):
    # The file was edited after apply: d1 (running) moved to S333, and d0 now lists d1's drive.
    assert apply_mod.apply_config(_sel(make_config(), ["d1"]), inventory).ok
    edited = make_config()
    edited.domains[0].drives = [DriveRef(serial="S222", pci_bus_id="0000:84:00.0")]
    edited.domains[1].drives = [DriveRef(serial="S333", pci_bus_id="0000:c3:00.0")]

    res = apply_mod.apply_module_only(_sel(edited, ["d0"]), inventory)

    assert any("drive 0000:84:00.0 is used by domain d1 of config 'cfg'" in e for e in res.errors)
    assert host.bound == [["0000:84:00.0"]]  # only the earlier apply of d1


def test_a_group_with_no_running_member_is_unknown_after_a_partial_apply(runtime_dir, inventory, make_config, host):
    cfg = make_config()
    cfg.domain_groups["solo0"] = ["d0"]

    assert apply_mod.apply_config(_sel(cfg, ["d1"]), inventory).ok

    reg = reg_mod.read_registry()
    assert reg.configs[0].domain_groups == {"pair": ["d1"]}
    with pytest.raises(KeyError):
        client_mod.resolve_selection(reg, "solo0")


def test_cli_apply_dry_run_commands_cover_only_the_selected_domains(
    runtime_dir, tmp_path, capsys, monkeypatch, inventory, make_config
):
    monkeypatch.setattr(cli, "_load_inventory_best_effort", lambda: inventory)
    path = tmp_path / "cfg.yaml"
    config_mod.save_config(make_config(), str(path))

    rc = cli.main(["apply", "-f", str(path), "--dry-run", "--commands", "--domains", "d1"])

    out = capsys.readouterr().out
    assert rc == 0, out
    launches = [line for line in out.splitlines() if "manage-scada-domains launch" in line]
    assert len(launches) == 1 and "/d1" in launches[0]
    assert "d1: build" in out and "d0:" not in out
