# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stop paths: partial-teardown accounting for stop_config / stop_all.

Covers the fix for silently purging a still-running domain from the registry
when its stop (or drive release) fails: a domain is dropped from the registry
only once it is fully torn down (process stopped AND drives released), any
failure is recorded in ``ApplyResult.errors`` so ``cmd_stop``'s exit code goes
non-zero, and the host-global teardown in ``stop_all`` only runs once every
domain has stopped cleanly. Also ``stop --domains`` and ``stop -f FILE``.
"""

from __future__ import annotations

import contextlib
import stat
from types import SimpleNamespace

import pytest

from scadactl import apply as apply_mod
from scadactl import cli
from scadactl import client as client_mod
from scadactl import config as config_mod
from scadactl import registry as registry_mod
from scadactl.backend import binding, launcher, mps
from scadactl.backend.binding import BindResult
from scadactl.backend.launcher import LaunchResult
from scadactl.backend.mps import MpsResult
from scadactl.models import Config, ConfigEntry, Registry, RegistryDomain, RegistryDrive


def _domain(name, config, pci="0000:83:00.0", gpu="GPU-1111"):
    return RegistryDomain(
        name=name,
        config=config,
        gpu_uuid=gpu,
        gpu_pci_bus_id="0000:81:00.0",
        host_cuda_visible_devices="0",
        socket=f"/var/run/scada/{name}.sock",
        drives=[
            RegistryDrive(
                linux_device_before_bind="/dev/nvme2n1",
                serial="S1",
                pci_bus_id=pci,
            )
        ],
    )


def _seed(domains, active_configs, configs):
    """Publish a starting registry so stop_config/stop_all have state to read."""
    reg = Registry(active_configs=active_configs, configs=configs, domains=domains)
    registry_mod.write_registry(reg)
    return reg


def _recording_stop(results):
    """``results``: ``{(config, domain): LaunchResult}`` for the failing cases."""
    calls = []

    def _fake(config, domain, dry_run=False):
        calls.append((config, domain))
        return results.get((config, domain), LaunchResult(returncode=0))

    return _fake, calls


def _recording_unbind_drives(ok=True):
    calls = []

    def _fake(pci_addresses, dry_run=False):
        calls.append(list(pci_addresses))
        if ok:
            return BindResult(returncode=0, released_pci=list(pci_addresses))
        return BindResult(returncode=1, stderr="unbind boom")

    return _fake, calls


def _recording_unbind_all(ok=True):
    calls = []

    def _fake(on_unvme=(), dry_run=False):
        calls.append(True)
        if ok:
            return BindResult(returncode=0, released_pci=list(on_unvme))
        return BindResult(returncode=1, stderr="module unload boom")

    return _fake, calls


def _recording_mps_stop(ok=True):
    calls = []

    def _fake(dry_run=False):
        calls.append(True)
        return MpsResult(returncode=0 if ok else 1, stderr="" if ok else "mps boom")

    return _fake, calls


# --------------------------------------------------------------------------- #
# stop_config
# --------------------------------------------------------------------------- #
def test_stop_config_all_succeed(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])

    stop_fake, stop_calls = _recording_stop({})
    monkeypatch.setattr(launcher, "stop_domain", stop_fake)
    unbind_fake, unbind_calls = _recording_unbind_drives(ok=True)
    monkeypatch.setattr(binding, "unbind_drives", unbind_fake)

    res = apply_mod.stop_config("cfg1", dry_run=False)

    assert res.ok
    assert any("stopped 1 of 1" in a for a in res.actions)
    reg = registry_mod.read_registry()
    assert reg.domains == []
    assert reg.configs == []
    assert reg.active_configs == []


def test_stop_config_removes_stale_managed_profiler_socket(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1")
    d1.profiler_socket = "/var/run/scada/d1.profiler.sock"
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])
    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(binding, "unbind_drives", _recording_unbind_drives()[0])
    monkeypatch.setattr(apply_mod.os, "lstat", lambda path: SimpleNamespace(st_mode=stat.S_IFSOCK))
    removed = []
    monkeypatch.setattr(apply_mod.os, "unlink", lambda path: removed.append(path))

    res = apply_mod.stop_config("cfg1", dry_run=False)

    assert res.ok
    assert removed == [d1.profiler_socket]
    assert any("removed stale profiler socket" in action for action in res.actions)


def test_stop_config_stops_mps_when_it_was_the_last_mps_config(runtime_dir, monkeypatch):
    # cfg1 (MPS) + cfg2 (no MPS): stopping cfg1 individually must stop the daemon
    # -- no remaining config needs it, and a later `stop --all` never would.
    d1 = _domain("d1", "cfg1")
    d2 = _domain("d2", "cfg2", pci="0000:84:00.0")
    _seed(
        [d1, d2],
        ["cfg1", "cfg2"],
        [ConfigEntry(name="cfg1", domains=["d1"], mps_enabled=True), ConfigEntry(name="cfg2", domains=["d2"])],
    )
    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(binding, "unbind_drives", _recording_unbind_drives(ok=True)[0])
    mps_stop_fake, mps_stop_calls = _recording_mps_stop(ok=True)
    monkeypatch.setattr(mps, "stop", mps_stop_fake)

    res = apply_mod.stop_config("cfg1", dry_run=False)

    assert res.ok
    assert mps_stop_calls == [True]
    assert any("stop MPS" in a for a in res.actions)


def test_stop_config_tears_down_in_reverse_of_apply(runtime_dir, monkeypatch):
    # apply: drives -> MPS -> servers; stop: servers -> MPS -> drives (the same
    # order rollback uses), with the drive release being the --module-only step.
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"], mps_enabled=True)])
    order = []
    monkeypatch.setattr(launcher, "stop_domain", lambda c, d, dry_run=False: order.append("server") or LaunchResult(0))
    monkeypatch.setattr(mps, "stop", lambda dry_run=False: order.append("mps") or MpsResult(0))
    monkeypatch.setattr(
        binding,
        "unbind_drives",
        lambda p, dry_run=False: order.append("drives") or BindResult(0, released_pci=list(p)),
    )

    assert apply_mod.stop_config("cfg1", dry_run=False).ok
    assert order == ["server", "mps", "drives"]


def test_stop_config_tracks_only_the_domain_whose_drive_was_not_released(runtime_dir, monkeypatch):
    # One release call covers the whole config; released_pci says exactly which
    # drives came back, so only the domain owning the stuck drive stays tracked.
    d1 = _domain("d1", "cfg1")
    d2 = _domain("d2", "cfg1", pci="0000:84:00.0")
    _seed([d1, d2], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1", "d2"])])
    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    unbind_calls = []
    monkeypatch.setattr(
        binding,
        "unbind_drives",
        lambda p, dry_run=False: unbind_calls.append(list(p)) or BindResult(0, released_pci=["0000:83:00.0"]),
    )

    res = apply_mod.stop_config("cfg1", dry_run=False)

    assert not res.ok
    assert unbind_calls == [["0000:83:00.0", "0000:84:00.0"]]
    assert any("still off nvme: 0000:84:00.0" in e for e in res.errors)
    assert [d.name for d in registry_mod.read_registry().domains] == ["d2"]


def test_stop_config_keeps_mps_when_another_mps_config_remains(runtime_dir, monkeypatch):
    # cfg1 (MPS) + cfg2 (MPS): stopping cfg1 must NOT stop the daemon; cfg2 relies on it.
    d1 = _domain("d1", "cfg1")
    d2 = _domain("d2", "cfg2", pci="0000:84:00.0")
    _seed(
        [d1, d2],
        ["cfg1", "cfg2"],
        [
            ConfigEntry(name="cfg1", domains=["d1"], mps_enabled=True),
            ConfigEntry(name="cfg2", domains=["d2"], mps_enabled=True),
        ],
    )
    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(binding, "unbind_drives", _recording_unbind_drives(ok=True)[0])
    mps_stop_fake, mps_stop_calls = _recording_mps_stop(ok=True)
    monkeypatch.setattr(mps, "stop", mps_stop_fake)

    res = apply_mod.stop_config("cfg1", dry_run=False)

    assert res.ok
    assert mps_stop_calls == []  # cfg2 still needs MPS


def test_stop_config_stop_domain_fails_keeps_it_tracked(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1", pci="0000:83:00.0")
    d2 = _domain("d2", "cfg1", pci="0000:84:00.0")
    _seed([d1, d2], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1", "d2"])])

    stop_fake, stop_calls = _recording_stop({("cfg1", "d2"): LaunchResult(returncode=1, stderr="stuck")})
    monkeypatch.setattr(launcher, "stop_domain", stop_fake)
    unbind_fake, unbind_calls = _recording_unbind_drives(ok=True)
    monkeypatch.setattr(binding, "unbind_drives", unbind_fake)

    res = apply_mod.stop_config("cfg1", dry_run=False)

    assert not res.ok
    assert any("stop failed" in e for e in res.errors)
    assert any("still tracked" in a for a in res.actions)

    reg = registry_mod.read_registry()
    names = {d.name for d in reg.domains}
    assert names == {"d2"}
    assert "d1" not in names


def test_stop_config_unbind_fails_keeps_it_tracked(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])

    stop_fake, stop_calls = _recording_stop({})
    monkeypatch.setattr(launcher, "stop_domain", stop_fake)
    unbind_fake, unbind_calls = _recording_unbind_drives(ok=False)
    monkeypatch.setattr(binding, "unbind_drives", unbind_fake)

    res = apply_mod.stop_config("cfg1", dry_run=False)

    assert not res.ok
    assert any("drive release failed" in e for e in res.errors)

    reg = registry_mod.read_registry()
    assert {d.name for d in reg.domains} == {"d1"}


def test_stop_config_unbind_exit0_but_drive_not_released_keeps_it_tracked(runtime_dir, monkeypatch):
    # Mirror of the bind side's BOUND check: a zero exit is not enough, every drive
    # must be confirmed back on nvme or the domain stays tracked for a retry.
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])

    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(binding, "unbind_drives", lambda pci, dry_run=False: BindResult(returncode=0))

    res = apply_mod.stop_config("cfg1", dry_run=False)

    assert not res.ok
    assert any("drive release incomplete" in e and "0000:83:00.0" in e for e in res.errors)
    assert any("still tracked" in a and "d1" in a for a in res.actions)
    assert {d.name for d in registry_mod.read_registry().domains} == {"d1"}


def test_stop_config_last_drive_released_but_module_left_loaded_is_reported(runtime_dir, monkeypatch):
    # The script ignores a failed rmmod after the last drive: report it, but the
    # domain is torn down and still leaves the registry.
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])
    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(
        binding,
        "unbind_drives",
        lambda p, dry_run=False: BindResult(0, released_pci=list(p), loaded_modules=["unvme_pci", "unvme"]),
    )

    res = apply_mod.stop_config("cfg1", dry_run=False)

    assert not res.ok
    assert any("module unload incomplete: unvme_pci, unvme still loaded" in e for e in res.errors)
    assert any("stop --module-only --all" in e for e in res.errors)
    assert registry_mod.read_registry().domains == []


def _held(monkeypatch, pids, pci="0000:83:00.0"):
    """Report ``pci`` on /dev/unvme0, held by ``pids`` (None: use unknown)."""
    monkeypatch.setattr(binding, "drive_holders", lambda p: {pci: ("/dev/unvme0", pids)} if pci in p else {})
    monkeypatch.setattr(binding, "process_name", lambda pid: "qa-server")


@pytest.mark.parametrize(
    "pids, message",
    [([4242], "is held by pid 4242 (qa-server)"), (None, "may be in use (cannot determine")],
)
def test_stop_config_refuses_to_release_a_held_drive(runtime_dir, monkeypatch, pids, message):
    # Its own server is stopped, so a remaining holder is someone else's process:
    # the unload script would detach the drive from under it.
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])
    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(binding, "unbind_drives", lambda *a, **k: pytest.fail("must not unbind a held drive"))
    _held(monkeypatch, pids)

    res = apply_mod.stop_config("cfg1", dry_run=False)

    assert not res.ok
    assert any(f"drive 0000:83:00.0 (/dev/unvme0) {message}" in e and "--force" in e for e in res.errors)
    assert [d.name for d in registry_mod.read_registry().domains] == ["d1"]


def test_stop_config_force_releases_a_held_drive_with_a_warning(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])
    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    unbind_fake, unbind_calls = _recording_unbind_drives(ok=True)
    monkeypatch.setattr(binding, "unbind_drives", unbind_fake)
    _held(monkeypatch, [4242])

    res = apply_mod.stop_config("cfg1", dry_run=False, force=True)

    assert res.ok, res.errors
    assert unbind_calls == [["0000:83:00.0"]]
    assert any(a.startswith("warning: releasing drive 0000:83:00.0") and "(--force)" in a for a in res.actions)
    assert registry_mod.read_registry().domains == []


def test_stop_config_dry_run_leaves_its_drives_to_the_real_run(runtime_dir, monkeypatch):
    # A dry run does not stop the servers, which still hold their drives (the
    # server and a worker per client): the real run checks them once they are down.
    d1 = _domain("d1", "cfg1")
    d1.pid = 4242
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])
    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(binding, "unbind_drives", _recording_unbind_drives(ok=True)[0])
    _held(monkeypatch, [4242, 4343])

    assert apply_mod.stop_config("cfg1", dry_run=True).ok


def test_stop_all_dry_run_checks_only_unregistered_drives(runtime_dir, monkeypatch):
    # Registered drives are held by servers the dry run has not stopped; an
    # unregistered one (e.g. bound by `apply --module-only`) is checked now.
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])
    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(binding, "unvme_bound_pci", lambda: ["0000:83:00.0", "0000:84:00.0"])
    probed = []
    monkeypatch.setattr(
        binding, "drive_holders", lambda p: probed.extend(p) or {"0000:84:00.0": ("/dev/unvme1", [5151])}
    )
    monkeypatch.setattr(binding, "process_name", lambda pid: "qa-server")

    res = apply_mod.stop_all(dry_run=True)

    assert probed == ["0000:84:00.0"]
    assert not res.ok
    assert any("drive 0000:84:00.0 (/dev/unvme1) is held by pid 5151 (qa-server)" in e for e in res.errors)


def test_stop_all_refuses_a_held_drive_and_keeps_the_registry(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])
    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(binding, "unvme_bound_pci", lambda: ["0000:83:00.0"])
    monkeypatch.setattr(binding, "unbind_all", lambda *a, **k: pytest.fail("must not unbind a held drive"))
    _held(monkeypatch, [4242])

    res = apply_mod.stop_all(dry_run=False)

    assert not res.ok
    assert any("is held by pid 4242" in e for e in res.errors)
    assert any("registry retained" in a for a in res.actions)
    assert [d.name for d in registry_mod.read_registry().domains] == ["d1"]


@pytest.mark.parametrize("force", [False, True])
def test_stop_module_only_refuses_a_held_drive_unless_forced(runtime_dir, monkeypatch, force):
    unbinds = []
    monkeypatch.setattr(
        binding,
        "unbind_drives",
        lambda p, dry_run=False: unbinds.append(list(p)) or BindResult(0, released_pci=list(p)),
    )
    _held(monkeypatch, [4242])

    monkeypatch.setattr(apply_mod, "_module_down_targets", lambda name, config=None, domains=None: ["0000:83:00.0"])
    res = apply_mod.stop_module_only("cfg1", force=force)

    assert res.ok is force
    assert unbinds == ([["0000:83:00.0"]] if force else [])


def test_unprivileged_dry_run_notes_it_cannot_check_holders(runtime_dir, monkeypatch):
    monkeypatch.setattr(apply_mod.os, "geteuid", lambda: 1000)
    # As non-root fuser cannot see root's processes: what it reports is not trusted.
    _held(monkeypatch, [4242])

    monkeypatch.setattr(apply_mod, "_module_down_targets", lambda name, config=None, domains=None: ["0000:83:00.0"])
    res = apply_mod.stop_module_only("cfg1", dry_run=True)

    assert res.ok
    assert any("cannot check whether drive(s) 0000:83:00.0 are in use without root" in a for a in res.actions)


def test_stop_config_mps_failure_retains_config_then_retries(runtime_dir, monkeypatch):
    # A failed MPS teardown must NOT drop the owning config: the daemon would leak
    # and a rerun would see nothing to retry. Keep it tracked; a rerun (domain now
    # dead) skips the non-idempotent stop, re-reaches MPS, and retries.
    from scadactl import reconcile as reconcile_mod

    d1 = _domain("d1", "cfg1")
    d1.pid = 4242
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"], mps_enabled=True)])

    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(binding, "unbind_drives", _recording_unbind_drives(ok=True)[0])
    monkeypatch.setattr(reconcile_mod, "_domain_alive", lambda d: True)  # first run: alive
    mps_fail, mps_fail_calls = _recording_mps_stop(ok=False)
    monkeypatch.setattr(mps, "stop", mps_fail)

    res = apply_mod.stop_config("cfg1", dry_run=False)

    assert not res.ok
    assert any("MPS stop failed" in e for e in res.errors)
    assert mps_fail_calls == [True]
    reg = registry_mod.read_registry()
    assert {d.name for d in reg.domains} == {"d1"}  # config retained for retry
    assert reg.active_configs == ["cfg1"]

    # Rerun: the domain is now dead, so its stop is skipped (idempotent) and MPS
    # cleanup is retried -- this time successfully -- clearing the registry.
    monkeypatch.setattr(reconcile_mod, "_domain_alive", lambda d: False)
    stop_fake2, stop_calls2 = _recording_stop({})
    monkeypatch.setattr(launcher, "stop_domain", stop_fake2)
    mps_ok2, mps_ok2_calls = _recording_mps_stop(ok=True)
    monkeypatch.setattr(mps, "stop", mps_ok2)

    res2 = apply_mod.stop_config("cfg1", dry_run=False)

    assert res2.ok, res2.errors
    assert mps_ok2_calls == [True]  # MPS retried
    assert stop_calls2 == []  # already-dead domain not re-stopped
    reg2 = registry_mod.read_registry()
    assert reg2.domains == [] and reg2.configs == []


# --------------------------------------------------------------------------- #
# stop_all
# --------------------------------------------------------------------------- #
def test_stop_all_succeeds(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1")
    d2 = _domain("d2", "cfg2", pci="0000:84:00.0", gpu="GPU-2222")
    _seed(
        [d1, d2],
        ["cfg1", "cfg2"],
        [ConfigEntry(name="cfg1", domains=["d1"], mps_enabled=True), ConfigEntry(name="cfg2", domains=["d2"])],
    )

    stop_fake, stop_calls = _recording_stop({})
    monkeypatch.setattr(launcher, "stop_domain", stop_fake)
    unbind_all_fake, unbind_all_calls = _recording_unbind_all(ok=True)
    monkeypatch.setattr(binding, "unbind_all", unbind_all_fake)
    mps_stop_fake, mps_stop_calls = _recording_mps_stop(ok=True)
    monkeypatch.setattr(mps, "stop", mps_stop_fake)

    res = apply_mod.stop_all(dry_run=False)

    assert res.ok
    assert unbind_all_calls == [True]
    assert mps_stop_calls == [True]
    assert any("full unbind + module unload" in a for a in res.actions)
    assert any("stop MPS" in a for a in res.actions)

    reg = registry_mod.read_registry()
    assert reg.domains == []
    assert reg.active_configs == []


def test_stop_all_skips_mps_when_no_config_enabled_it(runtime_dir, monkeypatch):
    # A config that never requested MPS must not stop the host-global MPS daemon.
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])  # mps off

    stop_fake, _ = _recording_stop({})
    monkeypatch.setattr(launcher, "stop_domain", stop_fake)
    unbind_all_fake, unbind_all_calls = _recording_unbind_all(ok=True)
    monkeypatch.setattr(binding, "unbind_all", unbind_all_fake)
    mps_stop_fake, mps_stop_calls = _recording_mps_stop(ok=True)
    monkeypatch.setattr(mps, "stop", mps_stop_fake)

    res = apply_mod.stop_all(dry_run=False)

    assert res.ok
    assert unbind_all_calls == [True]  # module still unloaded
    assert mps_stop_calls == []  # but MPS is left alone
    assert not any("stop MPS" in a for a in res.actions)


def test_stop_all_domain_failure_skips_unload(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1")
    d2 = _domain("d2", "cfg2", pci="0000:84:00.0", gpu="GPU-2222")
    _seed(
        [d1, d2],
        ["cfg1", "cfg2"],
        [ConfigEntry(name="cfg1", domains=["d1"]), ConfigEntry(name="cfg2", domains=["d2"])],
    )

    stop_fake, stop_calls = _recording_stop({("cfg2", "d2"): LaunchResult(returncode=1, stderr="stuck")})
    monkeypatch.setattr(launcher, "stop_domain", stop_fake)
    unbind_all_fake, unbind_all_calls = _recording_unbind_all(ok=True)
    monkeypatch.setattr(binding, "unbind_all", unbind_all_fake)
    mps_stop_fake, mps_stop_calls = _recording_mps_stop(ok=True)
    monkeypatch.setattr(mps, "stop", mps_stop_fake)

    res = apply_mod.stop_all(dry_run=False)

    assert not res.ok
    assert any("still running" in e for e in res.errors)
    assert unbind_all_calls == []

    reg = registry_mod.read_registry()
    assert {d.name for d in reg.domains} == {"d1", "d2"}
    assert set(reg.active_configs) == {"cfg1", "cfg2"}


def test_stop_all_unload_fails_retains_registry(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])

    stop_fake, stop_calls = _recording_stop({})
    monkeypatch.setattr(launcher, "stop_domain", stop_fake)
    unbind_all_fake, unbind_all_calls = _recording_unbind_all(ok=False)
    monkeypatch.setattr(binding, "unbind_all", unbind_all_fake)
    mps_stop_fake, mps_stop_calls = _recording_mps_stop(ok=True)
    monkeypatch.setattr(mps, "stop", mps_stop_fake)

    res = apply_mod.stop_all(dry_run=False)

    assert not res.ok
    assert any("module unload failed" in e for e in res.errors)
    assert any("registry retained" in a for a in res.actions)

    reg = registry_mod.read_registry()
    assert {d.name for d in reg.domains} == {"d1"}


def test_stop_all_unload_exit0_but_module_still_loaded_retains_registry(runtime_dir, monkeypatch):
    # The unload script ignores rmmod failures, so exit 0 can leave the module
    # loaded; stop --all must not report a module unload that did not happen.
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])

    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(
        binding, "unbind_all", lambda pci=(), dry_run=False: BindResult(returncode=0, loaded_modules=["unvme"])
    )
    monkeypatch.setattr(mps, "stop", _recording_mps_stop()[0])

    res = apply_mod.stop_all(dry_run=False)

    assert not res.ok
    assert any("module unload incomplete: unvme still loaded" in e for e in res.errors)
    assert any("registry retained" in a for a in res.actions)
    assert {d.name for d in registry_mod.read_registry().domains} == {"d1"}


def test_stop_all_tears_down_in_reverse_of_apply(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"], mps_enabled=True)])
    order = []
    monkeypatch.setattr(launcher, "stop_domain", lambda c, d, dry_run=False: order.append("server") or LaunchResult(0))
    monkeypatch.setattr(mps, "stop", lambda dry_run=False: order.append("mps") or MpsResult(0))
    monkeypatch.setattr(
        binding,
        "unbind_all",
        lambda pci=(), dry_run=False: order.append("drives") or BindResult(0, released_pci=list(pci)),
    )

    assert apply_mod.stop_all(dry_run=False).ok
    assert order == ["server", "mps", "drives"]


@pytest.mark.parametrize("released, ok", [(["0000:83:00.0", "0000:99:00.0"], True), (["0000:83:00.0"], False)])
def test_stop_all_returns_every_drive_on_unvme_to_nvme(runtime_dir, monkeypatch, released, ok):
    # 0000:99:00.0 is on unvme but absent from the unload script's bookkeeping
    # (e.g. adopted). stop --all must release it by PCI and confirm it is back on
    # nvme; if it is not, the registry is kept for a retry instead of cleared.
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])
    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(binding, "unvme_bound_pci", lambda: ["0000:83:00.0", "0000:99:00.0"])
    calls = []
    monkeypatch.setattr(
        binding,
        "unbind_all",
        lambda on_unvme=(), dry_run=False: calls.append(list(on_unvme)) or BindResult(0, released_pci=released),
    )

    res = apply_mod.stop_all(dry_run=False)

    assert calls == [["0000:83:00.0", "0000:99:00.0"]]
    assert res.ok is ok
    if ok:
        assert registry_mod.read_registry().domains == []
    else:
        assert any("still off nvme: 0000:99:00.0" in e for e in res.errors)
        assert any("registry retained" in a for a in res.actions)
        assert [d.name for d in registry_mod.read_registry().domains] == ["d1"]


@pytest.mark.parametrize("released, ok", [(["0000:83:00.0"], True), ([], False)])
def test_stop_all_retry_still_releases_a_registered_driverless_drive(runtime_dir, monkeypatch, released, ok):
    # An earlier stop --all left the (adopted, unrecorded) drive driverless: off
    # unvme, not back on nvme. The retry must still release and verify it from the
    # registry, not report success and forget it.
    d1 = _domain("d1", "cfg1")
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])
    monkeypatch.setattr(apply_mod.reconcile_mod, "_domain_alive", lambda d: False)
    monkeypatch.setattr(launcher, "stop_domain", lambda *a, **k: pytest.fail("server is already gone"))
    monkeypatch.setattr(binding, "unvme_bound_pci", lambda: [])  # nothing on unvme any more
    calls = []
    monkeypatch.setattr(
        binding,
        "unbind_all",
        lambda pci=(), dry_run=False: calls.append(list(pci)) or BindResult(0, released_pci=released),
    )
    d1.pid = 4242
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])

    res = apply_mod.stop_all(dry_run=False)

    assert calls == [["0000:83:00.0"]]
    assert res.ok is ok
    if ok:
        assert registry_mod.read_registry().domains == []
    else:
        assert any("still off nvme: 0000:83:00.0" in e for e in res.errors)
        assert [d.name for d in registry_mod.read_registry().domains] == ["d1"]


@pytest.mark.parametrize(
    "on_unvme, modules, released",
    [(["0000:83:00.0"], ["unvme"], True), ([], ["unvme"], True), ([], [], False)],
)
def test_stop_all_with_nothing_registered_still_releases_unvme(runtime_dir, monkeypatch, on_unvme, modules, released):
    # `stop --all` is a superset of `stop --module-only --all`: drives an
    # `apply --module-only` bound (nothing registered) are released and the module
    # unloaded; with no UNVMe runtime on the host it runs no script at all.
    monkeypatch.setattr(binding, "unvme_bound_pci", lambda: on_unvme)
    monkeypatch.setattr(binding, "loaded_unvme_modules", lambda: modules)
    calls = []
    monkeypatch.setattr(
        binding,
        "unbind_all",
        lambda pci=(), dry_run=False: calls.append(list(pci)) or BindResult(0, released_pci=list(pci)),
    )

    res = apply_mod.stop_all(dry_run=False)

    assert res.ok, res.errors
    assert calls == ([on_unvme] if released else [])
    if not released:
        assert any("no unvme drives, modules or unload script; nothing to unbind" in a for a in res.actions)


@pytest.mark.parametrize("module_only", [False, True])
@pytest.mark.parametrize("restored", [True, False])
def test_stop_all_runs_the_unload_script_to_retry_its_own_bookkeeping(runtime_dir, monkeypatch, module_only, restored):
    # A failed release left a drive driverless with nothing registered, bound or
    # loaded: the unload script still runs to retry the drives it has recorded.
    monkeypatch.setattr(binding, "unload_script_installed", lambda: True)
    calls = []

    def _unbind_all(pci=(), dry_run=False):
        calls.append(list(pci))
        return BindResult(0) if restored else BindResult(1, stderr="One or more devices did not return")

    monkeypatch.setattr(binding, "unbind_all", _unbind_all)

    res = apply_mod.stop_module_only(None) if module_only else apply_mod.stop_all()

    assert calls == [[]]  # the no-argument form only: no drive is named
    assert res.ok is restored
    if not restored:
        assert any("One or more devices did not return" in e for e in res.errors)


def test_stop_all_lender_only_runs_no_unvme_teardown(runtime_dir, monkeypatch):
    d1 = _domain("d1", "cfg1")
    d1.storage_backend = "lender"
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])
    monkeypatch.setattr(launcher, "stop_domain", lambda *a, **k: LaunchResult(0))
    monkeypatch.setattr(binding, "unbind_all", lambda *a, **k: pytest.fail("no UNVMe on this host"))

    res = apply_mod.stop_all(dry_run=False)

    assert res.ok, res.errors
    assert registry_mod.read_registry().domains == []


def test_stop_module_only_all_releases_unrecorded_drives_too(runtime_dir, monkeypatch):
    monkeypatch.setattr(binding, "unvme_bound_pci", lambda: ["0000:99:00.0"])
    calls = []
    monkeypatch.setattr(
        binding,
        "unbind_all",
        lambda on_unvme=(), dry_run=False: calls.append(list(on_unvme)) or BindResult(0, released_pci=list(on_unvme)),
    )

    res = apply_mod.stop_module_only(None)

    assert res.ok, res.errors
    assert calls == [["0000:99:00.0"]]
    assert any("drive 0000:99:00.0: released to nvme" in a for a in res.actions)


def test_stop_all_mps_failure_retains_registry_then_retries(runtime_dir, monkeypatch):
    # stop_all must also keep the registry when MPS stop fails (not just on module
    # unload failure), so a rerun retries the MPS cleanup.
    from scadactl import reconcile as reconcile_mod

    d1 = _domain("d1", "cfg1")
    d1.pid = 4242
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"], mps_enabled=True)])

    monkeypatch.setattr(launcher, "stop_domain", _recording_stop({})[0])
    monkeypatch.setattr(binding, "unbind_all", _recording_unbind_all(ok=True)[0])
    monkeypatch.setattr(reconcile_mod, "_domain_alive", lambda d: True)
    mps_fail, mps_fail_calls = _recording_mps_stop(ok=False)
    monkeypatch.setattr(mps, "stop", mps_fail)

    res = apply_mod.stop_all(dry_run=False)

    assert not res.ok
    assert any("MPS stop failed" in e for e in res.errors)
    assert any("registry retained (MPS stop failed)" in a for a in res.actions)
    reg = registry_mod.read_registry()
    assert {d.name for d in reg.domains} == {"d1"}  # retained for retry

    # Rerun: domain now dead -> re-reaches host-global teardown, MPS retried OK.
    monkeypatch.setattr(reconcile_mod, "_domain_alive", lambda d: False)
    stop_fake2, stop_calls2 = _recording_stop({})
    monkeypatch.setattr(launcher, "stop_domain", stop_fake2)
    monkeypatch.setattr(binding, "unbind_all", _recording_unbind_all(ok=True)[0])
    mps_ok2, mps_ok2_calls = _recording_mps_stop(ok=True)
    monkeypatch.setattr(mps, "stop", mps_ok2)

    res2 = apply_mod.stop_all(dry_run=False)

    assert res2.ok, res2.errors
    assert mps_ok2_calls == [True]
    assert stop_calls2 == []
    reg2 = registry_mod.read_registry()
    assert reg2.domains == []


def test_stop_holds_host_lock_but_dry_run_does_not(runtime_dir, monkeypatch):
    # stop runs under the same operation-wide host lock as apply, so a teardown
    # cannot interleave with a concurrent apply's mutations. Dry-run takes none.
    import contextlib

    registry_mod.write_registry(
        Registry(
            active_configs=["cfg"],
            configs=[ConfigEntry(name="cfg", domains=["d1"])],
            domains=[_domain("d1", "cfg")],
        )
    )
    calls: list = []

    @contextlib.contextmanager
    def _recording_lock():
        calls.append("enter")
        try:
            yield
        finally:
            calls.append("exit")

    monkeypatch.setattr(registry_mod, "host_lock", _recording_lock)
    monkeypatch.setattr(launcher, "stop_domain", lambda c, d, dry_run=False: LaunchResult(returncode=0))
    monkeypatch.setattr(
        binding, "unbind_drives", lambda p, dry_run=False: BindResult(returncode=0, released_pci=list(p))
    )

    apply_mod.stop_config("cfg", dry_run=False)
    assert calls == ["enter", "exit"]

    calls.clear()
    apply_mod.stop_config("cfg", dry_run=True)
    assert calls == []


# --------------------------------------------------------------------------- #
# connected clients / --force
# --------------------------------------------------------------------------- #
def _busy_setup(monkeypatch, clients, pid=4242):
    d1 = _domain("d1", "cfg1")
    d1.pid = pid
    _seed([d1], ["cfg1"], [ConfigEntry(name="cfg1", domains=["d1"])])
    monkeypatch.setattr(apply_mod.reconcile_mod, "_domain_alive", lambda d: True)
    monkeypatch.setattr(launcher, "connected_clients", lambda sock: clients)
    stop_fake, stop_calls = _recording_stop({})
    monkeypatch.setattr(launcher, "stop_domain", stop_fake)
    monkeypatch.setattr(binding, "unbind_drives", _recording_unbind_drives()[0])
    monkeypatch.setattr(binding, "unbind_all", _recording_unbind_all()[0])
    monkeypatch.setattr(mps, "stop", _recording_mps_stop()[0])
    return stop_calls


@pytest.mark.parametrize(
    "clients, pid, message",
    [(2, 4242, "2 client(s) connected"), (None, 4242, "cannot determine"), (2, None, "2 client(s) connected")],
)
def test_stop_config_refused_with_clients(runtime_dir, monkeypatch, clients, pid, message):
    stop_calls = _busy_setup(monkeypatch, clients, pid)

    res = apply_mod.stop_config("cfg1")

    assert not res.ok
    assert stop_calls == []
    assert any(message in e for e in res.errors)
    assert [d.name for d in registry_mod.read_registry().domains] == ["d1"]


def test_stop_config_force_with_clients(runtime_dir, monkeypatch):
    stop_calls = _busy_setup(monkeypatch, 2)

    res = apply_mod.stop_config("cfg1", force=True)

    assert res.ok
    assert stop_calls == [("cfg1", "d1")]


def test_stop_all_refused_with_clients_then_forced(runtime_dir, monkeypatch):
    stop_calls = _busy_setup(monkeypatch, 1)

    assert not apply_mod.stop_all().ok
    assert stop_calls == []

    assert apply_mod.stop_all(force=True).ok
    assert stop_calls == [("cfg1", "d1")]


# --------------------------------------------------------------------------- #
# stop --domains
# --------------------------------------------------------------------------- #
def _names(reg):
    return [d.name for d in reg.domains]


def _write(tmp_path, cfg: Config) -> str:
    path = tmp_path / "cfg.yaml"
    config_mod.save_config(cfg, str(path))
    return str(path)


def test_stop_one_domain_keeps_the_config_and_mps(runtime_dir, make_config, seed_running, host):
    seed_running(make_config(), mps_enabled=True)

    res = apply_mod.stop_config("cfg", domains=["d0"])

    assert res.ok, res.errors
    assert host.stopped == ["d0"] and host.released == [["0000:83:00.0"]]
    assert host.mps_stops == 0  # d1 still runs on MPS
    reg = registry_mod.read_registry()
    assert _names(reg) == ["d1"]
    assert reg.active_configs == ["cfg"]
    assert reg.configs[0].domains == ["d1"] and reg.configs[0].mps_enabled


def test_stopping_the_last_running_domain_drops_the_config_and_stops_mps(runtime_dir, make_config, seed_running, host):
    seed_running(make_config(), mps_enabled=True)
    assert apply_mod.stop_config("cfg", domains=["d0"]).ok

    res = apply_mod.stop_config("cfg", domains=["d1"])

    assert res.ok, res.errors
    assert host.stopped == ["d0", "d1"] and host.mps_stops == 1
    reg = registry_mod.read_registry()
    assert reg.domains == [] and reg.configs == [] and reg.active_configs == []


def test_stop_without_domain_after_a_partial_stop_stops_the_rest(runtime_dir, make_config, seed_running, host):
    seed_running(make_config(3))
    assert apply_mod.stop_config("cfg", domains=["d1"]).ok

    res = apply_mod.stop_config("cfg")

    assert res.ok, res.errors
    assert host.stopped == ["d1", "d0", "d2"]
    assert registry_mod.read_registry().domains == []


def test_stop_skips_a_domain_that_is_not_running(runtime_dir, make_config, seed_running, host):
    seed_running(make_config())
    assert apply_mod.stop_config("cfg", domains=["d0"]).ok

    # d0 no longer runs: only the config knows it, and stop skips it.
    res = apply_mod.stop_config("cfg", domains=["d0"], config=make_config())

    assert res.ok, res.errors
    assert "domain(s) d0 of config cfg not running; skipping" in res.actions
    with pytest.raises(ValueError, match="has no domain nope"):
        apply_mod.stop_config("cfg", domains=["nope"], config=make_config())
    assert host.stopped == ["d0"]
    assert _names(registry_mod.read_registry()) == ["d1"]


def test_stop_failure_rerun_hint_names_the_domains(runtime_dir, monkeypatch, make_config, seed_running, host):
    seed_running(make_config())
    monkeypatch.setattr(binding, "unbind_drives", lambda pci, dry_run=False: BindResult(returncode=0))

    res = apply_mod.stop_config("cfg", domains=["d0"])

    assert not res.ok
    assert any("re-run 'scadactl stop --config cfg --domains d0'" in a for a in res.actions)
    assert _names(registry_mod.read_registry()) == ["d0", "d1"]


def test_stop_file_partial_failure_rerun_hint_names_only_the_tracked_domains(
    runtime_dir, monkeypatch, make_config, seed_running, host
):
    # `stop -f FILE` of a config that is not stored: d0's drive is released, d1's is not.
    cfg = make_config(3)
    seed_running(make_config(2))
    monkeypatch.setattr(binding, "unbind_drives", lambda pci, dry_run=False: BindResult(1, released_pci=pci[:1]))

    res = apply_mod.stop_config("cfg", domains=["d0", "d1", "d2"], config=cfg)

    assert not res.ok
    hint = next(a for a in res.actions if "re-run" in a)
    assert "re-run 'scadactl stop --config cfg --domains d1'" in hint  # not d0 (stopped) nor d2 (never ran)
    assert _names(registry_mod.read_registry()) == ["d1"]

    # The printed retry works without the file: `--config cfg` finds no stored config.
    host.install()
    retry = apply_mod.stop_config("cfg", domains=hint.split("--domains ")[1].split("'")[0].split(","))

    assert retry.ok, retry.errors
    assert registry_mod.read_registry().domains == []


def test_stop_mps_failure_rerun_hint_names_the_running_domains(
    runtime_dir, monkeypatch, make_config, seed_running, host
):
    seed_running(make_config(2, mps_enabled=True), mps_enabled=True)
    monkeypatch.setattr(mps, "stop", lambda dry_run=False: MpsResult(returncode=1))

    res = apply_mod.stop_config("cfg", domains=["d0", "d1", "d2"], config=make_config(3, mps_enabled=True))

    assert not res.ok
    assert any("re-run 'scadactl stop --config cfg --domains d0,d1' to retry MPS cleanup" in a for a in res.actions)
    assert _names(registry_mod.read_registry()) == ["d0", "d1"]


def test_stop_mps_and_drive_failure_rerun_hint_names_every_tracked_domain(
    runtime_dir, monkeypatch, make_config, seed_running, host
):
    # MPS stop fails (both domains stay tracked) and d1's drive is not released.
    seed_running(make_config(2, mps_enabled=True), mps_enabled=True)
    monkeypatch.setattr(mps, "stop", lambda dry_run=False: MpsResult(returncode=1))
    monkeypatch.setattr(binding, "unbind_drives", lambda pci, dry_run=False: BindResult(1, released_pci=pci[:1]))

    res = apply_mod.stop_config("cfg", domains=["d0", "d1"])

    assert not res.ok
    hint = res.actions[-1]
    assert "2 domain(s) still tracked (teardown incomplete: d0, d1)" in hint
    assert "re-run 'scadactl stop --config cfg --domains d0,d1'" in hint
    assert _names(registry_mod.read_registry()) == ["d0", "d1"]

    # Once the failures are resolved, the printed retry finishes the cleanup, MPS included.
    host.install()
    retry = apply_mod.stop_config("cfg", domains=hint.split("--domains ")[1].split("'")[0].split(","))

    assert retry.ok, retry.errors
    assert host.mps_stops == 1
    assert registry_mod.read_registry().domains == []


def test_stop_module_only_releases_a_domain_that_is_not_running_but_refuses_a_running_one(
    runtime_dir, monkeypatch, inventory, make_config, seed_running, host
):
    cfg = make_config()
    seed_running(cfg)
    monkeypatch.setattr(apply_mod.inventory_mod, "collect_inventory", lambda: inventory)
    assert apply_mod.stop_config("cfg", domains=["d0"]).ok

    refused = apply_mod.stop_module_only("cfg", config=cfg, domains=["d1"])
    released = apply_mod.stop_module_only("cfg", config=cfg, domains=["d0"])

    assert any("domain d1: still running" in e for e in refused.errors)
    assert released.ok, released.errors
    assert host.released == [["0000:83:00.0"], ["0000:83:00.0"]]


def test_stop_module_only_refuses_a_drive_a_running_sibling_uses(
    runtime_dir, monkeypatch, inventory, make_config, seed_running, host
):
    # The file was edited after apply: d0 (not running) now lists d1's drive.
    seed_running(make_config())
    monkeypatch.setattr(apply_mod.inventory_mod, "collect_inventory", lambda: inventory)
    assert apply_mod.stop_config("cfg", domains=["d0"]).ok
    edited = make_config()
    edited.domains[0].drives = list(edited.domains[1].drives)

    res = apply_mod.stop_module_only("cfg", config=edited, domains=["d0"], force=True)

    assert any(
        "drive 0000:84:00.0 is used by domain d1 of config 'cfg'; "
        "stop it first (scadactl stop --config cfg --domains d1)" in e
        for e in res.errors
    )
    assert host.released == [["0000:83:00.0"]]  # only the earlier stop of d0


@pytest.mark.parametrize(
    "call",
    [
        lambda cfg: config_mod.DomainSelection.of(cfg, "d0"),
        lambda cfg: apply_mod.stop_config("cfg", domains="d0"),
        lambda cfg: apply_mod.stop_module_only("cfg", config=cfg, domains="d0"),
    ],
)
def test_a_bare_string_of_domain_names_is_refused(runtime_dir, make_config, seed_running, host, call):
    # `"d1" in "d10"` is True: a string would select domains by substring.
    seed_running(make_config())

    with pytest.raises(TypeError, match="domain names must be a list"):
        call(make_config())


def test_an_empty_list_of_domain_names_is_refused(runtime_dir, make_config, seed_running, host):
    seed_running(make_config())

    for call in (
        lambda: config_mod.DomainSelection.of(make_config(), []),
        lambda: apply_mod.stop_config("cfg", domains=[]),
        lambda: apply_mod.stop_module_only("cfg", config=make_config(), domains=[]),
    ):
        with pytest.raises(ValueError, match="no domain selected"):
            call()
    assert host.stopped == [] and host.released == []


def test_groups_resolve_to_the_running_members(runtime_dir, make_config, seed_running, host):
    cfg = make_config()
    cfg.domain_groups["solo0"] = ["d0"]
    seed_running(cfg)
    assert apply_mod.stop_config("cfg", domains=["d0"]).ok
    reg = registry_mod.read_registry()

    assert [d.name for d in client_mod.resolve_selection(reg, "pair")] == ["d1"]
    # Like the stopped domain itself, a group with no running member is unknown, not empty.
    for name in ("d0", "solo0"):
        with pytest.raises(KeyError):
            client_mod.resolve_selection(reg, name)


def test_stop_refuses_a_group_name_with_its_members_as_a_hint(runtime_dir, make_config, seed_running, host):
    seed_running(make_config())  # with the group pair: [d0, d1]

    for call in (
        lambda: apply_mod.stop_config("cfg", domains=["pair"]),  # the registry's group
        lambda: apply_mod.stop_config("cfg", domains=["pair"], config=make_config()),
        lambda: apply_mod.stop_module_only("cfg", domains=["pair"], config=make_config()),
    ):
        with pytest.raises(
            ValueError, match=r"has no domain pair .*; --domains takes domain names, not groups \(pair: d0, d1\)"
        ):
            call()

    assert host.stopped == [] and host.released == []
    assert _names(registry_mod.read_registry()) == ["d0", "d1"]


def _selection(names, config, registry):
    return apply_mod._stop_selection("cfg", names, config, registry)


def test_stop_resolves_names_by_what_runs(runtime_dir, make_config, seed_running):
    reg = seed_running(make_config())  # d0 and d1 run
    edited = make_config(3)
    edited.domains[1].name = "d1x"  # the stored config was edited since: d1 renamed, d2 added

    assert _selection(["d1", "d0", "d1"], edited, reg) == ["d1", "d0"]  # running, whatever the stored config says
    assert _selection(["d2"], edited, reg) == ["d2"]  # not running: from the stored config, stop skips it
    assert _selection(["d1"], None, reg) == ["d1"]  # applied from a file, not stored
    with pytest.raises(ValueError, match=r"has no domain nope \(domains: d0, d1, d1x, d2\)$"):
        _selection(["nope"], edited, reg)
    assert _selection(["d0"], make_config(), Registry()) == ["d0"]  # stored, not running
    assert _selection(["x", "x"], None, Registry()) == ["x"]  # neither: stop reports it not active


def test_stop_all_is_not_a_domain_name(runtime_dir, make_config, seed_running, host):
    cfg = make_config()
    cfg.domain_groups = {"all": ["d0", "d1"]}  # as `config init` writes
    seed_running(cfg)

    with pytest.raises(ValueError, match=r"not groups \(all: d0, d1\); leave out --domains for every domain$"):
        apply_mod.stop_config("cfg", domains=["all"], config=cfg)

    assert host.stopped == []
    assert _names(registry_mod.read_registry()) == ["d0", "d1"]


def test_stop_by_name_includes_an_apply_that_finished_while_it_waited(
    runtime_dir, monkeypatch, inventory, make_config, host
):
    # d0 runs, and the config is not stored. An apply of d1 holds the host lock and
    # publishes d1 just before stop gets it: had stop checked the names before taking
    # the lock, d1 would be unknown.
    cfg = make_config()
    records = apply_mod.build_registry_domains(cfg, inventory)
    for i, rd in enumerate(records):
        rd.pid = 500 + i
    registry_mod.write_registry(registry_mod.reconcile_add_config(Registry(), "cfg", records[:1], cfg.domain_groups))
    host_lock = registry_mod.host_lock

    @contextlib.contextmanager
    def lock_after_the_apply():
        with host_lock():
            registry_mod.write_registry(
                registry_mod.reconcile_add_config(Registry(), "cfg", records, cfg.domain_groups)
            )
            yield

    monkeypatch.setattr(registry_mod, "host_lock", lock_after_the_apply)

    assert cli.main(["stop", "--config", "cfg", "--domains", "d0,d1"]) == 0
    assert host.stopped == ["d0", "d1"]
    assert registry_mod.read_registry().domains == []


@pytest.mark.parametrize(
    "argv", [["stop", "--config", "cfg", "--domains", "d0"], ["stop", "-f", "FILE", "--domains", "d0"]]
)
def test_cli_stop_by_name_ignores_a_group_with_that_name(runtime_dir, tmp_path, make_config, seed_running, host, argv):
    # The stored config (and FILE) gained a group `d0: [d1]` after it was applied.
    # --domains takes only domain names: it stops d0, not the group's d1.
    seed_running(make_config())
    edited = make_config()
    edited.domain_groups = {**edited.domain_groups, "d0": ["d1"]}
    cli.store_mod.save(edited)

    assert cli.main([_write(tmp_path, edited) if a == "FILE" else a for a in argv]) == 0

    assert host.stopped == ["d0"]
    assert _names(registry_mod.read_registry()) == ["d1"]


def test_cli_stop_file_stops_only_the_domains_the_file_defines(runtime_dir, tmp_path, make_config, seed_running, host):
    seed_running(make_config(3))
    path = _write(tmp_path, make_config(2))  # d2 runs, but this file no longer defines it

    assert cli.main(["stop", "-f", path]) == 0

    assert host.stopped == ["d0", "d1"]
    reg = registry_mod.read_registry()
    assert _names(reg) == ["d2"] and reg.active_configs == ["cfg"]


def test_cli_stop_file_module_only_ignores_a_running_domain_the_file_does_not_define(
    runtime_dir, tmp_path, monkeypatch, inventory, make_config, seed_running, host
):
    seed_running(make_config(3))
    monkeypatch.setattr(apply_mod.inventory_mod, "collect_inventory", lambda: inventory)
    assert apply_mod.stop_config("cfg", domains=["d0", "d1"]).ok  # d2 still runs
    path = _write(tmp_path, make_config(2))

    assert cli.main(["stop", "-f", path, "--module-only"]) == 0

    assert host.released[-1] == ["0000:83:00.0", "0000:84:00.0"]
    assert _names(registry_mod.read_registry()) == ["d2"]


def test_cli_stop_file_without_domain_stops_its_domains_despite_a_group_named_like_one(
    runtime_dir, tmp_path, make_config, seed_running, host
):
    # Validation refuses `d0: [d1]`, but a file written before that rule may have it.
    # No name was given, so nothing is ambiguous: stop the file's domains.
    seed_running(make_config())
    cfg = make_config()
    cfg.domain_groups = {"d0": ["d1"]}

    assert cli.main(["stop", "-f", _write(tmp_path, cfg)]) == 0

    assert host.stopped == ["d0", "d1"]
    assert registry_mod.read_registry().domains == []


@pytest.mark.parametrize("module_only", [False, True])
def test_cli_stop_file_with_no_domains_has_nothing_to_stop(
    runtime_dir, tmp_path, capsys, make_config, seed_running, host, module_only
):
    seed_running(make_config())
    path = _write(tmp_path, Config(name="cfg"))  # e.g. a fresh `config init` skeleton

    assert cli.main(["stop", "-f", path, *(["--module-only"] if module_only else [])]) == 0

    assert "the file defines no domain of config cfg; nothing to stop" in capsys.readouterr().out
    assert host.stopped == [] and host.released == []
    assert _names(registry_mod.read_registry()) == ["d0", "d1"]


def test_cli_stop_refuses_an_unknown_name(runtime_dir, capsys, make_config, seed_running, host):
    seed_running(make_config())  # applied from a file: not in the store

    assert cli.main(["stop", "--config", "cfg", "--domains", "d1x"]) == 2
    assert "config 'cfg' has no domain d1x (domains: d0, d1)" in capsys.readouterr().err
    assert host.stopped == []
    assert _names(registry_mod.read_registry()) == ["d0", "d1"]


def test_cli_stop_some_domains_of_a_config_the_store_cannot_hold(runtime_dir, make_config, seed_running, host):
    # Applied from a file: a name like project/run is no store key, but a printed retry names it.
    cfg = make_config()
    cfg.name = "project/run"
    seed_running(cfg)

    assert cli.main(["stop", "--config", "project/run", "--domains", "d0"]) == 0

    assert host.stopped == ["d0"]
    assert _names(registry_mod.read_registry()) == ["d1"]
