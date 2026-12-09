# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures: a synthetic inventory and a tmp runtime dir."""

from __future__ import annotations

import os

import pytest

from scadactl import apply as apply_mod
from scadactl import registry as registry_mod
from scadactl.backend import binding, launcher, mps
from scadactl.backend.binding import BindResult
from scadactl.backend.launcher import LaunchResult
from scadactl.backend.mps import MpsResult
from scadactl.models import Config, Domain, Drive, DriveRef, GPU, Inventory, Registry


@pytest.fixture
def inventory() -> Inventory:
    """A synthetic 4-GPU / 4-drive inventory."""
    gpus = [
        GPU(
            alias="gpu0",
            smi_index=0,
            uuid="GPU-1111",
            pci_bus_id="0000:81:00.0",
            name="NVIDIA H100 80GB",
            numa=1,
            pcie="gen5 x16",
            notes="visible",
        ),
        GPU(
            alias="gpu1",
            smi_index=1,
            uuid="GPU-2222",
            pci_bus_id="0000:82:00.0",
            name="NVIDIA H100 80GB",
            numa=1,
            pcie="gen5 x16",
            notes="visible",
        ),
        GPU(
            alias="gpu2",
            smi_index=2,
            uuid="GPU-3333",
            pci_bus_id="0000:c1:00.0",
            name="NVIDIA H100 80GB",
            numa=2,
            pcie="gen5 x16",
            notes="visible",
        ),
        GPU(
            alias="gpu3",
            smi_index=3,
            uuid="GPU-4444",
            pci_bus_id="0000:c2:00.0",
            name="NVIDIA H100 80GB",
            numa=2,
            pcie="gen5 x16",
            notes="visible",
        ),
    ]
    drives = [
        Drive(
            alias="nvme0",
            linux_device="/dev/nvme2n1",
            serial="S111",
            model="PM1735",
            lba_size=4096,
            namespace=1,
            pci_bus_id="0000:83:00.0",
            pcie="gen4 x4",
            driver="nvme",
        ),
        Drive(
            alias="nvme1",
            linux_device="/dev/nvme3n1",
            serial="S222",
            model="PM1735",
            lba_size=4096,
            namespace=1,
            pci_bus_id="0000:84:00.0",
            pcie="gen4 x4",
            driver="nvme",
        ),
        Drive(
            alias="nvme2",
            linux_device="/dev/nvme4n1",
            serial="S333",
            model="PM1735",
            lba_size=4096,
            namespace=1,
            pci_bus_id="0000:c3:00.0",
            pcie="gen4 x4",
            driver="nvme",
        ),
        Drive(
            alias="nvme3",
            linux_device="/dev/nvme5n1",
            serial="S444",
            model="PM1735",
            lba_size=4096,
            namespace=1,
            pci_bus_id="0000:c4:00.0",
            pcie="gen4 x4",
            driver="nvme",
        ),
    ]
    return Inventory(gpus=gpus, drives=drives)


@pytest.fixture
def runtime_dir(tmp_path, monkeypatch) -> str:
    """Isolate the registry and locks without changing production settings."""
    d = tmp_path / "scada-run"
    d.mkdir()
    monkeypatch.setattr(registry_mod, "runtime_dir", lambda: str(d))
    return str(d)


@pytest.fixture(autouse=True)
def _isolate_config_store(tmp_path_factory, monkeypatch):
    """Point the config store and device policy at per-test tmp paths (no /etc writes)."""
    d = tmp_path_factory.mktemp("scada-configs")
    monkeypatch.setenv("SCADA_CONFIG_DIR", str(d))
    monkeypatch.setenv("SCADA_POLICY_FILE", str(d / "policy.yaml"))
    return str(d)


@pytest.fixture(autouse=True)
def _mock_domain_readiness(monkeypatch):
    """Keep mocked-launch apply tests independent of a real server socket."""
    monkeypatch.setattr(apply_mod, "_wait_for_domain_socket", lambda *args: "ready")


@pytest.fixture(autouse=True)
def _no_host_unvme_drives(monkeypatch):
    """Keep whole-host unbind tests independent of the drives bound on this host."""
    from scadactl.backend import binding

    monkeypatch.setattr(binding, "unvme_bound_pci", lambda: [])
    monkeypatch.setattr(binding, "unload_script_installed", lambda: False)
    monkeypatch.setattr(binding, "drive_holders", lambda pci: {})
    monkeypatch.setattr(binding, "loaded_unvme_modules", lambda: [])


@pytest.fixture(autouse=True)
def _recorded_servers_run(monkeypatch):
    """A domain with a recorded pid is running, whatever that pid is on this host."""
    from scadactl import reconcile as reconcile_mod

    monkeypatch.setattr(reconcile_mod, "_domain_alive", lambda rd: bool(rd.pid))


@pytest.fixture(autouse=True)
def _as_root(monkeypatch):
    """Model the real (root) run: usage probes are trusted. Non-root tests patch geteuid back."""
    monkeypatch.setattr(os, "geteuid", lambda: 0)


@pytest.fixture(autouse=True)
def _no_connected_clients(monkeypatch):
    """Keep mocked stop tests independent of the host's Unix sockets."""
    from scadactl.backend import launcher

    monkeypatch.setattr(launcher, "connected_clients", lambda socket_path: 0)


@pytest.fixture
def make_config():
    """Make a config "cfg" of ``n`` domains d0.. on the inventory's GPUs and drives, one drive each."""

    def make(n: int = 2, mps_enabled: bool = False) -> Config:
        gpus = [("GPU-1111", "0000:81:00.0"), ("GPU-2222", "0000:82:00.0"), ("GPU-3333", "0000:c1:00.0")]
        drives = [("S111", "0000:83:00.0"), ("S222", "0000:84:00.0"), ("S333", "0000:c3:00.0")]
        return Config(
            name="cfg",
            mps_enabled=mps_enabled,
            domains=[
                Domain(
                    name=f"d{i}",
                    gpu_uuid=gpus[i][0],
                    gpu_pci_bus_id=gpus[i][1],
                    drives=[DriveRef(serial=drives[i][0], pci_bus_id=drives[i][1])],
                )
                for i in range(n)
            ],
            domain_groups={"pair": ["d0", "d1"]},
        )

    return make


@pytest.fixture
def seed_running(runtime_dir, inventory):
    """Record a config active with every domain running."""

    def seed(cfg: Config, mps_enabled: bool = False) -> Registry:
        records = apply_mod.build_registry_domains(cfg, inventory)
        for i, rd in enumerate(records):
            rd.pid = 500 + i
        reg = registry_mod.reconcile_add_config(
            Registry(), cfg.name, records, cfg.domain_groups, mps_enabled=mps_enabled
        )
        registry_mod.write_registry(reg)
        return reg

    return seed


class FakeHost:
    """Records the backend calls apply/stop make."""

    def __init__(self, monkeypatch):
        self._monkeypatch = monkeypatch
        self.install()

    def install(self) -> "FakeHost":
        """Patch the backend (again) and forget the calls so far."""
        self.bound, self.released, self.launched, self.stopped, self.mps_stops = [], [], [], [], 0
        self._monkeypatch.setattr(apply_mod, "_recover_unvme_mapping", lambda inv: {})
        self._monkeypatch.setattr(binding, "bind_drives", self._bind)
        self._monkeypatch.setattr(binding, "unbind_drives", self._unbind)
        self._monkeypatch.setattr(launcher, "launch_domain", self._launch)
        self._monkeypatch.setattr(launcher, "stop_domain", self._stop)
        self._monkeypatch.setattr(mps, "stop", self._mps_stop)
        return self

    def _bind(self, pci, dry_run=False, non_interactive=True):
        self.bound.append(list(pci))
        return BindResult(returncode=0, bound_pci=list(pci), unvme_by_pci={p: f"/dev/unvme-{p}" for p in pci})

    def _unbind(self, pci, dry_run=False):
        self.released.append(list(pci))
        return BindResult(returncode=0, released_pci=list(pci))

    def _launch(self, **kw):
        self.launched.append(kw["domain"])
        return LaunchResult(returncode=0, config_line="", log_dir="", pid=1000 + len(self.launched))

    def _stop(self, config, domain, dry_run=False):
        self.stopped.append(domain)
        return LaunchResult(returncode=0)

    def _mps_stop(self, dry_run=False):
        self.mps_stops += 1
        return MpsResult(returncode=0)


@pytest.fixture
def host(monkeypatch) -> FakeHost:
    """A host whose drive binding, servers and MPS are fakes that record the calls."""
    return FakeHost(monkeypatch)
