# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconciliation planning for ``apply`` -- compute the delta, don't replay setup.

Given a desired config, the host inventory, and the current registry, classify
each desired domain into the action ``apply`` should take:

* **noop** -- already set up and owned by this config in the registry, matching
  the desired shape; leave it running (an unchanged re-apply does nothing).
* **self_heal** -- owned by this config and matching the record, but the process
  has died; rebuild only the missing pieces.
* **build** -- target resources are free; build fresh.
* **adopt** -- some target drives are already bound to ``unvme`` but *unmanaged*
  (no registry owner, e.g. after ``apply --module-only``) and confirmed idle; use
  them as they are (no rebind), bind the rest, then build.

Only the domains ``apply --domains`` selects (all without it) are classified; one
with no registry record is built like a fresh one.

Two conditions block the whole apply (returned as ``plan.errors``, no mutation):

* a target resource is managed by a *different active* config, or two domains of
  the config resolve to the same GPU or drive (conflict), or
* a running domain of this config, selected or not, differs from its registry
  record, is no longer defined, or has different groups (incompatible -- stop
  then apply),
* a target ``unvme`` drive is held by a running process with no registry record,
  or its usage cannot be established (no ``fuser`` / probe error) -- refuse rather
  than hand a possibly-in-use drive to a new server (fail closed).

This module is pure classification: it reads inventory/registry state and probes
process/device liveness through injectable callables, but performs no host
mutation. ``apply`` executes the plan.
"""

from __future__ import annotations

import os
import shlex
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Union

from scadactl import config as config_mod, registry as registry_mod
from scadactl.backend import binding
from scadactl.models import Config, Inventory, Registry, RegistryDomain


class DomainAction(str, Enum):
    NOOP = "noop"
    SELF_HEAL = "self_heal"
    BUILD = "build"
    ADOPT = "adopt"


@dataclass
class DomainPlan:
    """The action ``apply`` should take for one desired domain."""

    name: str
    action: DomainAction
    adopt_pci: List[str] = field(default_factory=list)  # idle unmanaged unvme, used as is
    reasons: List[str] = field(default_factory=list)


@dataclass
class ReconcilePlan:
    config: str
    active: bool
    errors: List[str] = field(default_factory=list)  # config-level blockers (no mutation)
    domains: List[DomainPlan] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when the plan can be executed (no blocking conflict/incompatibility)."""
        return not self.errors

    def actionable(self) -> List[DomainPlan]:
        """Domains that require work (everything except a pure no-op)."""
        return [d for d in self.domains if d.action != DomainAction.NOOP]

    def adopt_pci(self) -> List[str]:
        """Every idle unmanaged unvme drive this apply takes over as is (deduped)."""
        return _dedup(p for d in self.domains for p in d.adopt_pci)


def _dedup(items) -> List[str]:
    seen: List[str] = []
    for it in items:
        if it and it not in seen:
            seen.append(it)
    return seen


def stop_command(config_name: str, domains: Optional[Sequence[str]] = None) -> str:
    """The shell-quoted ``scadactl stop`` of ``config_name``, limited to ``domains`` unless None."""
    argv = ["scadactl", "stop", "--config", config_name]
    if domains is not None:
        argv += ["--domains", ",".join(domains)]
    return shlex.join(argv)


# --------------------------------------------------------------------------- #
# Liveness / usage probes (injectable so planning is testable off-host)
# --------------------------------------------------------------------------- #
def _domain_alive(rd: RegistryDomain) -> bool:
    """True if the registry domain's recorded process is still running."""
    if not rd.pid:
        return False
    try:
        os.kill(rd.pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Exists but we cannot signal it -- still running.
        return True
    except OSError:
        return False


def _device_in_use(dev: str) -> Optional[bool]:
    """Is ``dev`` held open: ``True``, ``False``, or ``None`` if unknown (the probe ``stop`` uses)."""
    pids = binding.holder_pids(dev)
    return None if pids is None else bool(pids)


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #
def plan_reconciliation(
    config: Union[Config, config_mod.DomainSelection],
    inventory: Inventory,
    existing: Registry,
    desired_domains: List[RegistryDomain],
    *,
    is_alive: Optional[Callable[[RegistryDomain], bool]] = None,
    device_in_use: Optional[Callable[[str], Optional[bool]]] = None,
) -> ReconcilePlan:
    """Classify each selected domain into the action ``apply`` should take.

    ``config`` may be a :class:`config.DomainSelection`. ``desired_domains`` is
    ``build_registry_domains`` of the whole config, in config order. Returns a
    :class:`ReconcilePlan`; a non-empty ``plan.errors`` means the apply must be
    refused before any host mutation. The ``is_alive``/``device_in_use`` probes
    default to the real host checks and are resolved at call time (so tests can
    override the module-level defaults). Without root, the usage probe is not
    trusted and an unmanaged drive is adopted with a note.
    """
    is_alive = is_alive or _domain_alive
    device_in_use = device_in_use or _device_in_use
    privileged = os.geteuid() == 0  # fuser only sees all processes as root
    sel = config_mod.as_selection(config)
    config = sel.config
    active = set(existing.active_configs)
    is_active = config.name in active
    plan = ReconcilePlan(config=config.name, active=is_active)
    picked = [(dom, des) for dom, des in zip(config.domains, desired_domains) if dom.name in sel]

    # Registry is the source of truth for what is *managed*: index every resource
    # an ACTIVE config currently owns.
    owner_of_pci: Dict[str, str] = {}  # drive pci -> owning config
    owner_of_gpu: Dict[str, str] = {}  # gpu uuid  -> owning config
    for d in existing.domains:
        if d.config not in active:
            continue
        if d.gpu_uuid:
            owner_of_gpu.setdefault(d.gpu_uuid, d.config)
        for drv in d.drives:
            if drv.pci_bus_id:
                owner_of_pci.setdefault(drv.pci_bus_id, d.config)

    drive_by_pci = {dr.pci_bus_id: dr for dr in inventory.drives if dr.pci_bus_id}

    # 1) Conflict: any target resource owned by a *different* active config.
    for dom, des in picked:
        owner = owner_of_gpu.get(des.gpu_uuid)
        if owner and owner != config.name:
            plan.errors.append(
                f"domain {dom.name}: GPU {des.gpu_uuid} is managed by active config "
                f"'{owner}'; stop it ({stop_command(owner)}) before applying "
                f"'{config.name}'"
            )
        for pci in (drv.pci_bus_id for drv in des.drives if drv.pci_bus_id):
            owner = owner_of_pci.get(pci)
            if owner and owner != config.name:
                plan.errors.append(
                    f"domain {dom.name}: drive {pci} is managed by active config "
                    f"'{owner}'; stop it ({stop_command(owner)}) before applying "
                    f"'{config.name}'"
                )
    # Two domains of the config must not resolve to the same device. Validation
    # compares selectors as written, so it misses a GPU named by UUID in one domain
    # and by PCI address in another.
    first_user: Dict[str, str] = {}  # "GPU <uuid>" / "drive <pci>" -> first domain using it
    for dom, des in zip(config.domains, desired_domains):
        devices = [f"GPU {des.gpu_uuid}"] if des.gpu_uuid else []
        devices += [f"drive {drv.pci_bus_id}" for drv in des.drives if drv.pci_bus_id]
        for device in devices:
            other = first_user.setdefault(device, dom.name)
            if other != dom.name:
                plan.errors.append(f"domains {other} and {dom.name} both use {device}; a device belongs to one domain")
    if plan.errors:
        return plan  # a conflict blocks the whole apply

    # 2) Config already active: compare every recorded domain, selected or not, with
    # its REGISTRY RECORD (not the possibly edited file). A changed or removed domain
    # is incompatible (stop, then apply).
    recorded: Dict[str, RegistryDomain] = {}
    if is_active:
        entry = next((c for c in existing.configs if c.name == config.name), None)
        if entry and (entry.mps_enabled != config.mps_enabled or entry.mps_multiuser != config.mps_multiuser):
            plan.errors.append(
                f"config '{config.name}' is active with different MPS settings; "
                f"stop it ({stop_command(config.name)}) then apply the new version"
            )
            return plan
        recorded = {d.name: d for d in existing.domains if d.config == config.name}
        desired = {dom.name: des for dom, des in zip(config.domains, desired_domains)}
        removed = sorted(set(recorded) - set(desired))
        if removed:
            plan.errors.append(
                f"config '{config.name}' is active with domain(s) it no longer defines "
                f"({', '.join(removed)}); stop it ({stop_command(config.name)}) "
                f"then apply the new version"
            )
            return plan
        for name, rec in recorded.items():
            if not _domain_matches(desired[name], rec):
                plan.errors.append(
                    f"config '{config.name}' is active with a different definition for "
                    f"domain {name}; stop it ({stop_command(config.name)}) then "
                    f"apply the new version"
                )
                return plan
        # Clients select running domains by group (`run --domains pair`), so compare
        # the groups too, limited to the running domains.
        if entry is not None:
            registered = registry_mod.groups_of(entry.domain_groups, recorded)
            requested = registry_mod.groups_of(config.domain_groups, recorded)
            if requested != registered:
                plan.errors.append(
                    f"config '{config.name}' is active with different domain groups for its running "
                    f"domains (registered: {registered}; requested: {requested}); stop it "
                    f"({stop_command(config.name)}) then apply the new version"
                )
                return plan

    # 3) Matches the record: leave healthy domains alone, rebuild dead ones, and
    # build the rest, adopting idle unmanaged unvme drives as is.
    for dom, des in picked:
        rec = recorded.get(dom.name)
        if rec is not None:
            if is_alive(rec):
                plan.domains.append(
                    DomainPlan(
                        name=dom.name,
                        action=DomainAction.NOOP,
                        reasons=[f"already running and matches the registry"],
                    )
                )
            else:
                plan.domains.append(
                    DomainPlan(
                        name=dom.name,
                        action=DomainAction.SELF_HEAL,
                        reasons=["recorded but not running; rebuilding (self-heal)"],
                    )
                )
            continue
        adopt_pci: List[str] = []
        reasons: List[str] = []
        held: List[str] = []
        for drv in des.drives:
            pci = drv.pci_bus_id
            if not pci:
                continue
            inv_drv = drive_by_pci.get(pci)
            if des.storage_backend == "kernel" and inv_drv is not None and inv_drv.driver == "unvme":
                # Bound but unmanaged (e.g. by `apply --module-only`): adopt only if idle.
                dev = inv_drv.linux_device
                if not privileged:
                    adopt_pci.append(pci)
                    reasons.append(
                        f"drive {pci} already bound to unvme and unmanaged; adopting if idle "
                        f"(usage not verifiable without root; apply checks it)"
                    )
                    continue
                usage = device_in_use(dev) if dev else None
                if usage is None:
                    held.append(
                        f"domain {dom.name}: drive {pci} ({dev or 'no /dev node'}) is bound "
                        f"to unvme but unmanaged, and its usage cannot be determined "
                        f"(fuser unavailable or the probe failed); refusing to adopt a "
                        f"possibly-in-use drive -- free it manually, then re-apply"
                    )
                    continue
                if usage:
                    held.append(
                        f"domain {dom.name}: drive {pci} ({dev}) is bound to unvme and "
                        f"held by a running process with no registry record; stop that "
                        f"process to free it, then re-apply"
                    )
                    continue
                adopt_pci.append(pci)
                reasons.append(f"drive {pci} already bound to unvme, unmanaged and idle; adopting")
        if held:
            plan.errors.extend(held)
            continue
        action = DomainAction.ADOPT if adopt_pci else DomainAction.BUILD
        reasons.insert(0, "build" if action is DomainAction.BUILD else "adopt + build")
        plan.domains.append(
            DomainPlan(
                name=dom.name,
                action=action,
                adopt_pci=adopt_pci,
                reasons=reasons,
            )
        )
    return plan


def _domain_matches(desired: RegistryDomain, recorded: RegistryDomain) -> bool:
    """Equality key: GPU, drives, env, and profiler endpoint layout."""
    if (desired.gpu_uuid or "") != (recorded.gpu_uuid or ""):
        return False
    if desired.storage_backend != recorded.storage_backend:
        return False
    if sorted(d.pci_bus_id or "" for d in desired.drives) != sorted(d.pci_bus_id or "" for d in recorded.drives):
        return False
    return (
        desired.socket_group == recorded.socket_group
        and dict(desired.server_env or {}) == dict(recorded.server_env or {})
        and desired.profiler_socket == recorded.profiler_socket
        and desired.profiler_endpoint_mode == recorded.profiler_endpoint_mode
    )
