# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply: reconcile the host to a config (privileged) and publish the registry.

Order: validate -> bind selected drives -> start MPS (if requested) -> launch
one domain at a time -> publish registry. Idempotent reconcile. ``--dry-run``
prints planned actions without touching the host. All privileged operations go
through the ``backend`` wrappers.

The hardware/root-dependent steps degrade gracefully and are guarded so the
module imports and the planning/registry logic is testable without a GPU/root.
"""

from __future__ import annotations

import functools
import os
import shlex
import stat
import time
from dataclasses import dataclass, field
from typing import Callable, Collection, List, Literal, Optional, Sequence, Tuple, Union

from scadactl import identity as identity_mod
from scadactl import config as config_mod
from scadactl import inventory as inventory_mod
from scadactl import reconcile as reconcile_mod
from scadactl import registry as registry_mod
from scadactl import store as store_mod
from scadactl.backend import binding, launcher, lender, mps
from scadactl.models import (
    Inventory,
    Config,
    Registry,
    RegistryDomain,
    RegistryDrive,
    PROFILER_ENDPOINT_MODE_LEGACY_NSYS,
)


@dataclass
class ApplyResult:
    config: str
    actions: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    registry: Optional[Registry] = None
    dry_run: bool = False

    @property
    def ok(self) -> bool:
        return not self.errors


DEFAULT_DOMAIN_READY_TIMEOUT_SEC = 30.0
DEFAULT_STORAGE_LENDER_SOCKET = "/run/storage-lender/api.sock"


def _remove_managed_profiler_socket(domain: RegistryDomain) -> bool:
    """Remove an orphaned profiler socket after its owning domain is stopped.

    The domain process normally unlinks this endpoint, but a managed profiler
    shutdown can leave the Unix socket pathname behind. Only remove the
    per-domain managed endpoint recorded in the registry; legacy Nsight uses a
    shared endpoint and is deliberately left alone.
    """
    if domain.profiler_endpoint_mode == PROFILER_ENDPOINT_MODE_LEGACY_NSYS or not domain.profiler_socket:
        return False
    try:
        if not stat.S_ISSOCK(os.lstat(domain.profiler_socket).st_mode):
            return False
        os.unlink(domain.profiler_socket)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        # The process is stopped and registry teardown must still complete.
        return False


def _storage_lender_socket(domain, config: Config) -> str:
    return domain.resolved_server_env(config.server_env).get("STORAGE_LENDER_SOCKET", DEFAULT_STORAGE_LENDER_SOCKET)


def _socket_signature(path: str):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_dev, st.st_ino, st.st_mtime_ns


def _domain_ready_timeout() -> float:
    raw = os.environ.get("SCADA_DOMAIN_READY_TIMEOUT_SEC")
    try:
        return max(0.1, float(raw)) if raw is not None else DEFAULT_DOMAIN_READY_TIMEOUT_SEC
    except ValueError:
        return DEFAULT_DOMAIN_READY_TIMEOUT_SEC


def _wait_for_domain_socket(
    path: str, prior_signature, timeout: float, launch: launcher.LaunchResult
) -> Literal["ready", "exited", "timeout"]:
    deadline = time.monotonic() + timeout
    while True:
        if launch.process_exited():
            return "exited"
        signature = _socket_signature(path)
        if signature is not None and signature != prior_signature:
            return "ready"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "timeout"
        time.sleep(min(0.1, remaining))


def build_registry_domains(
    config: Config,
    inventory: Inventory,
    unvme_by_pci: Optional[dict] = None,
) -> List[RegistryDomain]:
    """Build live registry domain records for a config.

    ``unvme_by_pci`` maps a drive PCI bus id to its assigned ``/dev/unvmeN``
    (recovered after binding). When absent (e.g. dry-run/plan), ``unvme_device``
    is left ``None``.

    Every selector form validation accepts is resolved through the inventory, so
    execution and validation agree: a GPU pinned by PCI **only** still yields a
    host CUDA index and UUID, and a drive pinned by serial **only** still yields
    the PCI BDF that binding and the launcher require. Resolved identities are
    what gets published, so the registry record is always complete.
    """
    unvme_by_pci = unvme_by_pci or {}
    out: List[RegistryDomain] = []
    for dom in config.domains:
        # Resolve by whichever stable id the config carries (UUID or PCI).
        gpu = identity_mod.resolve_gpu(inventory, dom.gpu_uuid or dom.gpu_pci_bus_id)
        gpu_alias = gpu.alias if gpu else None
        # Host CUDA index comes from the resolved GPU, so a PCI-only selector
        # still produces a usable CUDA_VISIBLE_DEVICES for the manager script.
        idx = gpu.smi_index if gpu else None
        host_cvd = str(idx) if idx is not None else ""
        gpu_uuid = (gpu.uuid if gpu else None) or dom.gpu_uuid
        gpu_pci = (gpu.pci_bus_id if gpu else None) or dom.gpu_pci_bus_id
        socket = registry_mod.socket_for_domain(gpu_alias or (gpu_pci or gpu_uuid).replace(":", "").replace(".", ""))
        profiler_socket = (
            registry_mod.LEGACY_NSYS_PROFILER_SOCKET
            if config.profiler_endpoint_mode == PROFILER_ENDPOINT_MODE_LEGACY_NSYS
            else registry_mod.profiler_socket_for_domain(
                gpu_alias or (gpu_pci or gpu_uuid).replace(":", "").replace(".", "")
            )
        )
        drives: List[RegistryDrive] = []
        for dr in dom.drives:
            inv_drive = identity_mod.resolve_drive(inventory, dr.serial or dr.pci_bus_id)
            # Prefer the inventory's PCI: a serial-only DriveRef carries none, and
            # without it the drive would never be bound and the launcher would get
            # an empty device argument.
            pci = (inv_drive.pci_bus_id if inv_drive else None) or dr.pci_bus_id
            drives.append(
                RegistryDrive(
                    linux_device_before_bind=inv_drive.linux_device if inv_drive else None,
                    serial=dr.serial or (inv_drive.serial if inv_drive else ""),
                    model=inv_drive.model if inv_drive else None,
                    namespace=inv_drive.namespace if inv_drive else None,
                    lba_size=inv_drive.lba_size if inv_drive else None,
                    pci_bus_id=pci,
                    pcie=inv_drive.pcie if inv_drive else None,
                    unvme_device=unvme_by_pci.get(pci),
                )
            )
        out.append(
            RegistryDomain(
                name=dom.name,
                config=config.name,
                gpu_alias=gpu_alias,
                gpu_uuid=gpu_uuid,
                gpu_pci_bus_id=gpu_pci,
                host_cuda_visible_devices=host_cvd,
                socket=socket,
                socket_group=dom.socket_group,
                profiler_socket=profiler_socket,
                profiler_endpoint_mode=config.profiler_endpoint_mode,
                storage_backend=dom.storage_backend,
                server_env=dom.resolved_server_env(config.server_env),
                drives=drives,
            )
        )
    return out


def _host_locked(fn):
    """Run a privileged host operation under the operation-wide host lock.

    ``apply``/``stop`` hold ``registry.host_lock()`` across their whole
    ``validate -> mutate -> publish`` span so two concurrent operations serialize
    (see ``registry.host_lock``). A dry-run mutates nothing and takes no lock, so
    previews never block on -- or serialize behind -- a running apply.
    """

    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        if kwargs.get("dry_run", False):
            return fn(*args, **kwargs)
        with registry_mod.host_lock():
            return fn(*args, **kwargs)

    return _wrapped


def _kernel_drive_pci(domains: Sequence[RegistryDomain]) -> List[str]:
    """Unique PCI BDFs of the domains' kernel-backend drives, in order (Lender drives stay on VFIO)."""
    return list(
        dict.fromkeys(
            drv.pci_bus_id for rd in domains if rd.storage_backend == "kernel" for drv in rd.drives if drv.pci_bus_id
        )
    )


def _drive_owner_errors(pci: List[str], registry: Registry, exclude: Collection[Tuple[str, str]] = ()) -> List[str]:
    """Errors for drives a registered domain uses, except the ``(config, domain)`` pairs in ``exclude``."""
    owner = {
        drv.pci_bus_id: d
        for d in registry.domains
        if (d.config, d.name) not in exclude
        for drv in d.drives
        if drv.pci_bus_id
    }
    return [
        f"drive {p} is used by domain {owner[p].name} of config '{owner[p].config}'; "
        f"stop it first ({reconcile_mod.stop_command(owner[p].config, [owner[p].name])})"
        for p in pci
        if p in owner
    ]


def _validate_and_gate(
    sel: config_mod.DomainSelection,
    inventory: Inventory,
    existing: Registry,
    result: ApplyResult,
    force: bool,
) -> bool:
    """Validate ``sel`` and refuse its blocked devices unless ``force``; False if apply must stop."""
    vres = config_mod.validate_config(sel, inventory=inventory, registry=existing)
    for w in vres.warnings:
        result.actions.append(f"warning: {w}")
    if not vres.ok:
        result.errors.extend(vres.errors)
        return False

    blocked = _blocked_selections(sel.scoped, inventory)
    if blocked and not force:
        result.errors.extend(blocked)
        result.errors.append("use --force to override device policy")
        return False
    for b in blocked:  # forced through: record for the audit trail
        result.actions.append(f"warning: {b} (overridden by --force)")
    return True


def _drive_holder_check(result: ApplyResult, pci: List[str], force: bool, include_retry_hint: bool = True) -> bool:
    """False if a drive to release is held open (or its use is unknown), unless ``force``.

    The unload script detaches a drive even while it is open. As non-root,
    ``fuser`` cannot see other users' processes, so this only adds a note.
    """
    holders = binding.drive_holders(pci)
    if os.geteuid() != 0:
        if holders:
            result.actions.append(
                f"note: cannot check whether drive(s) {', '.join(holders)} are in use without root; the real run checks"
            )
        return True
    ok = True
    for p, (dev, pids) in holders.items():
        if pids == []:
            continue  # idle
        if pids is None:
            what = "may be in use (cannot determine: fuser unavailable or failed)"
        else:
            what = "is held by " + ", ".join(f"pid {pid} ({binding.process_name(pid)})" for pid in pids)
        desc = f"drive {p} ({dev or 'no /dev node'}) {what}"
        if force:
            result.actions.append(f"warning: releasing {desc} (--force)")
        else:
            result.errors.append(f"{desc}; stop it first, or re-run with --force" if include_retry_hint else desc)
            ok = False
    return ok


def _module_up_targets(domains: Sequence[RegistryDomain], inventory: Inventory) -> Tuple[List[str], List[str]]:
    """``(all kernel drives of the domains, those not yet on unvme)`` -- what :func:`_module_up` binds."""
    drive_by_pci = {d.pci_bus_id: d for d in inventory.drives if d.pci_bus_id}
    all_pci = _kernel_drive_pci(domains)
    return all_pci, [p for p in all_pci if getattr(drive_by_pci.get(p), "driver", None) != "unvme"]


def _module_down_targets(
    config_name: str, config: Optional[Config] = None, domains: Optional[Sequence[str]] = None
) -> List[str]:
    """The kernel drives of ``domains`` (``None``: all) in ``config``, or in the stored config without one.

    Raises ``ValueError`` for a drive with no PCI address rather than leave it bound.
    """
    records = build_registry_domains(
        config_mod.select_domains(config or store_mod.load(config_name), domains), inventory_mod.collect_inventory()
    )
    unresolved = [
        f"domain {rd.name}: drive {drv.serial or '(no serial)'} cannot be resolved to a PCI address"
        for rd in records
        if rd.storage_backend == "kernel"
        for drv in rd.drives
        if not drv.pci_bus_id
    ]
    if unresolved:
        raise ValueError("; ".join(unresolved) + " (is the drive present and visible in 'scadactl inventory'?)")
    return _kernel_drive_pci(records)


def _module_up(
    result: ApplyResult, scope: str, all_pci: List[str], targets: List[str], dry_run: bool
) -> Tuple[binding.BindResult, bool]:
    """Bind ``targets`` to unvme: the ``apply --module-only`` step, also run by ``apply``.

    ``all_pci, targets`` come from :func:`_module_up_targets`; ``scope`` names
    the target in messages. Returns ``(bind result, ok)``.
    """
    for p in all_pci:
        if p not in targets:
            result.actions.append(f"drive {p}: already bound to unvme; skipping")
    if not all_pci:
        result.actions.append(f"{scope}: no kernel-backend drives selected; nothing to bind")
        return binding.BindResult(returncode=0), True
    if not targets:
        result.actions.append(f"{scope}: all {len(all_pci)} drive(s) already bound to unvme; nothing to do")
        return binding.BindResult(returncode=0), True

    bres = binding.bind_drives(targets, dry_run=dry_run)
    result.actions.append(
        f"bind {len(targets)} drive(s) via {binding.load_script_path()} --non-interactive --print-result"
    )
    if dry_run:
        return bres, True
    for p in bres.bound_pci:
        result.actions.append(f"drive {p}: bound to unvme ({bres.unvme_by_pci.get(p, 'node unknown')})")
    if not bres.ok:
        result.errors.append(f"drive binding failed: {_fail_detail(bres)}")
        return bres, False
    # The load script exits 0 even if a drive failed to bind: check its BOUND set.
    missing = [p for p in targets if p not in set(bres.bound_pci)]
    if missing:
        result.errors.append(
            f"drive binding incomplete: {len(targets) - len(missing)} of "
            f"{len(targets)} drive(s) joined unvme; missing "
            f"{', '.join(missing)} (check dmesg / drive eligibility)"
        )
        return bres, False
    return bres, True


def _module_down(
    result: ApplyResult,
    scope: str,
    pci: Optional[List[str]],
    dry_run: bool,
    *,
    force: bool = False,
    running_pci: Sequence[str] = (),
    registered: Sequence[str] = (),
    include_retry_hint: bool = True,
) -> Tuple[binding.BindResult, bool]:
    """Release drives back to nvme: the ``stop --module-only`` step, also run by ``stop``.

    ``pci=None`` releases the whole host and unloads the module; ``scope`` names
    the target in messages. Held drives are refused unless ``force``;
    ``running_pci`` are held by our own servers in a dry run, so they are not
    checked. ``include_retry_hint=False`` (apply's rollback) leaves out the retry hints.
    Returns ``(unbind result, ok)``.
    """
    whole_host = pci is None
    if whole_host:
        # Run the script even with no drives found: it retries the drives it recorded.
        pci = list(dict.fromkeys([*binding.unvme_bound_pci(), *registered]))
        if not pci and not binding.loaded_unvme_modules() and not binding.unload_script_installed():
            # e.g. a Lender-only host, without the UNVMe runtime.
            result.actions.append(f"{scope}: no unvme drives, modules or unload script; nothing to unbind")
            return binding.BindResult(returncode=0), True
    elif not pci:
        result.actions.append(f"{scope}: no kernel-backend drives to release; nothing to unbind")
        return binding.BindResult(returncode=0), True

    if not _drive_holder_check(result, [p for p in pci if p not in running_pci], force, include_retry_hint):
        return binding.BindResult(returncode=0), False
    if whole_host:
        br = binding.unbind_all(pci, dry_run=dry_run)
        result.actions.append(f"full unbind + module unload ({len(pci)} drive(s))")
    else:
        br = binding.unbind_drives(pci, dry_run=dry_run)
        result.actions.append(f"unbind {len(pci)} drive(s) via {binding.unload_script_path()}")
    if dry_run:
        return br, True
    for p in br.released_pci:
        result.actions.append(f"drive {p}: released to nvme")
    if not br.ok:
        what = "full unbind/module unload" if whole_host else "drive release"
        result.errors.append(f"{what} failed: {_fail_detail(br)}")
        return br, False
    # The unload script ignores rmmod failures: confirm drives and modules ourselves.
    ok = True
    missing = [p for p in pci if p not in set(br.released_pci)]
    if missing:
        result.errors.append(
            f"drive release incomplete: {len(pci) - len(missing)} of "
            f"{len(pci)} drive(s) returned to nvme; still off nvme: "
            f"{', '.join(missing)} (see dmesg{'; re-run the stop to retry' if include_retry_hint else ''})"
        )
        ok = False
    if br.loaded_modules:
        hint = (
            "check for processes holding /dev/unvme*"
            if whole_host
            else "no unvme drives remain; retry with 'scadactl stop --module-only --all' or scada-unload-modules"
        )
        result.errors.append(f"module unload incomplete: {', '.join(br.loaded_modules)} still loaded ({hint})")
        ok = False
    return br, ok


@_host_locked
def apply_module_only(
    config: Union[Config, config_mod.DomainSelection],
    inventory: Inventory,
    dry_run: bool = False,
    force: bool = False,
) -> ApplyResult:
    """Bind the selected domains' drives to unvme and nothing else (no MPS, servers or registry)."""
    sel = config_mod.as_selection(config)
    config = sel.config
    result = ApplyResult(config=config.name, dry_run=dry_run)
    existing = registry_mod.read_registry()
    if not _validate_and_gate(sel, inventory, existing, result, force):
        return result
    all_pci, targets = _module_up_targets(build_registry_domains(sel.scoped, inventory), inventory)
    conflicts = _drive_owner_errors(all_pci, existing, {(config.name, d.name) for d in sel.scoped.domains})
    if conflicts:
        result.errors.extend(conflicts)
        result.errors.append("nothing bound")
        return result

    _module_up(result, f"config {config.name}", all_pci, targets, dry_run)
    return result


@_host_locked
def stop_module_only(
    config_name: Optional[str],
    dry_run: bool = False,
    force: bool = False,
    config: Optional[Config] = None,
    domains: Optional[Sequence[str]] = None,
) -> ApplyResult:
    """Release drives back to nvme and nothing else; refused while a target domain is registered.

    ``config_name=None`` releases every drive on the host. Otherwise it releases the
    drives of ``domains`` (see :func:`_stop_selection`), from ``config`` or the stored config.
    """
    result = ApplyResult(config=config_name or "(all)", dry_run=dry_run)
    existing = registry_mod.read_registry()
    domains = _stop_selection(config_name, domains, config, existing)
    owned = [
        d
        for d in existing.domains
        if (config_name is None or d.config == config_name) and (domains is None or d.name in domains)
    ]
    if owned:
        for d in owned:
            state = "running" if reconcile_mod._domain_alive(d) else "registered"
            result.errors.append(f"domain {d.name}: still {state}; use 'scadactl stop' instead of --module-only")
        result.errors.append("nothing unbound")
        return result
    if config_name is None:
        _module_down(result, "host", None, dry_run, force=force)
        return result

    try:
        pci = _module_down_targets(config_name, config, domains)
    except Exception as exc:  # noqa: BLE001 - report, don't guess drives
        result.errors.append(f"cannot determine drives of config '{config_name}': {exc}")
        return result
    # Refuse a drive any registered domain uses, even one of this config: an edited
    # file may give a running domain's drive to a selected one.
    conflicts = _drive_owner_errors(pci, existing)
    if conflicts:
        result.errors.extend(conflicts)
        result.errors.append("nothing unbound")
        return result
    _module_down(result, f"config {config_name}", pci, dry_run, force=force)
    return result


@_host_locked
def apply_config(
    config: Union[Config, config_mod.DomainSelection],
    inventory: Inventory,
    dry_run: bool = False,
    force: bool = False,
    on_startup_error: Optional[Callable[[str], None]] = None,
) -> ApplyResult:
    """Reconcile the host to ``config`` (or only a selection's domains) and publish the registry."""
    sel = config_mod.as_selection(config)
    config = sel.config
    result = ApplyResult(config=config.name, dry_run=dry_run)

    # 1) Validate and gate on device policy (shared with --module-only).
    existing = registry_mod.read_registry()
    if not _validate_and_gate(sel, inventory, existing, result, force):
        return result

    # 2) Reconcile the delta. Classify each selected domain against the registry
    # (the source of truth for what is managed) and inventory (actual host state).
    # A conflict with another active config, or an in-place change to this active
    # config, blocks the apply before any mutation; an unchanged re-apply is a
    # no-op.
    desired = build_registry_domains(config, inventory)
    plan = reconcile_mod.plan_reconciliation(sel, inventory, existing, desired)
    if not plan.ok:
        # Conflict with another active config, or an in-place change to this
        # active config -- refuse before touching anything.
        result.errors.extend(plan.errors)
        return result
    for dp in plan.domains:
        for reason in dp.reasons:
            result.actions.append(f"plan: {dp.name}: {reason}")
    if config.mps_enabled and not dry_run:
        error = mps.compatibility_error(config.mps_multiuser)
        if error:
            result.errors.append(error)
            return result
    if not plan.actionable():
        if sel.partial:
            names = ", ".join(dp.name for dp in plan.domains)
            result.actions.append(f"domain(s) {names} of config {config.name} already running; nothing to do")
        else:
            result.actions.append(
                f"config {config.name} already reconciled; {len(plan.domains)} domain(s) running, nothing to do"
            )
        result.registry = existing
        return result

    actionable = {dp.name for dp in plan.actionable()}

    lender_sockets = {
        _storage_lender_socket(dom, config)
        for dom in config.domains
        if dom.name in actionable and dom.storage_backend == "lender"
    }
    unavailable_lender_sockets = sorted(sock for sock in lender_sockets if not lender.is_unix_socket(sock))
    if unavailable_lender_sockets:
        detail = ", ".join(unavailable_lender_sockets)
        if dry_run:
            result.actions.append(
                "preflight: Storage Lender endpoint(s) unavailable or not Unix sockets (would fail apply): " + detail
            )
        else:
            result.errors.append(
                "Storage Lender endpoint unavailable or not a Unix socket: "
                + detail
                + "; start storage-lender-server or set STORAGE_LENDER_SOCKET"
            )
            return result

    # Track this invocation's side effects so a failure can be rolled back.
    launched: List[RegistryDomain] = []  # domains (re)built OK here
    release_pci: List[str] = []  # drives THIS apply bound
    started_mps = False  # True only if THIS apply started MPS

    # 3) Bind the drives of the domains that need work (the `apply --module-only` step).
    unvme_by_pci: dict = {}
    all_pci, targets = _module_up_targets([rd for rd in desired if rd.name in actionable], inventory)
    bind_res, bind_ok = _module_up(result, f"config {config.name}", all_pci, targets, dry_run)
    if not dry_run:
        # Only what the load script confirmed (BOUND): a drive it refused for
        # safety (e.g. mounted) is still on nvme and must not be unbound.
        release_pci = list(bind_res.bound_pci)
    if not bind_ok:
        return _fail_with_rollback(result, config, launched, release_pci, started_mps=started_mps)
    if not dry_run:
        # Already-bound drives (self-heal, adopted) get their node from sysfs.
        unvme_by_pci = {**_recover_unvme_mapping(inventory), **(bind_res.unvme_by_pci or {})}
    reg_domains = build_registry_domains(config, inventory, unvme_by_pci)
    # A drive with no node would be left out of its launch (a dry run binds nothing).
    unmapped = [
        drv.pci_bus_id or drv.serial
        for rd in reg_domains
        if rd.name in actionable and rd.storage_backend == "kernel"
        for drv in rd.drives
        if not drv.unvme_device
    ]
    if unmapped and not dry_run:
        result.errors.append(
            f"cannot find the /dev/unvme node of drive(s) {', '.join(unmapped)} (see 'scadactl doctor')"
        )
        return _fail_with_rollback(result, config, launched, release_pci, started_mps=started_mps)

    # 4) Start MPS if requested. Record whether we actually brought it up (it was
    # not already running) so rollback stops only a daemon THIS apply started.
    if config.mps_enabled:
        mps_was_running = mps.is_running()
        mres = mps.start(dry_run=dry_run, multiuser=config.mps_multiuser)
        result.actions.append(f"ensure MPS via {' '.join(mps.start_command(config.mps_multiuser))}")
        if not dry_run and not mres.ok:
            result.errors.append(f"MPS start failed: {_fail_detail(mres)}")
            return _fail_with_rollback(result, config, launched, release_pci, started_mps=started_mps)
        if not dry_run and mres.ok and not mps_was_running:
            started_mps = True

    # 5) (Re)launch only the domains that need it. The others keep their registry
    # record, if any, so a partial reconcile never drops a live domain.
    recorded = {d.name: d for d in existing.domains if d.config == config.name}
    publish_domains: List[RegistryDomain] = []
    for dom, rd in zip(config.domains, reg_domains):
        if dom.name not in actionable:
            if dom.name in recorded:
                publish_domains.append(recorded[dom.name])  # keep it untouched
            continue
        prior_socket_signature = _socket_signature(rd.socket)
        if rd.storage_backend == "kernel":
            storage_devices = [d.unvme_device for d in rd.drives if d.unvme_device]
            # Dry-run deliberately skips binding, so no /dev/unvmeN mapping
            # exists yet. Preserve a useful plan by showing the stable BDFs;
            # a real apply continues to require the recovered UNVMe mapping.
            if dry_run and not storage_devices:
                storage_devices = [d.pci_bus_id for d in rd.drives if d.pci_bus_id]
        else:
            storage_devices = [d.pci_bus_id for d in rd.drives if d.pci_bus_id]
        launch_kwargs = dict(
            config=config.name,
            domain=dom.name,
            host_cuda_index=rd.host_cuda_visible_devices,
            unvme_devices=storage_devices,
            resolved_server_env=rd.server_env,
            profiler_socket=rd.profiler_socket,
            socket_group=dom.socket_group,
            dry_run=dry_run,
        )
        if rd.storage_backend == "lender":
            launch_kwargs["storage_backend"] = "lender"
        lres = launcher.launch_domain(**launch_kwargs)
        result.actions.append(
            f"launch domain {dom.name} (CUDA {rd.host_cuda_visible_devices}, "
            f"config '{lres.config_line}', log-dir {lres.log_dir})"
        )
        if not dry_run:
            if not lres.ok:
                error = f"domain {dom.name} launch failed: {_fail_detail(lres)}\n{lres.startup_log()}"
            else:
                rd.pid = lres.pid
                ready_timeout = _domain_ready_timeout()
                status = _wait_for_domain_socket(rd.socket, prior_socket_signature, ready_timeout, lres)
                if status == "exited":
                    error = f"domain {dom.name} server exited before becoming ready\n{lres.startup_log()}"
                    _remove_managed_profiler_socket(rd)
                else:
                    rd.healthy = status == "ready"
                    launched.append(rd)
                    error = None
                    if status == "timeout":
                        error = (
                            f"domain {dom.name} did not become ready within {ready_timeout:g}s: "
                            f"expected socket {rd.socket}; verify the selected "
                            f"{rd.storage_backend} backend and server package"
                        )
            if error is not None:
                result.errors.append(error)
                if on_startup_error is not None:
                    try:
                        on_startup_error(error)
                    except Exception:  # noqa: BLE001 - reporting must never prevent rollback
                        pass
                return _fail_with_rollback(result, config, launched, release_pci, started_mps=started_mps)
        publish_domains.append(rd)

    # 6) Publish the registry (reconcile this config's entries). The real write
    # does read + reconcile + write in one locked critical section (see
    # registry.update_registry) so a concurrent apply/stop cannot drop our
    # domains -- or have theirs dropped by us -- via a stale snapshot.
    def _publish(current):
        return registry_mod.reconcile_add_config(
            current,
            config.name,
            publish_domains,
            domain_groups=config.domain_groups,
            mps_enabled=config.mps_enabled,
            mps_multiuser=config.mps_multiuser,
        )

    try:
        if dry_run:
            result.registry = _publish(existing)
            result.actions.append(f"publish {registry_mod.registry_path()} (skipped: dry-run)")
        else:
            result.registry = registry_mod.update_registry(_publish)
            result.actions.append(f"published {registry_mod.registry_path()}")
    except Exception as exc:  # noqa: BLE001 - any publish failure after mutation must roll back
        # Drives/MPS/domains are already live by now. The publish can still fail --
        # a fresh-state cross-config domain-name collision re-checked inside the
        # lock, or a lock/open/write/fsync error -- so roll this invocation's
        # changes back rather than orphan live resources with no registry entry.
        # (Dry-run mutated nothing, so just report.)
        result.errors.append(str(exc))
        if dry_run:
            return result
        return _fail_with_rollback(result, config, launched, release_pci, started_mps=started_mps)
    return result


def _blocked_selections(config: Config, inventory: Inventory) -> List[str]:
    """Messages for any config-selected device the host policy blocks."""
    return [
        f"domain {domain}: {kind} {alias} is blocked by policy ({reason})"
        for domain, kind, alias, reason in config_mod.iter_blocked_selections(config, inventory)
    ]


def planned_commands(
    config: Union[Config, config_mod.DomainSelection],
    inventory: Optional[Inventory],
    module_only: bool = False,
) -> List[str]:
    """The backend commands apply would run for ``config`` or a selection, for ``--dry-run --commands``.

    Drives appear by PCI address, as apply passes them before binding gives them
    ``/dev/unvmeN`` paths; drives already on unvme are skipped. ``module_only``
    stops after the bind.

    The per-domain config is shown inline as ``--config <(echo '…')`` to convey
    its contents; apply writes that line to a temp file rather than running this
    string verbatim, so the output is illustrative, not copy-paste-runnable.
    """
    # A None inventory (best-effort load failed) still yields a usable preview:
    # identity resolution just returns nothing and drives are shown by PCI.
    inventory = inventory or Inventory()
    config = config_mod.as_selection(config).scoped
    cmds: List[str] = []
    reg_domains = build_registry_domains(config, inventory)
    _, targets = _module_up_targets(reg_domains, inventory)
    if targets:
        cmds.append(binding.bind_drives(targets, dry_run=True).stdout)
    if module_only:
        return cmds
    if config.mps_enabled:
        cmds.append(
            f"CUDA_MPS_PIPE_DIRECTORY={mps.pipe_directory()} "
            f"CUDA_MPS_LOG_DIRECTORY={mps.log_directory()} {' '.join(mps.start_command(config.mps_multiuser))}"
        )
    for dom, rd in zip(config.domains, reg_domains):
        log_dir = launcher.domain_log_dir(config.name, dom.name)
        config_line = launcher.build_config_line(rd.host_cuda_visible_devices, [d.pci_bus_id for d in rd.drives])
        env = dict(rd.server_env)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env_str = " ".join(f"{k}={v}" for k, v in env.items())
        group = f" --group {dom.socket_group}" if dom.socket_group else ""
        cmds.append(
            f"{env_str} {launcher.manage_script_path()} launch "
            f"--storage-backend {rd.storage_backend} "
            f"--domain-binary {launcher.domain_binary(rd.storage_backend)} "
            f"--config <(echo '{config_line}') --log-dir {log_dir}{group}"
        )
    return cmds


def _fail_detail(res) -> str:
    """Best-effort failure detail from a backend result.

    Backend scripts (e.g. scada-load-modules) often print their error to stdout
    rather than stderr, so surface whichever is non-empty, and always include the
    exit code so a silent non-zero return is never reported as a blank error.
    """
    stderr = (getattr(res, "stderr", "") or "").strip()
    stdout = (getattr(res, "stdout", "") or "").strip()
    detail = stderr or stdout or "(no output)"
    rc = getattr(res, "returncode", None)
    return f"{detail} [exit {rc}]" if rc is not None else detail


def _recover_unvme_mapping(inventory: Inventory) -> dict:
    """Recover drive-PCI -> /dev/unvmeN via the sysfs identity primary path.

    Falls back to an empty mapping (interim bootstrap would be used at the
    bind-site) when the driver-published sysfs attributes are absent.
    """
    mapping, _warnings = identity_mod.correlate_unvme_devices(inventory)
    by_pci: dict = {}
    for unvme_dev, drive in mapping.items():
        if drive.pci_bus_id:
            by_pci[drive.pci_bus_id] = unvme_dev
    return by_pci


def _rollback_side_effects(
    launched: List[RegistryDomain],
    release_pci: List[str],
    started_mps: bool = False,
) -> Tuple[List[str], List[RegistryDomain]]:
    """Best-effort undo of one apply, in reverse: stop the domains it launched,
    then MPS if it started it, then release only the drives it bound.

    Halts if a domain fails to stop, leaving MPS and the drives for ``stop``. A
    drive it cannot release is reported with the unload command. Returns
    ``(errors, still_running)``.
    """
    scratch = ApplyResult(config="rollback")  # keeps rollback errors apart from the apply's own
    still_running = [rd for rd in reversed(launched) if not _stop_domain(scratch, rd, dry_run=False)]
    if still_running:
        # Leave MPS and the drives alone; the caller records the still-running domains.
        return [f"rollback: {e}" for e in scratch.errors] + [
            f"rollback halted: {len(still_running)} domain(s) still running "
            f"({', '.join(rd.name for rd in still_running)}); left MPS and drive bindings intact rather "
            f"than releasing resources still in use -- resolve those processes, then "
            f"re-run 'scadactl stop' to finish the teardown"
        ], still_running
    if started_mps:
        mr = mps.stop(dry_run=False)
        if not mr.ok:
            scratch.errors.append(f"could not stop MPS: {_fail_detail(mr)}")
    if release_pci:
        # The `stop --module-only` step, without stop's retry hints.
        br, _ = _module_down(scratch, "rollback", release_pci, dry_run=False, include_retry_hint=False)
        left = [p for p in release_pci if p not in br.released_pci]
        if left:
            scratch.errors.append(
                f"drive(s) {', '.join(left)} not released; once nothing holds them, "
                f"run '{shlex.join([binding.unload_script_path(), *left])}'"
            )
    return [f"rollback: {e}" for e in scratch.errors], still_running


def _fail_with_rollback(
    result: ApplyResult,
    config: Config,
    launched: List[RegistryDomain],
    release_pci: List[str],
    started_mps: bool = False,
) -> ApplyResult:
    """Handle a post-mutation apply failure via rollback.

    The originating failure is already in ``result.errors``. Roll back this
    invocation's side effects best-effort; if the rollback is clean, leave the
    registry untouched (the host is back to its prior state). If the rollback is
    incomplete, persist a registry record of the domains we believe are still
    running so ``stop``/``doctor`` can finish the cleanup, and tell the operator
    how to rectify. Returns ``result``.
    """
    teardown_errors, still_running = _rollback_side_effects(launched, release_pci, started_mps=started_mps)
    if not teardown_errors:
        result.actions.append("rolled back all changes from this apply (host left unchanged)")
        return result

    # Rollback incomplete: report it and persist what is (believed to be) still
    # running so it is not orphaned/invisible. Record ONLY the domains we could
    # not stop -- the ones we did stop are gone and must not be re-recorded.
    result.errors.extend(teardown_errors)
    launched_names = {rd.name for rd in launched}
    if still_running:

        def _publish_residual(cur):
            # reconcile_add_config REPLACES this config's entries wholesale, so the
            # residual list must also carry the config's domains this apply never
            # touched (healthy no-op/self-heal siblings). Without them a partial
            # failure would delete a live domain's registry record, orphaning a
            # running server that 'stop --config' can then no longer find. Groups
            # come from the config for the same reason -- passing {} would wipe the
            # group map that client selection depends on.
            untouched = [d for d in cur.domains if d.config == config.name and d.name not in launched_names]
            return registry_mod.reconcile_add_config(
                cur,
                config.name,
                untouched + still_running,
                domain_groups=config.domain_groups,
                mps_enabled=config.mps_enabled,
                mps_multiuser=config.mps_multiuser,
            )

        try:
            result.registry = registry_mod.update_registry(_publish_residual)
            # Name only these: the config's other domains were running before this apply.
            result.actions.append(
                f"rollback incomplete: recorded {len(still_running)} still-running "
                f"domain(s) in {registry_mod.registry_path()}; run "
                f"'{reconcile_mod.stop_command(config.name, [rd.name for rd in still_running])}' "
                f"to retry cleanup or re-run apply"
            )
        except Exception as exc:  # noqa: BLE001 - best-effort persistence
            result.errors.append(f"could not persist residual registry: {exc}")
    else:
        result.actions.append(
            "rollback incomplete and no launched domains to record; resolve the rollback errors above"
        )
    return result


def _stop_domain(result: ApplyResult, d: RegistryDomain, dry_run: bool) -> bool:
    """Stop one registered domain's server and remove its profiler socket; False if the stop failed.

    A server already gone is not stopped again, so a rerun completes a partial teardown.
    """
    if dry_run or not d.pid or reconcile_mod._domain_alive(d):
        if d.storage_backend == "lender":
            lr = launcher.stop_domain(d.config, d.name, d.storage_backend, dry_run=dry_run)
        else:
            lr = launcher.stop_domain(d.config, d.name, dry_run=dry_run)
        if not dry_run and not lr.ok:
            result.errors.append(f"domain {d.name} (config {d.config}): stop failed: {_fail_detail(lr)}")
            return False
    if not dry_run and _remove_managed_profiler_socket(d):
        result.actions.append(f"removed stale profiler socket for {d.name}")
    return True


def _stop_selection(
    config_name: Optional[str],
    names: Optional[Sequence[str]],
    config: Optional[Config],
    registry: Registry,
) -> Optional[List[str]]:
    """The domains of ``config_name`` that ``names`` (``--domains``) select; None selects all.

    A name must be running in ``registry`` (read under the host lock) or be a domain
    of ``config`` (the stored config or ``-f FILE``); stop skips one that is not
    running. If neither knows any domain, the names pass through and stop reports
    the config as not active.

    Raises ``ValueError`` for an empty list or an unknown name.
    """
    config_mod.check_domain_names(names)
    if names is None:
        return None
    running = [d.name for d in registry.domains if d.config == config_name]
    known = [*running, *(d.name for d in config.domains)] if config is not None else running
    if not known:
        return list(dict.fromkeys(names))
    entry = next((c for c in registry.configs if c.name == config_name), None)
    groups = {**(config.domain_groups if config is not None else {}), **(entry.domain_groups if entry else {})}
    return config_mod.resolve_domains(config_name, names, known, groups)  # groups only for the hint


def _busy_domain_errors(domains: List[RegistryDomain]) -> List[str]:
    """Errors for domains with clients connected, or whose clients can't be counted."""
    errors: List[str] = []
    for d in domains:
        if d.pid and not reconcile_mod._domain_alive(d):
            continue  # nothing running, so no clients to disturb
        n = launcher.connected_clients(d.socket)
        if n is None:
            errors.append(f"domain {d.name}: cannot determine connected clients from /proc/net/unix")
        elif n:
            errors.append(f"domain {d.name}: {n} client(s) connected to {d.socket}")
    if errors:
        errors.append("nothing stopped; disconnect the clients, or re-run with --force")
    return errors


@_host_locked
def stop_config(
    config_name: str,
    dry_run: bool = False,
    force: bool = False,
    domains: Optional[Sequence[str]] = None,
    config: Optional[Config] = None,
) -> ApplyResult:
    """Stop one config's servers, then MPS, then release its drives (the ``stop --module-only`` step).

    ``domains`` (see :func:`_stop_selection`) limits the stop to those domains and
    skips any that is not running. A domain leaves the registry only once its server
    is stopped and its drives are released; otherwise it stays tracked so a rerun
    retries it.
    """
    result = ApplyResult(config=config_name, dry_run=dry_run)
    existing = registry_mod.read_registry()
    domains = _stop_selection(config_name, domains, config, existing)
    registered = [d for d in existing.domains if d.config == config_name]
    if not registered:
        result.actions.append(f"config {config_name} not active; nothing to stop")
        result.registry = existing
        return result
    registered_names = {d.name for d in registered}
    idle = [n for n in domains or [] if n not in registered_names]
    if idle:
        result.actions.append(f"domain(s) {', '.join(idle)} of config {config_name} not running; skipping")
    owned = [d for d in registered if domains is None or d.name in domains]
    if not owned:
        result.registry = existing
        return result

    def rerun(tracked: Sequence[str]) -> str:
        # Name only tracked domains: without a stored config, stop refuses one that is not running.
        return reconcile_mod.stop_command(config_name, tracked if domains is not None else None)

    if not force:
        busy = _busy_domain_errors(owned)
        if busy:
            result.errors.extend(busy)
            result.registry = existing
            return result

    # Read the stopped config's MPS flag before we mutate the registry, so we can
    # tear down the host-global MPS daemon if this was the last config using it.
    stopped_mps = any(c.mps_enabled for c in existing.configs if c.name == config_name)

    # 1) Stop the servers.
    stopped = [d for d in owned if _stop_domain(result, d, dry_run)]

    # 2) Stop MPS once all of this config's servers are down, if it needed MPS and
    # no other active config does. A failed MPS stop keeps the config tracked for
    # a retry.
    remaining_mps = any(c.mps_enabled for c in existing.configs if c.name != config_name)
    mps_ok = True
    if stopped_mps and len(stopped) == len(registered) and not remaining_mps:
        mr = mps.stop(dry_run=dry_run)
        if not dry_run and not mr.ok:
            result.errors.append(f"MPS stop failed: {_fail_detail(mr)}")
            result.actions.append(
                f"registry retained (MPS stop failed); re-run '{rerun([d.name for d in owned])}' to retry MPS cleanup"
            )
            mps_ok = False
        else:
            result.actions.append("stop MPS (last MPS-enabled config stopped)")

    # 3) Release the stopped domains' kernel drives (Lender keeps its VFIO binding).
    pci = _kernel_drive_pci(stopped)
    # A dry run has not stopped the servers, which still hold their drives.
    br, _ = _module_down(result, f"config {config_name}", pci, dry_run, force=force, running_pci=pci if dry_run else [])
    released = set(br.released_pci)
    removed = [(config_name, d.name) for d in stopped if released.issuperset(_kernel_drive_pci([d]))]

    # 4) Publish the registry without the torn-down domains. If the MPS stop failed,
    # keep them, so a rerun still finds the config and retries MPS.
    publish_removed = removed if mps_ok else []
    result.actions.append(f"stopped {len(removed)} of {len(owned)} domain(s) for config {config_name}")
    if len(removed) < len(owned):
        # The domains the registry keeps (all of them if the MPS stop failed).
        tracked = [d.name for d in owned if (config_name, d.name) not in publish_removed]
        result.actions.append(
            f"{len(tracked)} domain(s) still tracked (teardown incomplete: {', '.join(tracked)}); "
            f"re-run '{rerun(tracked)}' after resolving the errors above"
        )

    if dry_run:
        result.registry = registry_mod.reconcile_remove_domains(existing, publish_removed)
    else:
        # Locked read + reconcile + write so a concurrent writer isn't clobbered:
        # only the domains we tore down are removed from the latest on-disk state.
        result.registry = registry_mod.update_registry(
            lambda cur: registry_mod.reconcile_remove_domains(cur, publish_removed)
        )
    return result


@_host_locked
def stop_all(dry_run: bool = False, force: bool = False) -> ApplyResult:
    """Stop all servers, then MPS, then the ``stop --module-only --all`` step.

    MPS and the module are torn down only once every domain has stopped. A failed
    stop or teardown keeps the registry so a rerun retries it.
    """
    result = ApplyResult(config="(all)", dry_run=dry_run)
    existing = registry_mod.read_registry()

    if not force:
        busy = _busy_domain_errors(existing.domains)
        if busy:
            result.errors.extend(busy)
            result.registry = existing
            return result

    removed = [(d.config, d.name) for d in existing.domains if _stop_domain(result, d, dry_run)]
    failed = len(existing.domains) - len(removed)
    if existing.domains:
        result.actions.append(f"stopped {len(removed)} of {len(existing.domains)} domain(s)")

    if failed:
        # Some domains still running: skip the host-global unload/MPS stop
        # (unsafe while devices are in use) and keep the registry intact.
        result.errors.append(
            f"{failed} domain(s) still running; skipped module unload and "
            f"MPS stop -- re-run 'scadactl stop --all' after resolving the errors above"
        )
        result.registry = existing
        return result

    # Every domain stopped: MPS, then the `stop --module-only --all` step.
    unload_ok = True
    mps_ok = True
    if existing.active_configs:
        # Only quit the host-global MPS daemon if a managed config actually
        # enabled it; a non-MPS config must not disturb an MPS daemon that may
        # be serving unrelated workloads.
        if any(c.mps_enabled for c in existing.configs):
            mr = mps.stop(dry_run=dry_run)
            if not dry_run and not mr.ok:
                result.errors.append(f"MPS stop failed: {_fail_detail(mr)}")
                mps_ok = False
            else:
                result.actions.append("stop MPS")
    # Even with an empty registry: drives bound by `apply --module-only` are unregistered.
    registered = _kernel_drive_pci(existing.domains)
    # A dry run has not stopped the servers, which still hold the registered drives.
    _, unload_ok = _module_down(
        result, "host", None, dry_run, force=force, running_pci=registered if dry_run else [], registered=registered
    )

    if not unload_ok or not mps_ok:
        # Drives may still be bound and/or the MPS daemon may still be up; keep the
        # registry so the failed teardown stays tracked and a rerun retries it (the
        # already-dead domains are skipped on rerun, so it re-reaches this step).
        reason = "module unload failed" if not unload_ok else "MPS stop failed"
        result.actions.append(f"registry retained ({reason}); re-run 'scadactl stop --all'")
        result.registry = existing
        return result

    # Remove only the domains we stopped (locked read + reconcile + write), so a
    # config added by a concurrent apply is preserved rather than cleared.
    if dry_run:
        result.registry = registry_mod.reconcile_remove_domains(existing, removed)
    else:
        result.registry = registry_mod.update_registry(lambda cur: registry_mod.reconcile_remove_domains(cur, removed))
    return result
