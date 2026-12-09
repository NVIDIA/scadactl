# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Diagnostics: status, doctor, logs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from typing import Callable, List, NamedTuple, Optional, Tuple

from scadactl import checks
from scadactl import display
from scadactl import identity as identity_mod
from scadactl import checks_pci
from scadactl import registry as registry_mod
from scadactl.backend import launcher, lender
from scadactl.checks import Check, Status
from scadactl.models import Inventory, Registry


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #
def render_status(reg: Registry, details: bool = False) -> str:
    lines: List[str] = []
    lines.append(f"Configs: {', '.join(reg.active_configs) or '(none)'}")
    lines.append(f"Registry: {registry_mod.registry_path()}")
    lines.append("")
    if not reg.domains:
        lines.append("No active domains.")
        return "\n".join(lines)
    columns = [
        ("domain", 14),
        ("backend", 8),
        ("gpu", 6),
        ("gpu_uuid", 16),
        ("socket", 28),
        ("profiler", 12),
        ("drives", 16),
        ("status", 8),
    ]
    lines.extend(display.render_table(columns, []))
    for d in reg.domains:
        drives = ",".join(
            f"{os.path.basename(drv.unvme_device or drv.pci_bus_id or '')}/{drv.serial or ''}".strip("/")
            for drv in d.drives
        )
        status = "running" if d.healthy else "unknown"
        row = (
            d.name,
            d.storage_backend or "kernel",
            d.gpu_alias,
            d.gpu_uuid,
            d.socket,
            d.profiler_endpoint_mode,
            drives,
            status,
        )
        lines.extend(display.render_table(columns, [row])[1:])
        if details:
            lines.append(f"    socket_group={d.socket_group or '(root only)'}")
            lines.append(f"    profiler={d.profiler_endpoint_mode} {d.profiler_socket}")
            for k, v in d.server_env.items():
                lines.append(f"    env {k}={v}")
            lines.append(f"    config={d.config} pid={d.pid} cvd={d.host_cuda_visible_devices}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #
@dataclass
class DoctorReport:
    host_checks: List[Check] = field(default_factory=list)
    domain_checks: List[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True unless some check hard-failed; a WARN-level check doesn't count."""
        return all(c.status != Status.FAIL for c in self.host_checks + self.domain_checks)

    def to_dict(self) -> dict:
        return {
            "host_checks": [c.to_dict() for c in self.host_checks],
            "domain_checks": [c.to_dict() for c in self.domain_checks],
        }


def run_doctor(
    reg: Optional[Registry] = None,
    inventory: Optional[Inventory] = None,
    on_check: Optional[Callable[[Check, str], None]] = None,
    on_start: Optional[Callable[[str, str], None]] = None,
    on_progress: Optional[Callable[[str, str, str], None]] = None,
    on_section: Optional[Callable[[str], None]] = None,
) -> DoctorReport:
    """Run host + domain checks; cross-check registry vs live process state."""
    reg = reg if reg is not None else registry_mod.read_registry()
    report = DoctorReport()
    _section_lists = {"host": report.host_checks, "domain": report.domain_checks}

    def emit(check: Check, section: str) -> None:
        _section_lists[section].append(check)
        if on_check:
            on_check(check, section)

    # Host checks.
    if on_section:
        on_section("host")
    for check_id, spec in _CHECKS.items():
        if on_start:
            on_start(spec.name, "host")

        def progress(detail: str, name=spec.name) -> None:
            if on_progress:
                on_progress(name, "host", detail)

        emit(_run_check(check_id, on_bdf=progress), "host")

    # Domain checks (unvme verification reads the driver-published sysfs
    # identity directly, so no inventory is required).
    if on_section:
        on_section("domain")
    for d in reg.domains:
        if on_start:
            on_start(d.name, "domain")
        for check in _check_domain(d):
            emit(check, "domain")
    return report


def _resolve_ids(ids: str, valid_ids) -> Tuple[List[str], List[str]]:
    """Split ids (``"all"`` or a comma-separated list) into
    ``(known_ids, unknown_ids)`` against valid_ids."""
    valid = list(valid_ids)
    if ids.strip().lower() == "all":
        return valid, []
    requested = [i.strip() for i in ids.split(",") if i.strip()]
    known = [i for i in requested if i in valid]
    unknown = [i for i in requested if i not in valid]
    return known, unknown


def _fixable_ids() -> List[str]:
    return [check_id for check_id, spec in _CHECKS.items() if spec.fix_fn is not None]


def resolve_fix_ids(ids: str) -> Tuple[List[str], List[str]]:
    """Split a ``--fix`` value into ``(known_ids, unknown_ids)``.

    Unknown ids have no fix action at all, so the caller should treat that
    as a hard error rather than silently skipping them.
    """
    return _resolve_ids(ids, _fixable_ids())


def check_results_to_dict(results: List[Check]) -> dict:
    return {"host_checks": [c.to_dict() for c in results]}


def fix_results_to_dict(results: List[dict], dry_run: bool) -> dict:
    fixes = [
        {
            "id": r["id"],
            "name": r["name"],
            "status": r["status"].name,
            "commands": r["commands"],
            "detail": r["detail"],
        }
        for r in results
    ]
    return {"dry_run": dry_run, "fixes": fixes}


def run_check_ids(
    ids: List[str],
    on_start: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[str, str], None]] = None,
    on_result: Optional[Callable[[str, Check], None]] = None,
) -> List[Check]:
    """Run only the specific check(s) each id names, without a full doctor pass."""
    results: List[Check] = []
    for check_id in ids:
        if on_start:
            on_start(check_id)

        def progress(detail: str, cid=check_id) -> None:
            if on_progress:
                on_progress(cid, detail)

        check = _run_check(check_id, on_bdf=progress if on_progress else None)
        results.append(check)
        if on_result:
            on_result(check_id, check)
    return results


def run_fix_ids(
    ids: List[str],
    dry_run: bool = True,
    on_start: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[str, str], None]] = None,
    on_result: Optional[Callable[[dict], None]] = None,
) -> List[dict]:
    """Run (or preview) the fix for each requested id, without a full doctor pass."""
    results = []
    for fix_id in ids:
        if on_start:
            on_start(fix_id)

        def progress(detail: str, fid=fix_id) -> None:
            if on_progress:
                on_progress(fid, detail)

        check = _run_check(fix_id, on_bdf=progress if on_progress else None)

        if check.status == Status.OK:
            result = {
                "id": fix_id,
                "name": check.name,
                "commands": [],
                "status": Status.OK,
                "detail": "already OK, nothing to fix",
            }
            results.append(result)
            if on_result:
                on_result(result)
            continue
        if not check.fix_bdfs:
            result = {
                "id": fix_id,
                "name": check.name,
                "commands": [],
                "status": Status.FAIL,
                "detail": f"not auto-fixable: {check.fix}",
            }
            results.append(result)
            if on_result:
                on_result(result)
            continue
        fix_fn = _CHECKS[fix_id].fix_fn
        commands, ok, message = fix_fn(check.fix_bdfs, dry_run=dry_run)
        result = {
            "id": fix_id,
            "name": check.name,
            "commands": commands,
            "status": Status.OK if ok else Status.FAIL,
            "detail": message,
        }
        results.append(result)
        if on_result:
            on_result(result)
    return results


def _check_nvidia_smi() -> Check:
    from shutil import which

    method = "shutil.which('nvidia-smi') on PATH"
    if which("nvidia-smi"):
        return Check(Status.OK, "on PATH", method=method)
    return Check(
        Status.FAIL,
        "not found on PATH",
        method=method,
        fix="install the NVIDIA driver",
    )


_NVIDIA_PROC_VERSION = "/proc/driver/nvidia/version"


def _nvidia_driver_variant() -> Optional[Tuple[Status, str]]:
    """Return ``(status, method)`` for the installed ``nvidia`` kernel module
    (``Status.OK`` = open, ``Status.FAIL`` = proprietary), or ``None`` if the
    module can't be found at all.

    Prefers ``/proc/driver/nvidia/version`` (kernel reports "Open Kernel
    Module" when loaded) and falls back to ``modinfo nvidia``'s ``license:``
    field (MIT = open, NVIDIA = proprietary) when the module isn't loaded.
    """
    try:
        with open(_NVIDIA_PROC_VERSION) as f:
            content = f.read()
        if "NVRM version:" in content:
            is_open = "Open Kernel Module" in content
            return (Status.OK if is_open else Status.FAIL), f"cat {_NVIDIA_PROC_VERSION}"
    except OSError:
        pass

    from shutil import which

    modinfo = which("modinfo")
    if not modinfo:
        return None
    try:
        result = subprocess.run([modinfo, "nvidia"], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        if line.lower().startswith("license:"):
            is_open = "mit" in line.lower()
            return (Status.OK if is_open else Status.FAIL), "modinfo nvidia"
    return None


def _check_nvidia_driver_variant() -> Check:
    result = _nvidia_driver_variant()
    if result is None:
        return Check(Status.OK, "nvidia kernel module not found; skipping variant check")

    status, method = result
    detail = "open kernel module" if status == Status.OK else "proprietary (closed-source) kernel module"
    if status == Status.OK:
        return Check(Status.OK, detail, method=method)
    return Check(
        Status.FAIL,
        detail,
        method=method,
        fix=(
            "purge the proprietary driver and install the NVIDIA open driver variant, "
            "e.g. 'sudo apt purge nvidia*' then 'sudo apt install nvidia-driver-<ver>-open "
            "nvidia-dkms-<ver>-open'"
        ),
    )


def _check_unvme_module() -> Check:
    if all(d.storage_backend == "lender" for d in registry_mod.read_registry().domains):
        return Check(Status.OK, "no unvme domains configured")
    method = "/sys/class/unvme and /sys/module/unvme presence"
    if os.path.isdir("/sys/class/unvme") or os.path.exists("/sys/module/unvme"):
        return Check(Status.OK, "loaded", method=method)
    return Check(
        Status.FAIL,
        "not loaded",
        method=method,
        fix="run 'scadactl apply' or 'scada-load-modules' to bind drives",
    )


def _check_dmabuf() -> Check:
    method = "os.path.exists(/dev/udmabuf)"
    if os.path.exists("/dev/udmabuf"):
        return Check(Status.OK, "/dev/udmabuf present", method=method)
    return Check(
        Status.FAIL,
        "/dev/udmabuf missing",
        method=method,
        fix="enable dmabuf support in the kernel (CONFIG_DMABUF_*), required for the dmabuf-backed GPU buffer path",
    )


_NVME_SYSFS_CLASS = "/sys/class/nvme"
_NVME_NAMESPACE_RE = re.compile(r"^nvme\d+n\d+$")
_NVME_CONTROLLER_RE = re.compile(r"^nvme\d+$")
_NVME_SYSFS_SECTOR_BYTES = 512  # sysfs block size unit is always 512 bytes, regardless of LBA size
_NVME_DATA_UNIT_BYTES = 512_000  # NVMe spec fixed multiplier for data_units_*, not the LBA size
_NVME_PRECONDITIONING_WRITE_MULTIPLE = 2
_NVME_NEAR_EOL_PERCENT = 95


def _list_nvme_controllers() -> List[str]:
    """Kernel-bound NVMe controllers (``nvme0``, ``nvme1``, ...) still visible
    via sysfs. A drive scadactl has bound to UNVMe (or left bound to
    vfio-pci for Storage Lender) no longer appears here, so this only ever
    sees drives that haven't been applied yet, or that were released back
    to the kernel driver.
    """
    if not os.path.isdir(_NVME_SYSFS_CLASS):
        return []
    return sorted(name for name in os.listdir(_NVME_SYSFS_CLASS) if _NVME_CONTROLLER_RE.match(name))


def _nvme_capacity_bytes(device: str) -> Optional[int]:
    device_dir = os.path.join(_NVME_SYSFS_CLASS, device)
    try:
        entries = os.listdir(device_dir)
    except OSError:
        return None

    total_sectors = 0
    found = False
    for entry in entries:
        if not _NVME_NAMESPACE_RE.match(entry) or not entry.startswith(device):
            continue
        try:
            with open(os.path.join(device_dir, entry, "size")) as f:
                total_sectors += int(f.read().strip())
                found = True
        except (OSError, ValueError):
            continue
    return total_sectors * _NVME_SYSFS_SECTOR_BYTES if found else None


def _nvme_smart_log(nvme_cli: str, use_sudo: bool, device: str) -> Optional[dict]:
    result = checks.run(checks.sudo_wrap([nvme_cli, "smart-log", f"/dev/{device}", "-o", "json"], use_sudo))
    if result is None or result.returncode != 0:
        return None
    try:
        log = json.loads(result.stdout)
    except ValueError:
        return None
    if not isinstance(log, dict):
        return None

    def _field_int(*keys: str) -> Optional[int]:
        for key in keys:
            value = log.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        return None

    data_units_written = _field_int("data_units_written")
    return {
        "critical_warning": _field_int("critical_warning"),
        "percentage_used": _field_int("percent_used"),
        "media_errors": _field_int("media_errors"),
        "data_units_written_bytes": (
            data_units_written * _NVME_DATA_UNIT_BYTES if data_units_written is not None else None
        ),
    }


_NVME_SMART_METHOD = "nvme smart-log /dev/<device> on kernel-bound NVMe controllers (/sys/class/nvme/nvmeN)"


def _check_nvme_smart_health() -> Check:
    """SMART health across kernel-bound NVMe controllers: ``critical_warning``
    is a hard fault; media errors, near-end-of-life wear, and insufficient
    preconditioning write volume are reported but not distinguished from a
    hard fault since ``doctor`` has no separate advisory tier.
    """
    devices = _list_nvme_controllers()
    if not devices:
        return Check(
            Status.OK,
            "no kernel-bound NVMe controllers found (nothing to check)",
            method=_NVME_SMART_METHOD,
        )

    from shutil import which

    nvme_cli = which("nvme")
    if not nvme_cli:
        return Check(
            Status.FAIL,
            "nvme-cli not found on PATH; cannot read SMART health",
            method=_NVME_SMART_METHOD,
            fix="install nvme-cli (e.g. 'sudo apt install nvme-cli')",
        )

    use_sudo, unavailable = checks.resolve_sudo()
    if unavailable:
        return Check(
            Status.FAIL,
            "requires root or passwordless sudo to read the SMART log",
            method=_NVME_SMART_METHOD,
            fix="re-run as root, or configure passwordless sudo",
        )

    critical: List[str] = []
    concerning: List[str] = []
    unreadable: List[str] = []
    for device in devices:
        log = _nvme_smart_log(nvme_cli, use_sudo, device)
        if log is None:
            unreadable.append(device)
            continue
        if log["critical_warning"] not in (None, 0):
            critical.append(device)
            continue

        capacity = _nvme_capacity_bytes(device)
        written = log["data_units_written_bytes"]
        reasons: List[str] = []
        if log["media_errors"] not in (None, 0):
            reasons.append(f"media_errors={log['media_errors']}, unrecovered data integrity errors")
        if (log["percentage_used"] or 0) >= _NVME_NEAR_EOL_PERCENT:
            reasons.append(f"percent_used={log['percentage_used']}%, may be near EOL")
        if written is not None and capacity and written < _NVME_PRECONDITIONING_WRITE_MULTIPLE * capacity:
            reasons.append(f"only written {written / capacity:.2f}x capacity, may need preconditioning")
        if reasons:
            concerning.append(f"{device} ({'; '.join(reasons)})")

    if critical:
        return Check(
            Status.FAIL,
            f"critical_warning set on {', '.join(critical)}",
            method=_NVME_SMART_METHOD,
            fix="investigate immediately, run 'nvme smart-log /dev/<device>' and consider replacing the drive",
        )
    if unreadable:
        return Check(
            Status.FAIL,
            f"SMART log unreadable on {', '.join(unreadable)}",
            method=_NVME_SMART_METHOD,
            fix="run 'nvme smart-log /dev/<device>' to diagnose",
        )
    if concerning:
        return Check(
            Status.FAIL,
            "SMART health concerns on:\n" + ",\n".join(concerning),
            method=_NVME_SMART_METHOD,
            fix="run 'nvme smart-log /dev/<device>' to diagnose",
        )
    return Check(
        Status.OK,
        f"no SMART health concerns on {len(devices)} kernel-bound NVMe controller(s)",
        method=_NVME_SMART_METHOD,
    )


def _check_lender_socket(socket: str) -> Check:
    method = f"stat + SOCK check on {socket}"
    if lender.is_unix_socket(socket):
        return Check(Status.OK, socket, method=method)
    return Check(
        Status.FAIL,
        f"{socket} missing or not a Unix socket",
        method=method,
        fix="start the Storage Lender service, or set STORAGE_LENDER_SOCKET",
    )


def _check_lender_sockets() -> Check:
    """Check every Storage Lender socket the registry's lender domains use."""
    reg = registry_mod.read_registry()
    sockets = sorted(
        {
            d.server_env.get("STORAGE_LENDER_SOCKET", "/run/storage-lender/api.sock")
            for d in reg.domains
            if d.storage_backend == "lender"
        }
    )
    if not sockets:
        return Check(Status.OK, "no lender domains configured")
    method = "stat + SOCK check on each socket"
    bad = [s for s in sockets if _check_lender_socket(s).status != Status.OK]
    if not bad:
        return Check(Status.OK, ", ".join(sockets), method=method)
    return Check(
        Status.FAIL,
        "missing or not a Unix socket:\n" + "\n".join(bad),
        method=method,
        fix="start the Storage Lender service, or set STORAGE_LENDER_SOCKET",
    )


def _check_runtime_dir() -> Check:
    rt = registry_mod.runtime_dir()
    method = f"os.path.isdir({rt})"
    if os.path.isdir(rt):
        return Check(Status.OK, f"{rt} present", method=method)
    return Check(
        Status.FAIL,
        f"{rt} missing",
        method=method,
        fix="run 'scadactl apply' to create it",
    )


def _check_registry_present() -> Check:
    p = registry_mod.registry_path()
    method = f"os.path.exists({p})"
    if os.path.exists(p):
        return Check(Status.OK, "file present", method=method)
    return Check(
        Status.FAIL,
        f"{p} absent",
        method=method,
        fix="run 'scadactl apply'",
    )


# ids whose check function accepts an on_bdf progress callback.
_BDF_PROGRESS_IDS = {"pci-acs", "pci-ats", "pci-mrrs", "pci-relaxed-ordering", "pci-10bit-tags"}


class CheckSpec(NamedTuple):
    name: str  # display name, shown while the check runs
    check_fn: Callable[..., Check]
    fix_fn: Optional[Callable] = None


# id -> CheckSpec, listed in doctor's run order.
_CHECKS = {
    "nvidia-smi": CheckSpec("nvidia-smi", _check_nvidia_smi),
    "nvidia-driver-variant": CheckSpec("NVIDIA driver variant", _check_nvidia_driver_variant),
    "dmabuf": CheckSpec("dmabuf", _check_dmabuf),
    "nvme-smart": CheckSpec("NVMe SMART health", _check_nvme_smart_health),
    "unvme-module": CheckSpec("UNVMe module", _check_unvme_module),
    "lender-socket": CheckSpec("Storage Lender socket", _check_lender_sockets),
    "scada-runtime-dir": CheckSpec("runtime dir", _check_runtime_dir),
    "scada-registry": CheckSpec("SCADA registry", _check_registry_present),
    "iommu": CheckSpec("IOMMU", checks_pci.check_iommu),
    "pci-acs": CheckSpec("PCIe ACS (Access Control Services)", checks_pci.check_pci_acs, checks_pci.fix_pci_acs),
    "pci-ats": CheckSpec("PCIe ATS (Address Translation Services)", checks_pci.check_pci_ats, checks_pci.fix_pci_ats),
    "pci-mrrs": CheckSpec("PCIe MRRS (Max Read Request Size)", checks_pci.check_pci_mrrs, checks_pci.fix_pci_mrrs),
    "pci-relaxed-ordering": CheckSpec(
        "PCIe Relaxed Ordering", checks_pci.check_pci_relaxed_ordering, checks_pci.fix_pci_relaxed_ordering
    ),
    "pci-10bit-tags": CheckSpec("PCIe 10-bit Tags", checks_pci.check_pci_10bit_tags, checks_pci.fix_pci_10bit_tags),
    "pci-generation": CheckSpec("PCIe Generation", checks_pci.check_pci_generation),
    "pci-link-speed": CheckSpec("PCIe Link Speed", checks_pci.check_pci_link_speed),
    "pci-link-width": CheckSpec("PCIe Link Width", checks_pci.check_pci_link_width),
}


def _run_check(check_id: str, on_bdf: Optional[Callable[[str], None]] = None) -> Check:
    """Run the check registered under check_id and stamp its id on the result."""
    spec = _CHECKS[check_id]
    kwargs = {}
    if on_bdf is not None and check_id in _BDF_PROGRESS_IDS:
        kwargs["on_bdf"] = on_bdf
    check = spec.check_fn(**kwargs)
    check.id = check_id
    check.name = spec.name
    return check


def resolve_check_ids(ids: str) -> Tuple[List[str], List[str]]:
    """Split a ``--check`` value into ``(known_ids, unknown_ids)``, resolved
    against every id in ``_CHECKS`` (fixable or not).
    """
    return _resolve_ids(ids, _CHECKS)


def _check_domain(d) -> List[Check]:
    checks: List[Check] = []

    # Socket reachability.
    sock_ok = os.path.exists(d.socket)
    checks.append(
        Check(
            Status.OK if sock_ok else Status.FAIL,
            "reachable" if sock_ok else f"missing socket {d.socket}",
            fix="" if sock_ok else "run 'scadactl apply' to relaunch the domain",
            name=f"{d.name}: socket",
        )
    )

    # Cross-check registry pid vs live process state.
    if d.pid:
        alive = _pid_alive(d.pid)
        checks.append(
            Check(
                Status.OK if alive else Status.FAIL,
                f"pid {d.pid} running" if alive else f"pid {d.pid} not running (stale)",
                fix="" if alive else "run 'scadactl apply' to self-heal the dead domain",
                name=f"{d.name}: process",
            )
        )

    # Verify the live unvme mapping by reading the driver-published sysfs
    # identity on the bound device and comparing to the recorded registry
    # identity. This needs no pre-bind inventory -- once a drive is bound to
    # unvme it no longer appears in ``nvme list``, so a fresh inventory cannot
    # supply its serial; the sysfs ``serial``/``address`` attributes can.
    for drv in d.drives:
        if not drv.unvme_device:
            continue
        label = f"{d.name}: unvme {drv.unvme_device}"
        name = os.path.basename(drv.unvme_device)  # /dev/unvme1 -> unvme1
        ident = identity_mod.read_unvme_sysfs_identity(name)
        if not ident:
            checks.append(
                Check(
                    Status.FAIL,
                    "no sysfs identity on device (driver attributes absent?)",
                    fix="run 'scadactl apply' to re-reconcile the domain",
                    name=label,
                )
            )
            continue
        live_serial = ident.get("serial")
        live_bdf = ident.get("pci_bdf")
        if drv.serial and live_serial:
            ok = live_serial == drv.serial
            checks.append(
                Check(
                    Status.OK if ok else Status.FAIL,
                    "mapping verified" if ok else f"serial mismatch: registry {drv.serial} vs live {live_serial}",
                    fix="" if ok else "run 'scadactl apply' to re-reconcile the domain",
                    name=label,
                )
            )
        elif drv.pci_bus_id and live_bdf:
            ok = live_bdf == drv.pci_bus_id
            checks.append(
                Check(
                    Status.OK if ok else Status.FAIL,
                    "mapping verified (by pci_bdf)"
                    if ok
                    else f"pci_bdf mismatch: registry {drv.pci_bus_id} vs live {live_bdf}",
                    fix="" if ok else "run 'scadactl apply' to re-reconcile the domain",
                    name=label,
                )
            )
        else:
            checks.append(
                Check(
                    Status.FAIL,
                    "could not verify live mapping via sysfs identity",
                    fix="run 'scadactl apply' to re-reconcile the domain",
                    name=label,
                )
            )
    return checks


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists but we lack permission to signal it.
        return True
    except OSError:
        return False


_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_RESET = "\033[0m"
_CLEAR_LINE = "\r\033[2K"

_MARK_TEXT = {Status.OK: "OK", Status.WARN: "WARN", Status.FAIL: "FAIL"}
_MARK_COLOR = {Status.OK: _GREEN, Status.WARN: _YELLOW, Status.FAIL: _RED}

_BULLET_PREFIX = "         • "  # 9 spaces + bullet + space
_BULLET_LABEL_WIDTH = 14  # pads "checked via:"/"fix (manual):"/"fix (auto):" to one column
_BULLET_WRAP_WIDTH = 120  # total line width (prefix + label + text) before wrapping


def format_check_line(check: Check, colorize: bool = False) -> str:
    """Format one check as ``  [mark] name: detail``, mark left-aligned to 4 chars."""
    mark = _MARK_TEXT[check.status]
    if colorize:
        mark = f"{_MARK_COLOR[check.status]}{mark:<4}{_RESET}"
    else:
        mark = f"{mark:<4}"
    line = f"  [{mark}] {check.name}"
    if check.detail:
        line += f": {check.detail}"
    return line


def _wrap_with_prefix(prefix: str, indent_width: int, text: str) -> List[str]:
    """Wrap text after prefix, continuation lines indented to indent_width columns."""
    indent = " " * indent_width
    wrap_width = max(_BULLET_WRAP_WIDTH - indent_width, 20)
    # Honour explicit newlines in text (one list item per line), wrapping each line separately.
    wrapped = [w for line in text.split("\n") for w in (textwrap.wrap(line, width=wrap_width) or [""])]
    return [f"{prefix}{wrapped[0]}"] + [f"{indent}{w}" for w in wrapped[1:]]


def _format_bullet_lines(label: str, text: str) -> List[str]:
    """Format one ``{bullet} {label} {text}`` line."""
    prefix = f"{_BULLET_PREFIX}{label:<{_BULLET_LABEL_WIDTH}}"
    return _wrap_with_prefix(prefix, len(prefix), text)


def _format_check_detail_lines(check: Check, colorize: bool) -> List[str]:
    """Like ``format_check_line``, but wrapping ``detail`` onto indented continuation lines."""
    mark = _MARK_TEXT[check.status]
    if not check.detail:
        rendered_mark = f"{_MARK_COLOR[check.status]}{mark:<4}{_RESET}" if colorize else f"{mark:<4}"
        return [f"  [{rendered_mark}] {check.name}"]
    plain_prefix = f"  [{mark:<4}] {check.name}: "
    rendered_mark = f"{_MARK_COLOR[check.status]}{mark:<4}{_RESET}" if colorize else f"{mark:<4}"
    prefix = f"  [{rendered_mark}] {check.name}: "
    return _wrap_with_prefix(prefix, len(plain_prefix), check.detail)


def format_check_lines(check: Check, colorize: bool = False) -> List[str]:
    """Like ``format_check_line``, plus a ``checked via`` line and fix line(s) below."""
    lines = _format_check_detail_lines(check, colorize)
    if check.method:
        lines.extend(_format_bullet_lines("checked via:", check.method))
    if check.status != Status.OK and check.fix:
        lines.extend(_format_bullet_lines("fix (manual):", check.fix))
        if check.id in _fixable_ids() and check.fix_bdfs:
            lines.extend(_format_bullet_lines("fix (auto):", f"scadactl doctor --fix {check.id}"))
    return lines


def render_doctor(report: DoctorReport, colorize: bool = False) -> str:
    lines: List[str] = []
    lines.append("Host checks:")
    for c in report.host_checks:
        lines.extend(format_check_lines(c, colorize))
    lines.append("")
    lines.append("Domain checks:")
    if not report.domain_checks:
        lines.append("  (no active domains)")
    for c in report.domain_checks:
        lines.extend(format_check_lines(c, colorize))
    return "\n".join(lines)


def print_doctor_streaming(
    reg: Optional[Registry] = None,
    inventory: Optional[Inventory] = None,
    colorize: bool = False,
    interactive: bool = False,
    print_fn: Callable[[str], None] = print,
    write_fn: Callable[[str], None] = lambda s: (sys.stdout.write(s), sys.stdout.flush()),
) -> DoctorReport:
    """Run ``doctor`` checks, printing each line as soon as that check completes.

    When interactive is set, a transient ``checking <name>...`` line is
    written (no newline) before each check runs, then overwritten in place
    by that check's result line once it completes. This keeps the terminal
    showing what's currently being checked instead of sitting idle.
    """
    section_header = {"host": "Host checks:", "domain": "Domain checks:"}
    empty_placeholder = {"domain": "  (no active domains)"}
    printed_section = {"current": None}
    counts = {"host": 0, "domain": 0}

    def _finish_section(section: Optional[str]) -> None:
        """Print the empty-section placeholder for section if nothing landed in it."""
        if section is not None and counts[section] == 0 and section in empty_placeholder:
            print_fn(empty_placeholder[section])

    def ensure_section(section: str) -> None:
        if printed_section["current"] != section:
            if printed_section["current"] is not None:
                _finish_section(printed_section["current"])
                print_fn("")
            print_fn(section_header[section])
            printed_section["current"] = section

    def on_start(name: str, section: str) -> None:
        if not interactive:
            return
        ensure_section(section)
        write_fn(f"  checking {name}...")

    def on_progress(name: str, section: str, detail: str) -> None:
        if not interactive:
            return
        ensure_section(section)
        write_fn(_CLEAR_LINE)
        write_fn(f"  checking {name}... {detail}")

    def on_check(check: Check, section: str) -> None:
        ensure_section(section)
        counts[section] += 1
        if interactive:
            write_fn(_CLEAR_LINE)
        for line in format_check_lines(check, colorize):
            print_fn(line)

    def on_section(section: str) -> None:
        ensure_section(section)

    report = run_doctor(
        reg,
        inventory,
        on_check=on_check,
        on_start=on_start,
        on_progress=on_progress,
        on_section=on_section,
    )
    _finish_section(printed_section["current"])  # last section never saw a "next" transition
    return report


# --------------------------------------------------------------------------- #
# logs
# --------------------------------------------------------------------------- #
def collect_logs(reg: Registry, domain_names: Optional[List[str]] = None) -> dict:
    """Return a map of domain -> list of discovered per-domain log file paths."""
    out: dict = {}
    targets = reg.domains
    if domain_names:
        wanted = set(domain_names)
        targets = [d for d in reg.domains if d.name in wanted]
    for d in targets:
        log_dir = launcher.domain_log_dir(d.config, d.name)
        files: List[str] = []
        if os.path.isdir(log_dir):
            paths = [os.path.join(log_dir, fn) for fn in os.listdir(log_dir)]
            # Newest run first: log filenames are timestamped, so by mtime
            # (descending) the current run's logs lead the list.
            files = sorted(paths, key=lambda p: _safe_mtime(p), reverse=True)
        out[d.name] = files
    return out


def _safe_mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0
