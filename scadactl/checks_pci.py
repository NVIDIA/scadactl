# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import re
from shutil import which
from typing import Callable, List, Optional, Tuple

from scadactl.checks import Check, Status
from scadactl.checks import has_passwordless_sudo as _has_passwordless_sudo
from scadactl.checks import resolve_sudo as _resolve_sudo
from scadactl.checks import run as _run
from scadactl.checks import sudo_wrap as _sudo_wrap

_SYS_IOMMU_GROUPS = "/sys/kernel/iommu_groups"
_SYS_IOMMU_DEVICES = "/sys/class/iommu"

# ATS Control Register, bit 15: Enable.
_ATS_ENABLE_BIT = 0x8000
# ACS Control Register, bits 2-3: P2P Request Redirect + P2P Completion
# Redirect, the bits that force P2P traffic upstream, breaking IOMMU-group
# passthrough isolation. Other ACS bits are left alone.
_ACS_P2P_REDIRECT_MASK = 0x000C

_IOMMU_METHOD = "sysfs /sys/kernel/iommu_groups/*/type"
_ACS_METHOD = (
    "setpci -s <bdf> ECAP_ACS+0x6.w on all lspci-discovered PCI BDFs, "
    "excluding empty PM-suspended bridges (ReqRedir/CmpltRedir bits, mask 0x000c)"
)
_ATS_METHOD = (
    "setpci -s <bdf> ECAP_ATS+0x6.w on all lspci-discovered PCI BDFs, "
    "excluding empty PM-suspended bridges (Enable bit, mask 0x8000)"
)

# CAP_EXP: Device Capabilities (+0x04), bits 2:0 = Max Payload Size
# Supported; Device Control (+0x08), bits 14:12 = Max Read Request Size.
# Same 0-5 encoding (128 << n bytes) on both. fix_pci_mrrs writes only the
# MRRS bits (mask 0x7000); the register's other bits (MPS, tags, ordering,
# AER) are left untouched to avoid desyncing fabric-wide MPS negotiation.
_MPS_SUPPORTED_MASK = 0x0007
_MRRS_MASK = 0x7000
_MRRS_SHIFT = 12
_MRRS_METHOD = (
    "setpci -s <bdf> CAP_EXP+0x04.l (Device Capabilities) and CAP_EXP+0x08.w "
    "(Device Control) on all lspci-discovered storage/network/display PCI "
    "endpoint BDFs (MRRS bits, mask 0x7000)"
)
# Header Type byte, config offset 0x0E; bits 6:0 (mask off bit 7, the
# multi-function flag): 0x00 = endpoint, 0x01 = PCI-to-PCI bridge/switch
# port, 0x02 = CardBus bridge.
_HEADER_TYPE_MASK = 0x7F
_HEADER_TYPE_ENDPOINT = 0x00

# Tuning checks (10-bit Tags, Relaxed Ordering) cover the same storage/network/
# display PCIe endpoints as MRRS; see the Grace I/O tuning guide:
# https://docs.nvidia.com/dccpu/grace-perf-tuning-guide/optimizing-io.html

# Device Control register, bit 4: Enable Relaxed Ordering.
_RELAXED_ORDERING_BIT = 0x0010
_RELAXED_ORDERING_METHOD = (
    "setpci -s <bdf> CAP_EXP+0x08.w (Device Control) on lspci-discovered "
    "storage/network/display PCI endpoint BDFs (Enable Relaxed Ordering bit 0x0010)"
)

# "Disabled" on the control bit could mean unsupported too, so check the
# capability bit first and only flag devices that support it but don't use it.
_TEN_BIT_TAG_REQ_SUPPORTED_BIT = 0x20000  # Device Capabilities 2, bit 17
_TEN_BIT_TAG_REQ_ENABLE_BIT = 0x1000  # Device Control 2, bit 12
_TEN_BIT_TAG_METHOD = (
    "setpci -s <bdf> CAP_EXP+0x24.l (Device Capabilities 2), CAP_EXP+0x28.w "
    "(Device Control 2) on lspci-discovered storage/network/display PCI endpoint "
    "BDFs (10-bit Tag Requester Enable bit 0x1000)"
)


_PCI_SYSFS_DEVICES = "/sys/bus/pci/devices"


class _PCIProbeError(Exception):
    """PCI discovery or a register read failed, rather than being unsupported."""


def _probe_failure(method: str, error: _PCIProbeError) -> Check:
    return Check(
        Status.FAIL,
        str(error),
        method=method,
        fix="install pciutils (lspci/setpci), check PCI access permissions, and retry",
    )


def _sysfs_bdf(bdf: str) -> str:
    """Normalize a possibly domain-less BDF (``lspci`` drops domain 0000) to sysfs's form."""
    return bdf if bdf.count(":") == 2 else f"0000:{bdf}"


def _display_bdf(bdf: str) -> str:
    """Drop the default 0000 domain, matching ``lspci``'s BDF form in other checks."""
    return bdf[5:] if bdf.startswith("0000:") else bdf


def _pci_device_label(bdf: str, use_sudo: bool = False) -> str:
    """``<bdf> [<device name>]`` from ``lspci -s``; just the BDF if lspci can't name it."""
    lspci = which("lspci") or "lspci"
    result = _run(_sudo_wrap([lspci, "-s", bdf], use_sudo))
    if result is None or result.returncode != 0:
        return bdf
    parts = result.stdout.strip().partition(" ")[2].partition(": ")  # drop BDF, then the class
    name = re.sub(r"\s*\(rev [0-9a-f]+\)$", "", parts[2]).strip()
    return f"{bdf} [{name}]" if name else bdf


def _join_lines(items: List[str]) -> str:
    """One item per line, comma-separated; check details put each device on its own line."""
    return ",\n".join(items)


def _join_labels(bdfs: List[str], use_sudo: bool) -> str:
    return _join_lines([_pci_device_label(bdf, use_sudo) for bdf in bdfs])


def _is_pci_runtime_suspended(bdf: str) -> bool:
    """True when sysfs reports the device parked in D3 by PCI runtime power management."""
    path = os.path.join(_PCI_SYSFS_DEVICES, _sysfs_bdf(bdf), "power", "runtime_status")
    try:
        with open(path) as f:
            return f.read().strip() == "suspended"
    except OSError:
        return False


def _all_pci_bdfs(use_sudo: bool) -> List[str]:
    """BDFs of every PCI device on the host."""
    lspci = which("lspci") or "lspci"
    result = _run(_sudo_wrap([lspci], use_sudo))
    if result is None or result.returncode != 0:
        raise _PCIProbeError("lspci failed; cannot discover PCI devices")
    return [line.split()[0] for line in result.stdout.strip().splitlines() if line]


def _live_iommu_state() -> Optional[str]:
    """Read the kernel's live per-group default domain type from sysfs.

    Returns ``None`` when no groups exist (nothing to read) or the file is
    unavailable.
    """
    if not os.path.isdir(_SYS_IOMMU_GROUPS):
        return None
    groups = os.listdir(_SYS_IOMMU_GROUPS)
    if not groups:
        return "off"

    types = set()
    for group in groups:
        type_path = os.path.join(_SYS_IOMMU_GROUPS, group, "type")
        try:
            with open(type_path) as f:
                types.add(f.read().strip())
        except OSError:
            continue

    if not types:
        return None
    if types == {"identity"}:
        return "passthrough"
    if "identity" in types:
        return "mixed (on + passthrough)"
    return "on"


def check_iommu() -> Check:
    """Fail unless IOMMU is fully on (not off, passthrough, mixed, or unclear)."""
    ngroups = 0
    if os.path.isdir(_SYS_IOMMU_GROUPS):
        ngroups = len(os.listdir(_SYS_IOMMU_GROUPS))
    ndevices = len(os.listdir(_SYS_IOMMU_DEVICES)) if os.path.isdir(_SYS_IOMMU_DEVICES) else 0

    live_state = _live_iommu_state()
    state = live_state if live_state is not None else "unclear"
    status = Status.OK if state == "on" else Status.FAIL

    detail = f"state={state} groups={ngroups} devices={ndevices}"
    fix = ""
    if status != Status.OK:
        detail += "; IOMMU must be fully on for safe device passthrough"
        fix = (
            "add 'intel_iommu=on' or 'amd_iommu=on' to the kernel cmdline, "
            "or to the network boot / provisioning kernel parameters, and reboot"
        )
    return Check(status, detail, method=_IOMMU_METHOD, fix=fix)


def check_pci_acs(on_bdf: Optional[Callable[[str], None]] = None) -> Check:
    """Report PCIe ACS state across all PCI devices (ECAP_ACS control register).

    When on_bdf is given, it's called with each BDF right before it's probed.
    """
    use_sudo, unavailable = _resolve_sudo()
    if unavailable:
        return Check(
            Status.FAIL,
            "requires root or passwordless sudo to read the ACS control register; skipped",
            method=_ACS_METHOD,
            fix="re-run as root, or configure passwordless sudo",
        )

    try:
        setpci = which("setpci") or "setpci"
        bdfs = _all_pci_bdfs(use_sudo)
        if not bdfs:
            return Check(Status.OK, "no PCI device(s) found", method=_ACS_METHOD)

        checked = 0
        enabled_on: List[str] = []
        for bdf in bdfs:
            if on_bdf:
                on_bdf(bdf)
            if _is_dead_bridge(setpci, bdf, use_sudo):
                continue
            value = _read_hex_reg(setpci, bdf, use_sudo, "ECAP_ACS+0x6.w")
            if value is None:
                continue  # not ACS-capable
            checked += 1
            if value & _ACS_P2P_REDIRECT_MASK:
                enabled_on.append(bdf)
    except _PCIProbeError as exc:
        return _probe_failure(_ACS_METHOD, exc)

    if enabled_on:
        return Check(
            Status.FAIL,
            f"ACS ReqRedir/CmpltRedir enabled on:\n{_join_labels(enabled_on, use_sudo)}\n"
            f"(Total {checked} ACS-capable PCI device(s) checked)",
            method=_ACS_METHOD,
            fix=(f"disable via 'setpci -s <bdf> ECAP_ACS+0x6.w=0000:000c' for each BDF above, or a BIOS setting"),
            fix_bdfs=enabled_on,
        )
    return Check(
        Status.OK,
        f"ReqRedir/CmpltRedir disabled (Total {checked} ACS-capable PCI device(s) checked)",
        method=_ACS_METHOD,
    )


def check_pci_ats(on_bdf: Optional[Callable[[str], None]] = None) -> Check:
    """Report PCIe ATS state across all PCI devices (ECAP_ATS control register).

    When on_bdf is given, it's called with each BDF right before it's probed.
    """
    use_sudo, unavailable = _resolve_sudo()
    if unavailable:
        return Check(
            Status.FAIL,
            "requires root or passwordless sudo to read the ATS control register; skipped",
            method=_ATS_METHOD,
            fix="re-run as root, or configure passwordless sudo",
        )

    try:
        setpci = which("setpci") or "setpci"
        bdfs = _all_pci_bdfs(use_sudo)
        if not bdfs:
            return Check(Status.OK, "no PCI device(s) found", method=_ATS_METHOD)

        capable: List[str] = []
        disabled_on: List[str] = []
        for bdf in bdfs:
            if on_bdf:
                on_bdf(bdf)
            if _is_dead_bridge(setpci, bdf, use_sudo):
                continue
            value = _read_hex_reg(setpci, bdf, use_sudo, "ECAP_ATS+0x6.w")
            if value is None:
                continue  # not ATS-capable
            capable.append(bdf)
            if not value & _ATS_ENABLE_BIT:
                disabled_on.append(bdf)
    except _PCIProbeError as exc:
        return _probe_failure(_ATS_METHOD, exc)

    if not capable:
        return Check(Status.OK, "no ATS-capable PCI device(s) found", method=_ATS_METHOD)
    if disabled_on:
        return Check(
            Status.FAIL,
            f"ATS disabled on:\n{_join_labels(disabled_on, use_sudo)}\n(Total {len(capable)} ATS-capable PCI device(s) checked)",
            method=_ATS_METHOD,
            fix=("enable via 'setpci -s <bdf> ECAP_ATS+0x6.w=8000:8000' for each BDF above, or a BIOS setting"),
            fix_bdfs=disabled_on,
        )
    return Check(
        Status.OK,
        f"ATS enabled (Total {len(capable)} ATS-capable PCI device(s) checked)",
        method=_ATS_METHOD,
    )


def _is_pci_endpoint(setpci: str, bdf: str, use_sudo: bool) -> bool:
    header_type = _read_hex_reg(setpci, bdf, use_sudo, "0E.b") & _HEADER_TYPE_MASK
    return header_type == _HEADER_TYPE_ENDPOINT


_PCI_REQUESTER_CLASSES = {0x01, 0x02, 0x03}  # storage, network, display/3D


def _is_pci_requester_class(setpci: str, bdf: str, use_sudo: bool) -> bool:
    base_class = _read_hex_reg(setpci, bdf, use_sudo, "0A.w") >> 8
    return base_class in _PCI_REQUESTER_CLASSES


def _read_hex_reg(setpci: str, bdf: str, use_sudo: bool, reg: str) -> Optional[int]:
    result = _run(_sudo_wrap([setpci, "-s", bdf, reg], use_sudo))
    if result is None:
        raise _PCIProbeError(f"setpci failed or timed out reading {reg} on {bdf}")
    if result.returncode != 0:
        # pciutils explicitly identifies absent capabilities. Other errors
        # (including permission failures) must not look like unsupported hardware.
        stderr = (result.stderr or "").lower()
        if reg.startswith(("CAP_", "ECAP_")) and (
            "not found - there are no capabilities with that id" in stderr or "does not have capability" in stderr
        ):
            return None
        raise _PCIProbeError(f"setpci failed reading {reg} on {bdf}")
    try:
        return int(result.stdout.strip(), 16)
    except ValueError:
        raise _PCIProbeError(f"setpci returned invalid data for {reg} on {bdf}")


def _read_mps_supported(setpci: str, bdf: str, use_sudo: bool) -> Optional[int]:
    value = _read_hex_reg(setpci, bdf, use_sudo, "CAP_EXP+0x04.l")
    return value & _MPS_SUPPORTED_MASK if value is not None else None


def _is_requester_endpoint(setpci: str, bdf: str, use_sudo: bool) -> bool:
    """True for a storage/network/display PCI endpoint (not a bridge/uncore function)."""
    return _is_pci_endpoint(setpci, bdf, use_sudo) is True and _is_pci_requester_class(setpci, bdf, use_sudo)


_BDF_DIR_RE = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$")
_MAX_PCI_TREE_DEPTH = 16  # generous bound on real PCI topology depth; guards any sysfs cycle


def _sysfs_children(bdf: str) -> List[str]:
    """Immediate child PCI device BDFs below bdf in sysfs, or ``[]`` if unknown."""
    try:
        real = os.path.realpath(os.path.join(_PCI_SYSFS_DEVICES, _sysfs_bdf(bdf)))
        return sorted(name for name in os.listdir(real) if _BDF_DIR_RE.match(name))
    except OSError:
        return []


def _bridge_subtree_has_endpoint(setpci: str, bdf: str, use_sudo: bool, _depth: int = 0) -> bool:
    """True if bdf itself, or anything below it, is a non-bridge PCI function.

    A bridge whose window is merely unconfigured (e.g. a BAR/MMIO allocation
    failure) while a real device is still enumerated below it still counts
    as "has an endpoint". Only a genuinely empty bridge chain is safe to skip.
    """
    if _depth > _MAX_PCI_TREE_DEPTH:
        return True  # fail open: don't claim "empty" on a subtree we gave up walking
    if _is_pci_endpoint(setpci, bdf, use_sudo):
        return True
    return any(_bridge_subtree_has_endpoint(setpci, child, use_sudo, _depth + 1) for child in _sysfs_children(bdf))


def _is_dead_bridge(setpci: str, bdf: str, use_sudo: bool) -> bool:
    """True when bdf is a PM-suspended bridge with no real endpoint anywhere below it."""
    if not _is_pci_runtime_suspended(bdf):
        return False
    return not _bridge_subtree_has_endpoint(setpci, bdf, use_sudo)


def check_pci_mrrs(on_bdf: Optional[Callable[[str], None]] = None) -> Check:
    """Report PCIe MRRS state across all PCI endpoint devices (GPUs, NVMe, NICs, ...).

    MRRS (Device Control, bits 14:12) should match the device's own Max
    Payload Size Supported (Device Capabilities, bits 2:0).

    When on_bdf is given, it's called with each BDF right before it's probed.
    """
    use_sudo, unavailable = _resolve_sudo()
    if unavailable:
        return Check(
            Status.FAIL,
            "requires root or passwordless sudo to read the Device Capabilities/Control registers; skipped",
            method=_MRRS_METHOD,
            fix="re-run as root, or configure passwordless sudo",
        )

    try:
        setpci = which("setpci") or "setpci"
        bdfs = _all_pci_bdfs(use_sudo)
        if not bdfs:
            return Check(Status.OK, "no PCI device(s) found", method=_MRRS_METHOD)

        capable = 0
        mismatched: List[str] = []
        for bdf in bdfs:
            if on_bdf:
                on_bdf(bdf)
            if _is_pci_endpoint(setpci, bdf, use_sudo) is not True:
                continue  # bridge/switch port
            if not _is_pci_requester_class(setpci, bdf, use_sudo):
                continue  # not storage/network/display, MRRS likely unwired here
            mps_supported = _read_mps_supported(setpci, bdf, use_sudo)
            if mps_supported is None:
                continue  # not PCIe-capable (no CAP_EXP)
            devctl = _read_hex_reg(setpci, bdf, use_sudo, "CAP_EXP+0x08.w")
            if devctl is None:
                continue
            mrrs = (devctl & _MRRS_MASK) >> _MRRS_SHIFT
            capable += 1
            if mrrs != mps_supported:
                mismatched.append(bdf)
    except _PCIProbeError as exc:
        return _probe_failure(_MRRS_METHOD, exc)

    if not capable:
        return Check(Status.OK, "no PCIe endpoint device(s) found", method=_MRRS_METHOD)
    if mismatched:
        return Check(
            Status.FAIL,
            f"MRRS doesn't match Max Payload Size Supported on:\n{_join_labels(mismatched, use_sudo)}\n"
            f"(Total {capable} storage/network/display PCIe endpoint(s) checked)",
            method=_MRRS_METHOD,
            fix=(
                "set MRRS to match Max Payload Size Supported via "
                "'setpci -s <bdf> CAP_EXP+0x08.w=<value>:7000' for each BDF above, "
                "or a BIOS setting"
            ),
            fix_bdfs=mismatched,
        )
    return Check(
        Status.OK,
        f"MRRS matches Max Payload Size Supported (Total {capable} storage/network/display PCIe endpoint(s) checked)",
        method=_MRRS_METHOD,
    )


def check_pci_relaxed_ordering(on_bdf: Optional[Callable[[str], None]] = None) -> Check:
    """Report Relaxed Ordering state on storage/network/display PCIe endpoints.

    A device which disables relaxed ordering is WARN.

    When on_bdf is given, it's called with each BDF right before it's probed.
    """
    use_sudo, unavailable = _resolve_sudo()
    if unavailable:
        return Check(
            Status.FAIL,
            "requires root or passwordless sudo to read the Device Control register; skipped",
            method=_RELAXED_ORDERING_METHOD,
            fix="re-run as root, or configure passwordless sudo",
        )

    try:
        setpci = which("setpci") or "setpci"
        bdfs = _all_pci_bdfs(use_sudo)
        if not bdfs:
            return Check(Status.OK, "no PCI device(s) found", method=_RELAXED_ORDERING_METHOD)

        relevant = 0
        ro_off: List[str] = []
        for bdf in bdfs:
            if on_bdf:
                on_bdf(bdf)
            if not _is_requester_endpoint(setpci, bdf, use_sudo):
                continue
            devctl = _read_hex_reg(setpci, bdf, use_sudo, "CAP_EXP+0x08.w")
            if devctl is None:
                continue  # not PCIe-capable (no CAP_EXP)
            relevant += 1
            if not (devctl & _RELAXED_ORDERING_BIT):
                ro_off.append(bdf)
    except _PCIProbeError as exc:
        return _probe_failure(_RELAXED_ORDERING_METHOD, exc)

    if relevant == 0:
        return Check(Status.OK, "no storage/network/display PCIe endpoint(s) found", method=_RELAXED_ORDERING_METHOD)

    if ro_off:
        return Check(
            Status.WARN,
            f"relaxed ordering disabled on:\n{_join_labels(ro_off, use_sudo)}\n"
            f"(Total {relevant} storage/network/display PCIe endpoint(s) checked)",
            method=_RELAXED_ORDERING_METHOD,
            fix="enable via 'setpci -s <bdf> CAP_EXP+0x08.w=0010:0010' for each BDF above",
            fix_bdfs=ro_off,
        )
    return Check(
        Status.OK,
        f"relaxed ordering enabled (Total {relevant} storage/network/display PCIe endpoint(s) checked)",
        method=_RELAXED_ORDERING_METHOD,
    )


def check_pci_10bit_tags(on_bdf: Optional[Callable[[str], None]] = None) -> Check:
    """Report 10-bit Tag Requester state on storage/network/display PCIe endpoints.

    A device which disables (but supports) 10-bit tags is WARN.

    When on_bdf is given, it's called with each BDF right before it's probed.
    """
    use_sudo, unavailable = _resolve_sudo()
    if unavailable:
        return Check(
            Status.FAIL,
            "requires root or passwordless sudo to read the Device Capabilities 2/Device Control 2 registers; skipped",
            method=_TEN_BIT_TAG_METHOD,
            fix="re-run as root, or configure passwordless sudo",
        )

    try:
        setpci = which("setpci") or "setpci"
        bdfs = _all_pci_bdfs(use_sudo)
        if not bdfs:
            return Check(Status.OK, "no PCI device(s) found", method=_TEN_BIT_TAG_METHOD)

        relevant = 0
        supported = 0
        tag_off: List[str] = []
        for bdf in bdfs:
            if on_bdf:
                on_bdf(bdf)
            if not _is_requester_endpoint(setpci, bdf, use_sudo):
                continue
            if _read_hex_reg(setpci, bdf, use_sudo, "CAP_EXP+0x08.w") is None:
                continue  # not PCIe-capable (no CAP_EXP)
            relevant += 1
            devcap2 = _read_hex_reg(setpci, bdf, use_sudo, "CAP_EXP+0x24.l")
            devctl2 = _read_hex_reg(setpci, bdf, use_sudo, "CAP_EXP+0x28.w")
            req_supported = devcap2 is not None and bool(devcap2 & _TEN_BIT_TAG_REQ_SUPPORTED_BIT)
            req_enabled = devctl2 is not None and bool(devctl2 & _TEN_BIT_TAG_REQ_ENABLE_BIT)
            if req_supported:
                supported += 1
                if not req_enabled:
                    tag_off.append(bdf)
    except _PCIProbeError as exc:
        return _probe_failure(_TEN_BIT_TAG_METHOD, exc)

    if relevant == 0:
        return Check(Status.OK, "no storage/network/display PCIe endpoint(s) found", method=_TEN_BIT_TAG_METHOD)

    if tag_off:
        return Check(
            Status.WARN,
            f"10-bit tags disabled (but supported) on:\n{_join_labels(tag_off, use_sudo)}\n"
            f"(Total {relevant} storage/network/display PCIe endpoint(s) checked)",
            method=_TEN_BIT_TAG_METHOD,
            fix="enable via 'setpci -s <bdf> CAP_EXP+0x28.w=1000:1000' for each BDF above",
            fix_bdfs=tag_off,
        )
    detail = (
        f"10-bit tags enabled on all {supported} supporting device(s)"
        if supported
        else "no device supports 10-bit tag requests"
    )
    return Check(
        Status.OK,
        f"{detail} (Total {relevant} storage/network/display PCIe endpoint(s) checked)",
        method=_TEN_BIT_TAG_METHOD,
    )


_GENERATION_METHOD = (
    "sysfs /sys/bus/pci/devices/<bdf>/{current_link_speed,max_link_speed}: current_link_speed "
    "of each NVIDIA GPU and NVMe device vs. the highest max_link_speed of any root port"
)
_NVIDIA_VENDOR_ID = 0x10DE
_PCI_CLASS_PCI_BRIDGE = 0x0604  # base+sub class: PCI-to-PCI bridge
_PCI_CLASS_DISPLAY = 0x03  # base class: display/3D controller
_PCI_CLASS_NVME = 0x0108  # base+sub class: NVM Express
# Link speed (GT/s) -> PCIe generation.
_LINK_SPEED_GEN = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6, 128.0: 7}


def _read_sysfs_attr(bdf: str, attr: str) -> Optional[str]:
    try:
        with open(os.path.join(_PCI_SYSFS_DEVICES, _sysfs_bdf(bdf), attr)) as f:
            return f.read().strip()
    except OSError:
        return None


def _link_gen(bdf: str, attr: str) -> Optional[int]:
    """PCIe generation from a sysfs link-speed attribute, or ``None`` if unreported."""
    raw = _read_sysfs_attr(bdf, attr)
    if not raw:
        return None
    try:
        return _LINK_SPEED_GEN.get(float(raw.split()[0]))
    except ValueError:
        return None


def _is_gpu_or_nvme(bdf: str) -> bool:
    try:
        pci_class = int(_read_sysfs_attr(bdf, "class") or "", 16)
        vendor = int(_read_sysfs_attr(bdf, "vendor") or "", 16)
    except ValueError:
        return False
    if (pci_class >> 8) == _PCI_CLASS_NVME:
        return True
    elif (pci_class >> 16) == _PCI_CLASS_DISPLAY and vendor == _NVIDIA_VENDOR_ID:
        return True
    return False


def _is_nvidia_gpu(bdf: str) -> bool:
    try:
        pci_class = int(_read_sysfs_attr(bdf, "class") or "", 16)
        vendor = int(_read_sysfs_attr(bdf, "vendor") or "", 16)
    except ValueError:
        return False
    return (pci_class >> 16) == _PCI_CLASS_DISPLAY and vendor == _NVIDIA_VENDOR_ID


def _c2c_attached_gpus(bdfs: List[str]) -> List[str]:
    """BDFs of GPUs attached over NVLink-C2C."""
    nvidia_smi = which("nvidia-smi")
    if not nvidia_smi:
        return []
    attached = []
    for bdf in bdfs:
        if not _is_nvidia_gpu(bdf):
            continue
        result = _run([nvidia_smi, "c2c", "-i", _sysfs_bdf(bdf), "-s"])
        if result is not None and result.returncode == 0 and "C2C Link" in result.stdout:
            attached.append(bdf)
    return attached


def _c2c_note(skipped: List[str]) -> str:
    """Detail suffix naming the C2C-attached GPUs left out of a link check, or ``""`` if none."""
    if not skipped:
        return ""
    labels = [_pci_device_label(_display_bdf(bdf)) for bdf in skipped]
    return f"\nSkipped C2C-attached GPU(s), PCIe link not applicable:\n{_join_lines(labels)}"


def _upstream_port(bdf: str) -> Optional[str]:
    """BDF of the bridge above bdf, or ``None`` if it hangs off the root complex."""
    try:
        real = os.path.realpath(os.path.join(_PCI_SYSFS_DEVICES, _sysfs_bdf(bdf)))
    except OSError:
        return None
    parent = os.path.basename(os.path.dirname(real))
    return parent if _BDF_DIR_RE.match(parent) else None


def _platform_gen(bdfs: List[str]) -> Optional[int]:
    """Highest max_link_speed generation among root ports, or ``None`` if none report one."""
    gens = []
    for bdf in bdfs:
        try:
            pci_class = int(_read_sysfs_attr(bdf, "class") or "", 16)
        except ValueError:
            continue
        if (pci_class >> 8) == _PCI_CLASS_PCI_BRIDGE and _upstream_port(bdf) is None:
            gen = _link_gen(bdf, "max_link_speed")
            if gen is not None:
                gens.append(gen)
    return max(gens, default=None)


def check_pci_generation() -> Check:
    """Warn when a GPU/NVMe device's PCIe generation differs from the platform's
    (the highest any root port supports).
    """
    try:
        bdfs = sorted(os.listdir(_PCI_SYSFS_DEVICES))
    except OSError:
        return Check(
            Status.WARN,
            f"cannot read {_PCI_SYSFS_DEVICES}; skipped",
            method=_GENERATION_METHOD,
        )

    platform = _platform_gen(bdfs)
    if platform is None:
        return Check(
            Status.OK,
            "platform PCIe version not reported by any root port; skipped",
            method=_GENERATION_METHOD,
        )

    checked = 0
    c2c = _c2c_attached_gpus(bdfs)
    skipped: List[str] = []
    mismatched: List[str] = []
    for bdf in bdfs:
        if not _is_gpu_or_nvme(bdf):
            continue
        if bdf in c2c:
            skipped.append(bdf)
            continue
        current = _link_gen(bdf, "current_link_speed")
        if current is None:
            continue  # link speed not reported
        checked += 1
        if current != platform:
            mismatched.append(f"{_pci_device_label(_display_bdf(bdf))} (Gen{current})")

    note = _c2c_note(skipped)
    if not checked:
        return Check(Status.OK, "no GPU/NVMe device(s) reporting link speed" + note, method=_GENERATION_METHOD)
    if mismatched:
        return Check(
            Status.WARN,
            f"platform is PCIe Gen{platform}, but link speed differs on:\n{_join_lines(mismatched)}\n"
            f"(Total {checked} GPU/NVMe device(s) checked){note}",
            method=_GENERATION_METHOD,
            fix="check the hardware specs for anomalies, or upgrade the hardware",
        )
    return Check(
        Status.OK,
        f"all GPU/NVMe links run at platform capability (PCIe Gen{platform}) (Total {checked} device(s) checked){note}",
        method=_GENERATION_METHOD,
    )


_LINK_SPEED_METHOD = (
    "sysfs /sys/bus/pci/devices/<bdf>/{current_link_speed,max_link_speed} of each NVIDIA GPU and NVMe device"
)


def check_pci_link_speed() -> Check:
    """Warn when a GPU/NVMe device's PCIe generation is below its own max."""
    try:
        bdfs = sorted(os.listdir(_PCI_SYSFS_DEVICES))
    except OSError:
        return Check(
            Status.WARN,
            f"cannot read {_PCI_SYSFS_DEVICES}; skipped",
            method=_LINK_SPEED_METHOD,
        )

    checked = 0
    c2c = _c2c_attached_gpus(bdfs)
    skipped: List[str] = []
    downtrained: List[str] = []
    for bdf in bdfs:
        if not _is_gpu_or_nvme(bdf):
            continue
        if bdf in c2c:
            skipped.append(bdf)
            continue
        current = _link_gen(bdf, "current_link_speed")
        maximum = _link_gen(bdf, "max_link_speed")
        if current is None or maximum is None:
            continue  # link speed not reported
        checked += 1
        if current < maximum:
            downtrained.append(
                f"{_pci_device_label(_display_bdf(bdf))} (current link Gen{current}, supports Gen{maximum})"
            )

    note = _c2c_note(skipped)
    if not checked:
        return Check(
            Status.OK,
            "no GPU/NVMe device(s) reporting link speed" + note,
            method=_LINK_SPEED_METHOD,
        )
    if downtrained:
        return Check(
            Status.WARN,
            f"link speed below device max on:\n{_join_lines(downtrained)}\n(Total {checked} GPU/NVMe device(s) checked){note}",
            method=_LINK_SPEED_METHOD,
            fix="check the BIOS PCIe link speed setting",
        )
    return Check(
        Status.OK,
        f"all GPU/NVMe links run at their device max speed (Total {checked} device(s) checked){note}",
        method=_LINK_SPEED_METHOD,
    )


_LINK_WIDTH_METHOD = (
    "sysfs /sys/bus/pci/devices/<bdf>/{current_link_width,max_link_width} of each NVIDIA GPU and NVMe device"
)


def _link_width(bdf: str, attr: str) -> Optional[int]:
    """Lane count from a sysfs link-width attribute, or ``None`` if unreported."""
    raw = _read_sysfs_attr(bdf, attr)
    try:
        width = int(raw) if raw else 0
    except ValueError:
        return None
    return width or None


def check_pci_link_width() -> Check:
    """Warn when a GPU/NVMe device's link width is below its own max."""
    try:
        bdfs = sorted(os.listdir(_PCI_SYSFS_DEVICES))
    except OSError:
        return Check(
            Status.WARN,
            f"cannot read {_PCI_SYSFS_DEVICES}; skipped",
            method=_LINK_WIDTH_METHOD,
        )

    checked = 0
    c2c = _c2c_attached_gpus(bdfs)
    skipped: List[str] = []
    narrowed: List[str] = []
    for bdf in bdfs:
        if not _is_gpu_or_nvme(bdf):
            continue
        if bdf in c2c:
            skipped.append(bdf)
            continue
        current = _link_width(bdf, "current_link_width")
        if current is None:
            continue
        maximum = _link_width(bdf, "max_link_width")
        if maximum is None:
            continue
        checked += 1
        if current < maximum:
            narrowed.append(f"{_pci_device_label(_display_bdf(bdf))} (current link x{current}, supports x{maximum})")

    note = _c2c_note(skipped)
    if not checked:
        return Check(Status.OK, "no GPU/NVMe device(s) reporting link width" + note, method=_LINK_WIDTH_METHOD)
    if narrowed:
        return Check(
            Status.WARN,
            f"link width below device max on:\n{_join_lines(narrowed)}\n(Total {checked} GPU/NVMe device(s) checked){note}",
            method=_LINK_WIDTH_METHOD,
            fix="check the BIOS PCIe link width setting",
        )
    return Check(
        Status.OK,
        f"all GPU/NVMe links run at their device max width (Total {checked} device(s) checked){note}",
        method=_LINK_WIDTH_METHOD,
    )


# --------------------------------------------------------------------------- #
# doctor --fix actions
# --------------------------------------------------------------------------- #
def _setpci_write_fix(bdfs: List[str], reg: str, value: str, dry_run: bool) -> Tuple[List[str], bool, str]:
    setpci = which("setpci") or "setpci"
    commands = [f"setpci -s {bdf} {reg}={value}" for bdf in bdfs]
    if dry_run:
        return commands, True, "dry-run: not executed"

    use_sudo, unavailable = _resolve_sudo()
    if unavailable:
        return commands, False, "requires root or passwordless sudo"
    for bdf in bdfs:
        result = _run(_sudo_wrap([setpci, "-s", bdf, f"{reg}={value}"], use_sudo))
        if result is None or result.returncode != 0:
            return commands, False, f"failed writing {reg} on {bdf}"
    return commands, True, f"{reg}={value} written on {len(bdfs)} device(s)"


def fix_pci_acs(bdfs: List[str], dry_run: bool = True) -> Tuple[List[str], bool, str]:
    """Clear ACS ReqRedir/CmpltRedir on each bdfs (masked write; other ACS bits
    untouched). Not persistent across reboot."""
    return _setpci_write_fix(bdfs, "ECAP_ACS+0x6.w", "0000:000c", dry_run)


def fix_pci_ats(bdfs: List[str], dry_run: bool = True) -> Tuple[List[str], bool, str]:
    """Enable ATS on each bdfs. Not persistent across reboot."""
    return _setpci_write_fix(bdfs, "ECAP_ATS+0x6.w", "8000:8000", dry_run)


def fix_pci_mrrs(bdfs: List[str], dry_run: bool = True) -> Tuple[List[str], bool, str]:
    """Set MRRS to match each device's own Max Payload Size Supported.

    Unlike ACS/ATS, the value to write differs per device, so even
    ``--dry-run`` must read registers to preview it. Not persistent across
    reboot.
    """
    setpci = which("setpci") or "setpci"
    use_sudo, unavailable = _resolve_sudo()
    if unavailable:
        return [], False, "requires root or passwordless sudo"

    commands: List[str] = []
    for bdf in bdfs:
        try:
            mps_supported = _read_mps_supported(setpci, bdf, use_sudo)
        except _PCIProbeError as exc:
            return commands, False, str(exc)
        if mps_supported is None:
            return commands, False, f"failed reading Device Capabilities on {bdf}"
        value = mps_supported << _MRRS_SHIFT
        commands.append(f"setpci -s {bdf} CAP_EXP+0x08.w={value:04x}:7000")

    if dry_run:
        return commands, True, "dry-run: not executed"

    for bdf, cmd in zip(bdfs, commands):
        reg_value = cmd.rsplit("=", 1)[1]
        result = _run(_sudo_wrap([setpci, "-s", bdf, f"CAP_EXP+0x08.w={reg_value}"], use_sudo))
        if result is None or result.returncode != 0:
            return commands, False, f"failed writing MRRS on {bdf}"
    return commands, True, f"MRRS set to match Max Payload Size Supported on {len(bdfs)} device(s)"


def fix_pci_relaxed_ordering(bdfs: List[str], dry_run: bool = True) -> Tuple[List[str], bool, str]:
    """Enable Relaxed Ordering on each bdfs (masked write; other Device
    Control bits untouched). Not persistent across reboot."""
    return _setpci_write_fix(bdfs, "CAP_EXP+0x08.w", "0010:0010", dry_run)


def fix_pci_10bit_tags(bdfs: List[str], dry_run: bool = True) -> Tuple[List[str], bool, str]:
    """Enable the 10-bit Tag Requester on each bdfs (masked write; other
    Device Control 2 bits untouched). A harmless no-op on a device that
    doesn't support 10-bit tags at all (an unimplemented read/write bit
    ignores the write). Not persistent across reboot."""
    return _setpci_write_fix(bdfs, "CAP_EXP+0x28.w", "1000:1000", dry_run)
