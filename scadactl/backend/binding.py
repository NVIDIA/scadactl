# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wrap ``scada-load-modules`` / ``scada-unload-modules`` (drive bind/unbind).

These scripts already encode validated safety behavior (mount / RAID / LVM /
swap exclusion, rebind bookkeeping under ``/var/lib/scada/unbound-devices``).
This wrapper calls them; it never reimplements that logic and never modifies the
scripts.

The installed scripts provide these interfaces:

* ``scada-load-modules --non-interactive`` to bind unattended/idempotently,
  plus machine-readable output of the resulting bind set.
* ``scada-unload-modules`` accepting an explicit set of PCI addresses for a
  targeted unbind (so ``stop --config`` releases one config's drives while
  others keep running), only ``rmmod`` when no managed devices remain.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import stat
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from scadactl import identity

LOAD_SCRIPT = "/usr/sbin/scada-load-modules"
UNLOAD_SCRIPT = "/usr/sbin/scada-unload-modules"


def _resolve_script(default: str, env_override: Optional[str]) -> str:
    """Return an installed helper path or an explicit absolute override.

    ``scadactl`` is distributed independently of the SCADA source tree. A
    relative override would therefore be ambiguous and, for commands commonly
    run as root, unnecessarily risky.
    """
    value = os.environ.get(env_override) if env_override else None
    value = value or default
    if not os.path.isabs(value):
        name = env_override or "helper path"
        raise ValueError(f"{name} must be an absolute path: {value!r}")
    return value


def load_script_path() -> str:
    return _resolve_script(LOAD_SCRIPT, "SCADA_LOAD_SCRIPT")


def unload_script_path() -> str:
    return _resolve_script(UNLOAD_SCRIPT, "SCADA_UNLOAD_SCRIPT")


@dataclass
class BindResult:
    returncode: int
    bound_pci: List[str] = field(default_factory=list)
    unvme_by_pci: Dict[str, str] = field(default_factory=dict)
    released_pci: List[str] = field(default_factory=list)
    loaded_modules: List[str] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def _run(cmd: List[str], dry_run: bool) -> subprocess.CompletedProcess:
    if dry_run:
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def bind_drives(
    pci_addresses: List[str],
    dry_run: bool = False,
    non_interactive: bool = True,
) -> BindResult:
    """Bind the given PCI addresses to the unvme driver.

    Uses ``scada-load-modules --non-interactive --print-result`` so apply runs
    unattended and idempotently, preserving the script's safety checks, and so
    the script emits the machine-readable ``BOUND <pci> <unvmeN>`` lines this
    wrapper parses. ``dry_run`` returns the command that would run without
    executing it.
    """
    cmd = [load_script_path()]
    if non_interactive:
        cmd.append("--non-interactive")
    cmd.append("--print-result")
    cmd.extend(pci_addresses)
    if dry_run:
        return BindResult(returncode=0, bound_pci=list(pci_addresses), stdout=" ".join(cmd))
    proc = _run(cmd, dry_run=False)
    bound, unvme_by_pci = _parse_bound_set(proc.stdout)
    return BindResult(
        returncode=proc.returncode,
        # Report exactly what the script confirmed BOUND -- do NOT fall back to
        # the requested set. An empty bound set (the script emitted no BOUND
        # lines) must stay empty so apply's completeness check can distinguish
        # "nothing confirmed" from "all confirmed" (see apply.apply_config).
        bound_pci=bound,
        unvme_by_pci=unvme_by_pci,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def unbind_drives(
    pci_addresses: List[str],
    dry_run: bool = False,
) -> BindResult:
    """Targeted unbind of the given PCI addresses via ``scada-unload-modules``.

    Passing an explicit device set keeps other configs' bound drives intact;
    the script only ``rmmod``s when no managed devices remain.

    ``released_pci``: drives now on nvme. ``loaded_modules``: modules still
    loaded once no ``/dev/unvme*`` remains (the script ignores rmmod failures).
    """
    cmd = [unload_script_path()]
    cmd.extend(pci_addresses)
    if dry_run:
        return BindResult(returncode=0, released_pci=list(pci_addresses), stdout=" ".join(cmd))
    proc = _run(cmd, dry_run=False)
    return BindResult(
        returncode=proc.returncode,
        released_pci=[p for p in pci_addresses if _pci_driver(p) == "nvme"],
        loaded_modules=[] if _unvme_nodes_remain() else loaded_unvme_modules(),
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def unbind_all(pci_addresses: Sequence[str] = (), dry_run: bool = False) -> BindResult:
    """Full teardown + module unload (``stop --all`` path).

    The script's no-argument form only rebinds drives in its own bookkeeping, so
    ``pci_addresses`` (e.g. adopted drives) are released by PCI first; the unload
    runs only if that succeeds.
    """
    cmds = ([[unload_script_path(), *pci_addresses]] if pci_addresses else []) + [[unload_script_path()]]
    if dry_run:
        return BindResult(returncode=0, released_pci=list(pci_addresses), stdout=" && ".join(" ".join(c) for c in cmds))
    returncode, stdout, stderr = 0, [], []
    for cmd in cmds:
        proc = _run(cmd, dry_run=False)
        stdout.append(proc.stdout)
        stderr.append(proc.stderr)
        returncode = proc.returncode
        if returncode != 0:
            break  # a drive did not return to nvme: do not rmmod underneath it
    return BindResult(
        returncode=returncode,
        released_pci=[p for p in pci_addresses if _pci_driver(p) == "nvme"],
        loaded_modules=loaded_unvme_modules(),
        stdout="".join(stdout),
        stderr="".join(stderr),
    )


def _parse_bound_set(stdout: str) -> "tuple[List[str], Dict[str, str]]":
    """Parse the machine-readable bind set from scada-load-modules output.

    With ``--print-result``, the script emits ``BOUND <pci> <unvmeN>`` lines
    (the node given bare, e.g. ``unvme3``). We parse those defensively into
    both the bound-pci list and a pci -> ``/dev/<node>`` map. Both remain empty
    if no bindings are confirmed; callers must not assume the request succeeded.
    """
    bound: List[str] = []
    unvme_by_pci: Dict[str, str] = {}
    for line in stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0] == "BOUND":
            pci = parts[1]
            bound.append(pci)
            if len(parts) >= 3:
                node = parts[2]
                unvme_by_pci[pci] = node if node.startswith("/dev/") else f"/dev/{node}"
    return bound, unvme_by_pci


def unvme_bound_pci() -> List[str]:
    """PCI BDFs currently bound to the unvme driver, from sysfs."""
    return sorted(os.path.basename(p) for p in glob.glob("/sys/bus/pci/drivers/unvme/*:*"))


def unload_script_installed() -> bool:
    """True if ``scada-unload-modules`` is present (absent on a host without the UNVMe runtime)."""
    return os.path.isfile(unload_script_path())


def _pci_driver(pci: str) -> Optional[str]:
    """Driver a PCI device is bound to now (``None`` if unbound or unreadable)."""
    link = f"/sys/bus/pci/devices/{pci}/driver"
    if not os.path.islink(link):
        return None
    return os.path.basename(os.path.realpath(link))


def loaded_unvme_modules() -> List[str]:
    """UNVMe kernel modules currently loaded (``/sys/module`` spells ``unvme-pci`` as ``unvme_pci``)."""
    return [m for m in ("unvme_pci", "unvme") if os.path.isdir(f"/sys/module/{m}")]


def _unvme_nodes_remain() -> bool:
    """True while any ``/dev/unvme*`` character device exists (a drive is still bound)."""
    return any(_is_char_device(node) for node in identity.list_unvme_devices())


def drive_holders(pci_addresses: Sequence[str]) -> Dict[str, Tuple[Optional[str], Optional[List[int]]]]:
    """``{pci: (/dev/unvmeN, holder pids)}`` for the given drives still on unvme.

    Pids are ``None`` when unknown (no ``fuser``, a failed probe, or no ``/dev``
    node). Only meaningful as root.
    """
    nodes = {}  # pci -> /dev/unvmeN
    for name in identity.list_unvme_sysfs_names():
        pci = (identity.read_unvme_sysfs_identity(name) or {}).get("pci_bdf")
        if pci:
            nodes[pci] = f"/dev/{name}"
    out: Dict[str, Tuple[Optional[str], Optional[List[int]]]] = {}
    for pci in pci_addresses:
        if pci in nodes:
            out[pci] = (nodes[pci], holder_pids(nodes[pci]))
        elif _pci_driver(pci) == "unvme":
            out[pci] = (None, None)
    return out


def holder_pids(dev: str) -> Optional[List[int]]:
    """Pids holding ``dev`` open, via ``fuser``; ``None`` if unknown."""
    # fuser exits 1 for a missing node as for an idle one, so check the node exists.
    if shutil.which("fuser") is None or not _is_char_device(dev):
        return None
    try:
        proc = subprocess.run(["fuser", dev], capture_output=True, text=True, check=False)
    except OSError:
        return None
    pids = [int(p) for p in re.findall(r"\d+", proc.stdout)]
    if proc.returncode == 0 and pids:
        return pids
    if proc.returncode == 1 and not proc.stdout.strip() and not proc.stderr.strip():
        return []  # exists, nobody has it open
    return None


def _is_char_device(path: str) -> bool:
    try:
        return stat.S_ISCHR(os.stat(path).st_mode)
    except OSError:
        return False


def process_name(pid: int) -> str:
    """Short command name of ``pid`` (``?`` if it cannot be read)."""
    try:
        with open(f"/proc/{pid}/comm", encoding="utf-8") as f:
            return f.read().strip() or "?"
    except OSError:
        return "?"
