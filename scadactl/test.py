# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``scadactl test``: run benchmarks against a config's drives.

Two legs, each requiring the drive on a different driver:

* ``fio``   -- randread + seqread at bs=512 and bs=4096 (ioengine=io_uring;
  1M patterns are opt-in via ``fio-seqread1M`` / ``fio-randread1M``),
  against the drive on the kernel ``nvme`` driver.
* ``unvme`` -- ``sol_benchmark_bs256`` (qps=32, queue-size=512) at req-size=512
  and req-size=4096, against the drive bound to ``unvme``. ``sol_benchmark``
  requires ``queue-size >= 2 * BLOCKSIZE`` (a compile-time constant, detected
  from the binary itself via ``--help``); the default queue-size is computed
  from it.

Every drive's original driver is recorded before either leg runs and restored
afterward (even on failure), so a test run never leaves the host in a
different binding state than it found it. Drives targeted by a leg are tested
concurrently (one fio invocation with one fio job per drive per pattern; one
``sol_benchmark`` invocation per req-size pattern, with all target drives in
a domain) -- fio results are per-drive, but ``sol_benchmark``'s is a single
aggregate figure across all drives it was given, not a per-drive breakdown.
A domain's own req-size patterns run one at a time (they'd otherwise contend
for the same drives' queue pairs); different domains still run concurrently.

The ``sol_benchmark`` binary isn't built or shipped by this package (it's
source-distributed separately, see ``unvme-benchmark-src``); point
``SCADA_UNVME_BENCH`` at a locally built binary to run the ``unvme`` leg.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import csv
import datetime
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from scadactl import identity as identity_mod
from scadactl import inventory as inventory_mod
from scadactl import registry as registry_mod
from scadactl import models
from scadactl import store as store_mod
from scadactl.backend import binding, mps

MODES_IMPLEMENTED = ("fio", "unvme")
DEFAULT_MODES = ("fio", "unvme")

# Set by run_tests/run_scale_tests/run_cycle_tests's quiet= param (e.g. for --json,
# where stdout must be a single parseable blob, not interleaved with live progress).
_QUIET = False


def _progress(msg: str) -> None:
    """Print live progress, unless suppressed."""
    if not _QUIET:
        print(msg)
        sys.stdout.flush()


UNVME_QPS = 32
UNVME_REQ_SIZES = (512, 4096)
# Per-drive I/O op target for a fixed-iteration SOL run.
UNVME_TARGET_OPS_PER_DRIVE = 2_000_000
# (req size, short mode key); --modes accepts "unvme" or "unvme-<key>", e.g.
# "unvme-bsX_rs512" -- runs with the default qps/queue-size, "X" standing in
# for the binary's compile-time BLOCKSIZE (only known at run time; see
# _detect_blocksize). An explicit "unvme-bsA[_qpsB][_qsC]_rsD" is also
# accepted (see _parse_unvme_pattern): it asserts the binary is BLOCKSIZE=A,
# optionally overriding qps/queue-size with B/C, and errors out if the
# binary isn't actually compiled with BLOCKSIZE=A.
UNVME_MODE_KEYS = tuple((rs, f"bsX_rs{rs}") for rs in UNVME_REQ_SIZES)


@dataclass(frozen=True)
class UnvmeJob:
    req_size: int
    qps: int
    queue_size: Optional[int]  # None only if BLOCKSIZE couldn't be detected (dry-run gap)
    blocksize: Optional[int]  # None: no assertion to check; else errors if it doesn't match
    pattern: str  # display/label; "bsX_..._qsY_..." placeholder only if queue_size is None


def _default_unvme_job(req_size: int, blocksize: Optional[int]) -> UnvmeJob:
    """The default job for this req_size, fully resolved if ``blocksize`` is known.

    ``blocksize`` is the binary's own *detected* BLOCKSIZE (see _unvme_preflight), not a
    user assertion, so there's nothing to validate later -- the job's own ``blocksize`` field
    stays ``None``. Only ``None`` (BLOCKSIZE undetectable -- dry-run only) falls back to
    the "bsX_..._qsY_..." placeholder label, shown as-is for the rest of this run.
    """
    if blocksize is None:
        return UnvmeJob(
            req_size=req_size,
            qps=UNVME_QPS,
            queue_size=None,
            blocksize=None,
            pattern=f"bsX_qps{UNVME_QPS}_qsY_rs{req_size}",
        )
    queue_size = 2 * blocksize
    return UnvmeJob(
        req_size=req_size,
        qps=UNVME_QPS,
        queue_size=queue_size,
        blocksize=None,
        pattern=f"bs{blocksize}_qps{UNVME_QPS}_qs{queue_size}_rs{req_size}",
    )


_UNVME_PATTERN_RE = re.compile(r"^bs(\d+)(?:_qps(\d+))?(?:_qs(\d+))?_rs(\d+)$")


def _parse_unvme_pattern(token: str) -> Optional[UnvmeJob]:
    """An explicit ``bsA[_qpsB][_qsC]_rsD`` --modes token, or ``None`` if it doesn't match.

    ``bs``/``rs`` are required; ``qps``/``qs`` are independently optional overrides -- an
    omitted one defaults to the default qps / ``2 * A`` (the binary's own minimum for
    BLOCKSIZE=A), fully resolved here since A is already known from the token itself. The
    run still errors out if the binary isn't actually built with BLOCKSIZE=A.
    """
    m = _UNVME_PATTERN_RE.match(token)
    if not m:
        return None
    blocksize_s, qps_s, qs_s, req_size_s = m.groups()
    blocksize, req_size = int(blocksize_s), int(req_size_s)
    qps = int(qps_s) if qps_s is not None else UNVME_QPS
    queue_size = int(qs_s) if qs_s is not None else 2 * blocksize
    return UnvmeJob(
        req_size=req_size,
        qps=qps,
        queue_size=queue_size,
        blocksize=blocksize,
        pattern=f"bs{blocksize}_qps{qps}_qs{queue_size}_rs{req_size}",
    )


# (fio rw value, pattern name, bs); --modes accepts "fio" or "fio-<pattern>".
# Bare "fio" runs only FIO_DEFAULT_PATTERNS; the rest need an explicit "fio-<pattern>".
FIO_PATTERNS = (
    ("read", "seqread512", 512),
    ("randread", "randread512", 512),
    ("read", "seqread4K", 4096),
    ("randread", "randread4K", 4096),
    ("read", "seqread1M", 1024 * 1024),
    ("randread", "randread1M", 1024 * 1024),
)

FIO_DEFAULT_PATTERNS = ("seqread512", "randread512", "seqread4K", "randread4K")

FIO_IOENGINE = "io_uring"
FIO_IODEPTH = 32
FIO_IODEPTH_BY_PATTERN = {"randread512": 128, "seqread512": 128}
FIO_RUNTIME_SEC = 10
# Warm-up window excluded from reported stats; added on top of FIO_RUNTIME_SEC.
FIO_RAMP_SEC = 10
FIO_MAX_TOTAL_JOBS = os.cpu_count() or 1
FIO_MAX_JOBS_PER_DRIVE = 16
FIO_MAX_JOBS_BY_PATTERN = {"randread1M": 4, "seqread1M": 4}

# Settle time after starting MPS and after the benchmark exits.
SETTLE_SEC = 1

FIO_BIN = "fio"
# Kept, not cleaned up: worth more than the disk it costs after a multi-minute rebind run.
OUTPUT_DIR = os.path.join(tempfile.gettempdir(), "scadactl", "test")
# Shown in a dry-run's echoed command when SCADA_UNVME_BENCH isn't set.
SOL_BENCHMARK_BIN_PLACEHOLDER = "<sol_benchmark binary: set SCADA_UNVME_BENCH>"


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class FioJobResult:
    domain: str
    alias: Optional[str]
    pci_bus_id: str
    pattern: str  # "randread512" | "seqread512"
    iops: Optional[float] = None
    bandwidth_bytes_s: Optional[float] = None

    def to_dict(self) -> Dict:
        return {
            "domain": self.domain,
            "alias": self.alias,
            "pci_bus_id": self.pci_bus_id,
            "pattern": self.pattern,
            "iops": self.iops,
            "bandwidth_bytes_s": self.bandwidth_bytes_s,
        }


@dataclass
class UnvmeResult:
    domain: str = ""
    pattern: str = ""
    pci_bus_ids: List[str] = field(default_factory=list)
    aliases: List[str] = field(default_factory=list)
    iops: Optional[float] = None
    bandwidth_gb_s: Optional[float] = None

    def to_dict(self) -> Dict:
        return {
            "domain": self.domain,
            "pattern": self.pattern,
            "pci_bus_ids": list(self.pci_bus_ids),
            "aliases": list(self.aliases),
            "iops": self.iops,
            "bandwidth_gb_s": self.bandwidth_gb_s,
            "note": "aggregate across the domain's drives, not per-drive",
        }


@dataclass
class TestResult:
    config: str
    modes: List[str] = field(default_factory=list)
    dry_run: bool = False
    fio: List[FioJobResult] = field(default_factory=list)
    unvme: List[UnvmeResult] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> Dict:
        return {
            "config": self.config,
            "modes": list(self.modes),
            "dry_run": self.dry_run,
            "fio": [r.to_dict() for r in self.fio],
            "unvme": [u.to_dict() for u in self.unvme],
            "actions": list(self.actions),
            "errors": list(self.errors),
        }


@dataclass
class ScaleStepResult:
    n: int
    result: TestResult

    def to_dict(self) -> Dict:
        return {"n": self.n, "result": self.result.to_dict()}


@dataclass
class ScaleResult:
    config: str
    modes: List[str] = field(default_factory=list)
    dry_run: bool = False
    pool_size: int = 0
    max_n: int = 0
    steps: List[ScaleStepResult] = field(default_factory=list)
    aborted_at: Optional[int] = None
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and all(s.result.ok for s in self.steps)

    def to_dict(self) -> Dict:
        return {
            "config": self.config,
            "modes": list(self.modes),
            "dry_run": self.dry_run,
            "pool_size": self.pool_size,
            "max_n": self.max_n,
            "aborted_at": self.aborted_at,
            "steps": [s.to_dict() for s in self.steps],
            "errors": list(self.errors),
        }


@dataclass
class CycleStepResult:
    drive: "DriveTarget"
    result: TestResult

    def to_dict(self) -> Dict:
        return {
            "domain": self.drive.domain,
            "alias": self.drive.alias,
            "pci_bus_id": self.drive.pci_bus_id,
            "result": self.result.to_dict(),
        }


@dataclass
class CycleResult:
    config: str
    modes: List[str] = field(default_factory=list)
    dry_run: bool = False
    pool_size: int = 0
    steps: List[CycleStepResult] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and all(s.result.ok for s in self.steps)

    def to_dict(self) -> Dict:
        return {
            "config": self.config,
            "modes": list(self.modes),
            "dry_run": self.dry_run,
            "pool_size": self.pool_size,
            "steps": [s.to_dict() for s in self.steps],
            "errors": list(self.errors),
        }


@dataclass
class DriveTarget:
    domain: str
    gpu_uuid: Optional[str]
    alias: Optional[str]
    pci_bus_id: str
    kernel_device: Optional[str]  # /dev/nvmeXnY, best-effort


# --------------------------------------------------------------------------- #
# Target resolution
# --------------------------------------------------------------------------- #
def _resolve_targets(
    config_name: str, domain: Optional[str], drives: Optional[List[str]] = None
) -> "tuple[List[DriveTarget], List[str], List[str]]":
    """Kernel-backed drives for a config (optionally one domain), preferring the live
    registry and falling back to the stored config file if it was never applied.
    Lender/vfio drives are out of scope for fio/unvme and are reported as skipped.
    """
    reg = registry_mod.read_registry()
    owned = [d for d in reg.domains if d.config == config_name]
    errors: List[str] = []
    from_registry = bool(owned)
    if not owned:
        try:
            cfg = store_mod.load(config_name)
        except store_mod.StoreError as exc:
            return [], [], [str(exc)]
        owned = cfg.domains

    if domain:
        matched = [d for d in owned if d.name == domain]
        if not matched:
            names = ", ".join(d.name for d in owned) or "none"
            return [], [], [f"config {config_name} has no domain '{domain}' (domains: {names})"]
        owned = matched

    # Always live: the registry's alias is only what it was called at apply time.
    inv_by_pci = {d.pci_bus_id: d for d in inventory_mod.enumerate_drives() if d.pci_bus_id}

    targets: List[DriveTarget] = []
    skipped: List[str] = []
    for d in owned:
        if d.storage_backend != "kernel":
            skipped.append(f"domain {d.name}: storage_backend={d.storage_backend} not testable by fio/unvme, skipped")
            continue
        for drv in d.drives:
            if not drv.pci_bus_id:
                label = getattr(drv, "alias", None) or getattr(drv, "serial", None)
                skipped.append(f"domain {d.name}: drive {label} has no pci_bus_id, skipped")
                continue
            inv = inv_by_pci.get(drv.pci_bus_id)
            alias = inv.alias if inv else None
            if from_registry:
                kernel_device = drv.linux_device_before_bind
            else:
                kernel_device = inv.linux_device if inv and inv.driver == "nvme" else None
            targets.append(
                DriveTarget(
                    domain=d.name,
                    gpu_uuid=getattr(d, "gpu_uuid", None),
                    alias=alias,
                    pci_bus_id=drv.pci_bus_id,
                    kernel_device=kernel_device,
                )
            )
    if drives:
        inv = models.Inventory(gpus=[], drives=list(inv_by_pci.values()))
        target_pcis = {t.pci_bus_id for t in targets}
        wanted, bad = set(), []
        for token in drives:
            d = identity_mod.resolve_drive(inv, token)
            if d is None or not d.pci_bus_id:
                bad.append(token)
            elif d.pci_bus_id not in target_pcis:
                bad.append(f"{token} ({d.pci_bus_id})")
            else:
                wanted.add(d.pci_bus_id)
        if bad:
            in_config = sorted(f"{t.alias} ({t.pci_bus_id})" if t.alias else t.pci_bus_id for t in targets)
            return [], [], [f"drive(s) not in config {config_name}: {', '.join(bad)} (it has: {', '.join(in_config)})"]
        targets = [t for t in targets if t.pci_bus_id in wanted]
    return targets, skipped, errors


def _live_drivers(pci_addresses: List[str]) -> Dict[str, Optional[str]]:
    """Current live driver per PCI address, via ``inventory.enumerate_drives``."""
    by_pci = {d.pci_bus_id: d.driver for d in inventory_mod.enumerate_drives() if d.pci_bus_id}
    return {pci: by_pci.get(pci) for pci in pci_addresses}


def _refresh_identity(t: DriveTarget, driver: str) -> None:
    """Re-read a target's alias once bound to ``driver``; fio needs the path too."""
    for d in inventory_mod.enumerate_drives():
        if d.pci_bus_id == t.pci_bus_id and d.driver == driver:
            t.alias = d.alias or t.alias
            if driver == "nvme":
                t.kernel_device = d.linux_device or t.kernel_device
            return


# --------------------------------------------------------------------------- #
# Driver transitions
# --------------------------------------------------------------------------- #
class _SectionEcho:
    """Echo actions live, under a heading printed lazily on the first action."""

    def __init__(self, title: str) -> None:
        self.title = title
        self._opened = False

    def __call__(self, action: str) -> None:
        if not self._opened:
            _progress(self.title)
            self._opened = True
        _progress(action)


def _ensure_drivers(
    pcis: List[str],
    want: str,
    dry_run: bool,
    actions: List[str],
    errors: List[str],
    echo: Optional[_SectionEcho] = None,
) -> bool:
    """Move every ``pcis`` entry not already on driver ``want`` there, in one batch."""
    current = _live_drivers(pcis)
    need = [pci for pci in pcis if current.get(pci) != want]
    if not need:
        return True
    for pci in need:
        # Echoed ahead of the bind, not after: a rebind isn't instant.
        action = f"{pci}: {current.get(pci) or 'unknown'} -> {want}"
        if echo:
            echo(action)
        actions.append(action)
    res = (
        binding.bind_drives(need, dry_run=dry_run) if want == "unvme" else binding.unbind_drives(need, dry_run=dry_run)
    )
    if not dry_run and not res.ok:
        for pci in need:
            errors.append(f"{pci}: failed to switch to {want} driver: {res.stderr or res.stdout}")
        return False
    return True


def _restore_drivers(
    pcis: List[str],
    originals: Dict[str, Optional[str]],
    dry_run: bool,
    actions: List[str],
    errors: List[str],
    echo: Optional[_SectionEcho] = None,
) -> None:
    current = _live_drivers(pcis)
    to_restore: Dict[str, List[str]] = {"unvme": [], "nvme": []}
    for pci in pcis:
        original = originals.get(pci)
        if not original or current.get(pci) == original:
            continue
        if original not in ("unvme", "nvme"):
            errors.append(f"{pci}: cannot restore original driver {original} automatically")
            continue
        action = f"{pci}: {current.get(pci) or 'unknown'} -> {original}"
        if echo:
            echo(action)
        actions.append(action)
        to_restore[original].append(pci)
    for original, batch in to_restore.items():
        if not batch:
            continue
        res = (
            binding.bind_drives(batch, dry_run=dry_run)
            if original == "unvme"
            else binding.unbind_drives(batch, dry_run=dry_run)
        )
        if not dry_run and not res.ok:
            for pci in batch:
                errors.append(f"{pci}: failed to restore {original} driver: {res.stderr or res.stdout}")


# --------------------------------------------------------------------------- #
# fio leg
# --------------------------------------------------------------------------- #
def _output_path(name: str, ext: str = "json") -> str:
    """Timestamped path under OUTPUT_DIR; created on demand."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return os.path.join(OUTPUT_DIR, f"{stamp}-{name}.{ext}")


def mode_choices() -> List[str]:
    """Every advertised ``--modes`` token: each leg, and each of its short patterns."""
    return (
        list(MODES_IMPLEMENTED) + [f"fio-{p}" for _, p, _ in FIO_PATTERNS] + [f"unvme-{k}" for _, k in UNVME_MODE_KEYS]
    )


def _is_valid_mode(mode: str) -> bool:
    if mode in mode_choices():
        return True
    if mode.startswith("unvme-"):
        return _parse_unvme_pattern(mode[len("unvme-") :]) is not None
    return False


def _fio_wanted(modes: List[str]) -> bool:
    return "fio" in modes or any(f"fio-{p}" in modes for _, p, _ in FIO_PATTERNS)


def _unvme_wanted(modes: List[str]) -> bool:
    if "unvme" in modes:
        return True
    key_to_rs = {key: rs for rs, key in UNVME_MODE_KEYS}
    for m in modes:
        if not m.startswith("unvme-"):
            continue
        token = m[len("unvme-") :]
        if token in key_to_rs or _parse_unvme_pattern(token) is not None:
            return True
    return False


def _fio_preflight(modes: List[str]) -> Optional[str]:
    """``fio``-on-PATH error for these modes, or ``None`` if it's not wanted or is available."""
    if _fio_wanted(modes) and shutil.which(FIO_BIN) is None:
        return f"{FIO_BIN} not found on PATH; install fio to run the fio leg"
    return None


def _unvme_preflight(modes: List[str], dry_run: bool, errors: List[str]) -> "tuple[Optional[str], Optional[int]]":
    """``(sol_benchmark_bin, detected BLOCKSIZE)`` for these modes, checked/detected once
    up front -- so ``--scale``/``--cycle`` can detect BLOCKSIZE once instead of once per
    step. Both are ``None`` if unvme isn't wanted; BLOCKSIZE is also ``None`` if it
    couldn't be detected, which is only tolerated (no error appended) in dry-run.
    """
    if not _unvme_wanted(modes):
        return None, None
    sol_benchmark_bin = _sol_benchmark_bin_path()
    if sol_benchmark_bin is None:
        if not dry_run:
            errors.append(
                "SCADA_UNVME_BENCH not set; point it at a built sol_benchmark binary, "
                "e.g. /usr/src/unvme-benchmark-X/build/sol_benchmark, to run the unvme "
                "leg (see the unvme-benchmark-src package)"
            )
        return None, None
    if not os.path.isfile(sol_benchmark_bin):
        if not dry_run:
            errors.append(f"{sol_benchmark_bin}: not found")
            return None, None
        return sol_benchmark_bin, None
    blocksize = _detect_blocksize(sol_benchmark_bin)
    if blocksize is None and not dry_run:
        errors.append(
            f"{sol_benchmark_bin}: could not detect compile-time BLOCKSIZE from its "
            f"--help output; cannot determine --queue-size or validate patterns for the unvme leg"
        )
    return sol_benchmark_bin, blocksize


def _binding_scripts_preflight(modes: List[str], dry_run: bool) -> List[str]:
    """load/unload script errors, if either leg (both need bind/unbind) is wanted."""
    if dry_run or not (_fio_wanted(modes) or _unvme_wanted(modes)):
        return []
    missing = [
        script
        for script in (binding.load_script_path(), binding.unload_script_path())
        if not os.path.isfile(script) or not os.access(script, os.X_OK)
    ]
    if not missing:
        return []
    errors = [f"{script}: not found or not executable" for script in missing]
    errors.append(
        "install the unvme-dkms package (provides scada-load-modules / "
        "scada-unload-modules), or set SCADA_LOAD_SCRIPT / SCADA_UNLOAD_SCRIPT"
    )
    return errors


def _build_unvme_jobs(modes: List[str], blocksize: Optional[int]) -> "List[UnvmeJob]":
    """Every ``UnvmeJob`` these ``modes`` ask for, fully resolved against ``blocksize``
    (the binary's own detected BLOCKSIZE, or ``None`` -- see ``_unvme_preflight``)."""
    key_to_rs = {key: rs for rs, key in UNVME_MODE_KEYS}
    unvme_jobs: List[UnvmeJob] = []
    seen_patterns: "set[str]" = set()

    def _add(job: UnvmeJob) -> None:
        if job.pattern not in seen_patterns:
            seen_patterns.add(job.pattern)
            unvme_jobs.append(job)

    if "unvme" in modes:
        for rs, _ in UNVME_MODE_KEYS:
            _add(_default_unvme_job(rs, blocksize))
    for m in modes:
        if not m.startswith("unvme-"):
            continue
        token = m[len("unvme-") :]
        if token in key_to_rs:
            _add(_default_unvme_job(key_to_rs[token], blocksize))
            continue
        custom = _parse_unvme_pattern(token)
        if custom is not None:
            _add(custom)
    unvme_jobs.sort(key=lambda j: j.req_size)
    return unvme_jobs


def _echo_command(tool: str, cmd: List[str]) -> None:
    """Echo a benchmark invocation so a run can be reproduced by hand."""
    _progress(f"Running {tool}...")
    _progress(f"Command: {shlex.join(cmd)}")  # runs take tens of seconds; show the command now


def _fio_numjobs(n_drives: int, pattern: str = "") -> int:
    """Jobs per drive: an even CPU share, capped, at least 1."""
    cap = FIO_MAX_JOBS_BY_PATTERN.get(pattern, FIO_MAX_JOBS_PER_DRIVE)
    return max(1, min(FIO_MAX_TOTAL_JOBS // max(1, n_drives), cap))


def _run_fio(
    rw: str, pattern: str, bs: int, targets: List[DriveTarget], dry_run: bool
) -> "tuple[List[FioJobResult], List[str]]":
    """One fio invocation, one job per drive, run concurrently.

    Built as argv rather than a job file so it can be pasted into a shell to
    repeat a run; options before the first ``--name`` are global, after it
    attach to that job.
    """
    errors: List[str] = []
    numjobs = _fio_numjobs(len(targets), pattern)
    cmd = [
        FIO_BIN,
        f"--ioengine={FIO_IOENGINE}",
        f"--bs={bs}",
        "--direct=1",
        f"--iodepth={FIO_IODEPTH_BY_PATTERN.get(pattern, FIO_IODEPTH)}",
        f"--runtime={FIO_RUNTIME_SEC}",
        f"--ramp_time={FIO_RAMP_SEC}",
        "--time_based=1",
        f"--numjobs={numjobs}",
        "--group_reporting=1",
        f"--rw={rw}",  # global: every job in this invocation runs the same pattern
    ]
    if rw.startswith("rand"):
        cmd.append("--norandommap=1")
        cmd.append("--random_generator=tausworthe64")
    else:
        # Sequential jobs get disjoint slices
        cmd += [f"--size={100 // numjobs}%", f"--offset_increment={100 // numjobs}%"]
    section_by_name: Dict[str, DriveTarget] = {}
    for t in targets:
        # Dry run never rebinds, so a drive on unvme has no kernel path yet; name one anyway.
        device = t.kernel_device or (f"/dev/<nvme-{t.pci_bus_id}>" if dry_run else None)
        if not device:
            errors.append(f"{t.pci_bus_id}: no kernel device path resolved, fio skipped")
            continue
        name = f"{pattern}_{os.path.basename(device)}"  # job name, as it lands in fio's JSON keys
        section_by_name[name] = t
        # new_group: each drive gets its own reporting group, so group_reporting
        # aggregates per-drive without merging drives into one figure.
        cmd += [
            f"--name={name}",
            f"--filename={device}",
            "--new_group=1",
        ]
    if not section_by_name:
        return [], errors

    # --output keeps the JSON clean: fio prints advisory warnings to stdout too.
    out_path = os.path.join(OUTPUT_DIR, f"<timestamp>-{pattern}.json")
    if not dry_run:
        out_path = _output_path(pattern)
    cmd += ["--output-format=json", f"--output={out_path}"]
    _echo_command(f"fio ({pattern})", cmd)
    if dry_run:
        return [
            FioJobResult(
                domain=t.domain,
                alias=t.alias,
                pci_bus_id=t.pci_bus_id,
                pattern=pattern,
            )
            for t in section_by_name.values()
        ], errors

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        errors.append(f"fio ({pattern}): cannot run {FIO_BIN}: {exc}")
        return [], errors
    if proc.returncode != 0:
        errors.append(f"fio ({pattern}) failed: {proc.stderr or proc.stdout}")
        return [], errors
    try:
        with open(out_path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"fio ({pattern}): could not read JSON output: {exc}")
        return [], errors

    results: List[FioJobResult] = []
    for job_out in data.get("jobs", []):
        t = section_by_name.get(job_out.get("jobname"))
        if t is None:
            continue
        read = job_out.get("read", {})
        results.append(
            FioJobResult(
                domain=t.domain,
                alias=t.alias,
                pci_bus_id=t.pci_bus_id,
                pattern=pattern,
                iops=read.get("iops"),
                bandwidth_bytes_s=read.get("bw_bytes"),
            )
        )
    return results, errors


# --------------------------------------------------------------------------- #
# unvme leg
# --------------------------------------------------------------------------- #


def _sol_benchmark_bin_path() -> Optional[str]:
    """Absolute path to a locally built ``sol_benchmark`` binary, or ``None``.

    Not shipped by this package (see ``unvme-benchmark-src``), so
    ``SCADA_UNVME_BENCH`` must name an absolute path to a binary built from it.
    """
    override = os.environ.get("SCADA_UNVME_BENCH")
    if not override:
        return None
    if not os.path.isabs(override):
        raise ValueError(f"SCADA_UNVME_BENCH must be an absolute path: {override!r}")
    return override


_BLOCKSIZE_RE = re.compile(r"BLOCKSIZE=(\d+)")


def _detect_blocksize(sol_benchmark_bin: str) -> Optional[int]:
    """The binary's compile-time ``BLOCKSIZE``, read from its own ``--help`` output.

    ``sol_benchmark --help`` always prints ``BLOCKSIZE=<N> (compile-time)``, so this
    is a cheap, hardware-free way to tell which ``UNVME_BENCHMARK_BLOCKSIZE`` a
    given binary was built with. Returns ``None`` if it can't be determined
    (binary missing/unrunnable, or output doesn't match).
    """
    try:
        proc = subprocess.run([sol_benchmark_bin, "--help"], capture_output=True, text=True, check=False, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = _BLOCKSIZE_RE.search(proc.stdout + proc.stderr)
    return int(m.group(1)) if m else None


_UNVME_NUM_RE = re.compile(r"unvme(\d+)")


def _unvme_device_number(pci: str) -> Optional[str]:
    for d in inventory_mod.enumerate_drives():
        if d.pci_bus_id == pci and d.driver == "unvme" and d.linux_device:
            m = _UNVME_NUM_RE.search(d.linux_device)
            if m:
                return m.group(1)
    return None


def _mps_wanted(config_name: str) -> bool:
    """Does the config ask for MPS? Production runs the unvme path under it."""
    try:
        return store_mod.load(config_name).mps_enabled
    except store_mod.StoreError:
        reg = registry_mod.read_registry()
        return any(c.name == config_name and c.mps_enabled for c in reg.configs)


def _start_mps(dry_run: bool, errors: List[str]) -> bool:
    """Start MPS for the unvme leg; True only if we started it, so we stop it."""
    if mps.is_running():
        return False
    _progress("Starting MPS...")
    if dry_run:
        return False
    res = mps.start()
    if not res.ok:
        errors.append(f"could not start MPS: {res.stderr or res.stdout}")
        return False
    time.sleep(SETTLE_SEC)
    return True


def _cuda_env(targets: List[DriveTarget]) -> "tuple[Optional[Dict[str, str]], List[str]]":
    """Pin sol_benchmark to the domain's GPU; it always uses CUDA device 0."""
    uuids = {t.gpu_uuid for t in targets if t.gpu_uuid}
    if len(uuids) != 1:
        if len(uuids) > 1:
            _progress(f"note: targets span {len(uuids)} GPUs; unvme runs on the default CUDA device")
        return None, []
    uuid = uuids.pop()
    return {**os.environ, "CUDA_VISIBLE_DEVICES": uuid}, [f"CUDA_VISIBLE_DEVICES={uuid}"]


def _unvme_command(
    sol_benchmark_bin: str,
    device_nums: List[str],
    targets: List[DriveTarget],
    req_size: int,
    qps: int,
    queue_size,
):
    """(argv, env, echo-prefix) for one domain's sol_benchmark run."""
    env, prefix = _cuda_env(targets)
    target_ops = UNVME_TARGET_OPS_PER_DRIVE * len(device_nums)
    cmd = [
        sol_benchmark_bin,
        f"--devices={','.join(device_nums)}",
        f"--target-ops={target_ops}",
        f"--qps={qps}",
        f"--queue-size={queue_size}",
        f"--req-size={req_size}",
        "--format=csv",
    ]
    return cmd, env, prefix


def _parse_unvme_csv(domain: str, pattern: str, out: str, targets: List[DriveTarget]) -> Optional[UnvmeResult]:
    try:
        rows = list(csv.DictReader(io.StringIO(out)))
    except csv.Error:
        rows = []
    if not rows:
        return None
    row = rows[-1]

    def _f(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    return UnvmeResult(
        domain=domain,
        pattern=pattern,
        pci_bus_ids=[t.pci_bus_id for t in targets],
        aliases=[t.alias or "" for t in targets],
        iops=_f(row.get("iops")),
        bandwidth_gb_s=_f(row.get("bandwidth_gb_s")),
    )


def _save_output(path: str, content: str) -> None:
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        _progress(f"Output: {path}")
    except OSError as exc:
        _progress(f"warning: could not save output: {exc}")


def _validate_unvme_jobs(
    unvme_jobs: "List[UnvmeJob]", blocksize: Optional[int], sol_benchmark_bin: Optional[str], errors: List[str]
) -> "List[tuple[int, int, object, str]]":
    """Each job's (req_size, qps, queue_size, pattern) if it checks out, dropped (with an
    error) if it doesn't.

    Every job arrives already fully resolved (see ``_default_unvme_job``/
    ``_parse_unvme_pattern``); this only validates a custom pattern's asserted
    blocksize/queue-size against ``blocksize`` (the binary's real *detected* one -- see
    ``_unvme_preflight``), which wasn't known yet when the pattern was parsed.
    """
    validated = []
    for job in unvme_jobs:
        if job.blocksize is not None and blocksize is not None and job.blocksize != blocksize:
            errors.append(
                f"unvme pattern '{job.pattern}': {sol_benchmark_bin} is compiled with "
                f"BLOCKSIZE={blocksize}, not {job.blocksize}"
            )
            continue
        if job.blocksize is not None and blocksize is not None and job.queue_size < 2 * blocksize:
            errors.append(
                f"unvme pattern '{job.pattern}': queue-size {job.queue_size} is below the "
                f"minimum {2 * blocksize} required by {sol_benchmark_bin} (BLOCKSIZE={blocksize})"
            )
            continue
        queue_size = job.queue_size if job.queue_size is not None else "<queue-size: could not detect BLOCKSIZE>"
        validated.append((job.req_size, job.qps, queue_size, job.pattern))
    return validated


def _run_unvme(
    targets: List[DriveTarget],
    unvme_jobs: "List[UnvmeJob]",
    sol_benchmark_bin: Optional[str],
    blocksize: Optional[int],
    dry_run: bool,
) -> "tuple[List[UnvmeResult], List[str], List[str]]":
    """One sol_benchmark per (domain, req-size pattern).

    Domains run concurrently so a whole-config total reflects real contention
    for the host; a domain's own patterns run one at a time since concurrent
    invocations against the same drives would contend for the same queue pairs/DMA buffer.
    """
    actions: List[str] = []
    errors: List[str] = []
    resolved_jobs = _validate_unvme_jobs(unvme_jobs, blocksize, sol_benchmark_bin, errors)
    if not resolved_jobs:
        return [], actions, errors

    by_domain: Dict[str, List[DriveTarget]] = {}
    for t in targets:
        by_domain.setdefault(t.domain, []).append(t)

    if dry_run:
        results = []
        for domain, dts in by_domain.items():
            for req_size, qps, queue_size, pattern in resolved_jobs:
                placeholder_nums = [f"<unvme device #{i}>" for i in range(len(dts))]
                cmd, _, prefix = _unvme_command(
                    sol_benchmark_bin or SOL_BENCHMARK_BIN_PLACEHOLDER,
                    placeholder_nums,
                    dts,
                    req_size,
                    qps,
                    queue_size,
                )
                _echo_command(f"unvme ({pattern})", prefix + cmd)
                results.append(
                    UnvmeResult(
                        domain=domain,
                        pattern=pattern,
                        pci_bus_ids=[t.pci_bus_id for t in dts],
                        aliases=[t.alias or "" for t in dts],
                    )
                )
        return results, actions, errors

    domain_jobs = []
    for domain, dts in by_domain.items():
        device_nums = []
        for t in dts:
            num = _unvme_device_number(t.pci_bus_id)
            if num is None:
                errors.append(f"{t.pci_bus_id}: could not resolve unvme device number, skipped")
                continue
            device_nums.append(num)
        if not device_nums:
            continue
        domain_jobs.append((domain, dts, device_nums))
    if not domain_jobs:
        return [], actions, errors

    def _run_domain(job):
        domain, dts, device_nums = job
        out = []
        for req_size, qps, queue_size, pattern in resolved_jobs:
            cmd, env, prefix = _unvme_command(sol_benchmark_bin, device_nums, dts, req_size, qps, queue_size)
            _echo_command(f"unvme ({domain}, {pattern})", prefix + cmd)
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
            except OSError as exc:
                proc = exc
            out.append((pattern, proc))
        return domain, dts, out

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(domain_jobs)) as pool:
        domain_results = list(pool.map(_run_domain, domain_jobs))

    results: List[UnvmeResult] = []
    for domain, dts, runs in domain_results:
        for pattern, proc in runs:
            if isinstance(proc, OSError):
                errors.append(f"unvme ({domain}, {pattern}): cannot run {sol_benchmark_bin}: {proc}")
                continue
            if proc.returncode != 0:
                errors.append(f"unvme ({domain}, {pattern}) failed: {proc.stderr or proc.stdout}")
                continue
            # Keep the raw CSV: it carries SM occupancy/timing the parsed result drops.
            _save_output(_output_path(f"{pattern}-{domain}", "csv"), proc.stdout)
            res = _parse_unvme_csv(domain, pattern, proc.stdout, dts)
            if res is None:
                errors.append(f"unvme ({domain}, {pattern}): could not parse CSV output")
                continue
            results.append(res)
    return results, actions, errors


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def run_tests(
    config_name: str,
    modes: Optional[List[str]] = None,
    domain: Optional[str] = None,
    drives: Optional[List[str]] = None,
    dry_run: bool = False,
    quiet: bool = False,
) -> TestResult:
    global _QUIET
    _QUIET = quiet
    modes = list(modes) if modes else list(DEFAULT_MODES)
    result = TestResult(config=config_name, modes=modes, dry_run=dry_run)

    unknown = [m for m in modes if not _is_valid_mode(m)]
    if unknown:
        result.errors.append(f"unknown mode(s): {', '.join(unknown)}; available: {', '.join(mode_choices())}")
        return result

    # Check before the host lock: a missing binary should not leave drives rebound.
    preflight_errors: List[str] = []
    sol_benchmark_bin, blocksize = None, None
    fio_error = _fio_preflight(modes)
    if fio_error:
        preflight_errors.append(fio_error)
    else:
        sol_benchmark_bin, blocksize = _unvme_preflight(modes, dry_run, preflight_errors)
        if not preflight_errors:
            preflight_errors.extend(_binding_scripts_preflight(modes, dry_run))
    if preflight_errors:
        result.errors.extend(preflight_errors)
        return result

    fio_jobs = [
        (rw, p, bs)
        for rw, p, bs in FIO_PATTERNS
        if f"fio-{p}" in modes or ("fio" in modes and p in FIO_DEFAULT_PATTERNS)
    ]
    unvme_jobs = _build_unvme_jobs(modes, blocksize)
    run_unvme = bool(unvme_jobs)

    targets, skipped, resolve_errors = _resolve_targets(config_name, domain, drives)
    result.actions.extend(skipped)
    skip_echo = _SectionEcho("Skipped:")  # printed live, or skipped drives go unreported
    for s in skipped:
        skip_echo(s)
    result.errors.extend(resolve_errors)
    if resolve_errors:
        return result
    if not targets:
        result.errors.append(f"config {config_name} has no testable (kernel-backed) drives")
        return result

    if run_unvme and not dry_run:
        target_pcis = {t.pci_bus_id for t in targets}
        drives_by_pci = {d.pci_bus_id: d for d in inventory_mod.enumerate_drives()}
        blocked = False
        for pci in target_pcis:
            d = drives_by_pci.get(pci)
            if d is not None and d.driver != "unvme" and d.available is False:
                result.errors.append(
                    f"{pci}: failed to switch to unvme driver: {d.unavailable_reason or 'in use'} "
                    f"(check with: scadactl inventory)"
                )
                blocked = True
        if blocked:
            return result

    # A dry run mutates nothing, so it must not need the root-only host lock.
    started_mps = False
    with contextlib.nullcontext() if dry_run else registry_mod.host_lock():
        original_drivers = _live_drivers([t.pci_bus_id for t in targets])
        try:
            if fio_jobs:
                echo = _SectionEcho("Change module:")
                _ensure_drivers(
                    [t.pci_bus_id for t in targets],
                    "nvme",
                    dry_run,
                    result.actions,
                    result.errors,
                    echo,
                )
                for t in targets:
                    _refresh_identity(t, "nvme")
                for rw, pattern, bs in fio_jobs:
                    jobs, errs = _run_fio(rw, pattern, bs, targets, dry_run)
                    result.fio.extend(jobs)
                    result.errors.extend(errs)

            if run_unvme:
                echo = _SectionEcho("Change module:")
                _ensure_drivers(
                    [t.pci_bus_id for t in targets],
                    "unvme",
                    dry_run,
                    result.actions,
                    result.errors,
                    echo,
                )
                for t in targets:
                    _refresh_identity(t, "unvme")
                if _mps_wanted(config_name):
                    started_mps = _start_mps(dry_run, result.errors)
                unvme_res, actions, errs = _run_unvme(
                    targets,
                    unvme_jobs,
                    sol_benchmark_bin,
                    blocksize,
                    dry_run,
                )
                if not dry_run:
                    time.sleep(SETTLE_SEC)
                result.actions.extend(actions)
                result.errors.extend(errs)
                result.unvme.extend(unvme_res)
        finally:
            if started_mps:
                _progress("Stopping MPS...")
                mr = mps.stop(dry_run=dry_run)
                if not dry_run and not mr.ok:
                    result.errors.append(f"MPS stop failed: {mr.stderr or mr.stdout or '(no output)'}")
            echo = _SectionEcho("Change module:")
            _restore_drivers(
                [t.pci_bus_id for t in targets],
                original_drivers,
                dry_run,
                result.actions,
                result.errors,
                echo,
            )

    return result


def run_scale_tests(
    config_name: str,
    modes: Optional[List[str]] = None,
    domain: Optional[str] = None,
    max_n: Optional[int] = None,
    dry_run: bool = False,
    quiet: bool = False,
) -> ScaleResult:
    """Run ``run_tests`` once per drive count, 1..max_n (default: the whole pool).

    Each step re-targets a growing prefix of the resolved drive pool, so step N
    is a superset of step N-1's drives; aborts on the first failing step, since
    a broken step invalidates every step after it.
    """
    global _QUIET
    _QUIET = quiet
    modes = list(modes) if modes else list(DEFAULT_MODES)
    result = ScaleResult(config=config_name, modes=modes, dry_run=dry_run)

    unknown = [m for m in modes if not _is_valid_mode(m)]
    if unknown:
        result.errors.append(f"unknown mode(s): {', '.join(unknown)}; available: {', '.join(mode_choices())}")
        return result
    # Check once, up front: a missing binary/script shouldn't be re-discovered (and
    # re-reported) once per step.
    preflight_errors: List[str] = []
    fio_error = _fio_preflight(modes)
    if fio_error:
        preflight_errors.append(fio_error)
    else:
        _unvme_preflight(modes, dry_run, preflight_errors)
        if not preflight_errors:
            preflight_errors.extend(_binding_scripts_preflight(modes, dry_run))
    if preflight_errors:
        result.errors.extend(preflight_errors)
        return result

    pool, skipped, resolve_errors = _resolve_targets(config_name, domain, None)
    result.errors.extend(resolve_errors)
    if resolve_errors:
        return result
    if not pool:
        result.errors.append(f"config {config_name} has no testable (kernel-backed) drives")
        return result

    result.pool_size = len(pool)
    if max_n is None:
        result.max_n = len(pool)
    else:
        if max_n > len(pool):
            _progress(f"note: --scale {max_n} exceeds the {len(pool)} drive(s) available; capping at {len(pool)}")
        result.max_n = min(max_n, len(pool))

    for n in range(1, result.max_n + 1):
        subset = [t.pci_bus_id for t in pool[:n]]
        _progress(f"=== Testing with {n} drive(s) ===")
        step_res = run_tests(
            config_name,
            modes=modes,
            domain=domain,
            drives=subset,
            dry_run=dry_run,
            quiet=quiet,
        )
        result.steps.append(ScaleStepResult(n=n, result=step_res))
        if not step_res.ok:
            result.aborted_at = n
            result.errors.append(f"aborted after {n} drive(s) due to error(s): {'; '.join(step_res.errors)}")
            break

    return result


def run_cycle_tests(
    config_name: str,
    modes: Optional[List[str]] = None,
    domain: Optional[str] = None,
    drives: Optional[List[str]] = None,
    dry_run: bool = False,
    quiet: bool = False,
) -> CycleResult:
    """Run ``run_tests`` once per drive in the pool, isolated one at a time.

    Each step targets exactly one drive (so unvme runs against just that drive's own
    GPU, giving a true per-drive figure instead of a domain aggregate). Drives are
    independent: a failing drive is recorded and the cycle continues to the next one,
    unlike ``--scale``'s cumulative steps.
    """
    global _QUIET
    _QUIET = quiet
    modes = list(modes) if modes else list(DEFAULT_MODES)
    result = CycleResult(config=config_name, modes=modes, dry_run=dry_run)

    unknown = [m for m in modes if not _is_valid_mode(m)]
    if unknown:
        result.errors.append(f"unknown mode(s): {', '.join(unknown)}; available: {', '.join(mode_choices())}")
        return result
    # Check once, up front: a missing binary/script shouldn't be re-discovered (and
    # re-reported) once per drive.
    preflight_errors: List[str] = []
    fio_error = _fio_preflight(modes)
    if fio_error:
        preflight_errors.append(fio_error)
    else:
        _unvme_preflight(modes, dry_run, preflight_errors)
        if not preflight_errors:
            preflight_errors.extend(_binding_scripts_preflight(modes, dry_run))
    if preflight_errors:
        result.errors.extend(preflight_errors)
        return result

    pool, skipped, resolve_errors = _resolve_targets(config_name, domain, drives)
    result.errors.extend(resolve_errors)
    if resolve_errors:
        return result
    if not pool:
        result.errors.append(f"config {config_name} has no testable (kernel-backed) drives")
        return result

    result.pool_size = len(pool)
    for t in pool:
        label = t.alias or t.pci_bus_id
        _progress(f"=== Testing drive {label} ({t.domain}) ===")
        step_res = run_tests(
            config_name,
            modes=modes,
            domain=t.domain,
            drives=[t.pci_bus_id],
            dry_run=dry_run,
            quiet=quiet,
        )
        result.steps.append(CycleStepResult(drive=t, result=step_res))

    return result


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
_COLS = "  {:23} {:14} {:10} {:14} {:>10} {:>7} {:>14}"

_CYAN = "\033[36m"
_RESET = "\033[0m"


def _colorize(text: str) -> str:
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return text
    return f"{_CYAN}{text}{_RESET}"


def _row(pattern, domain, alias, pci, iops, bw_mb_s) -> str:
    """One table line; ``-`` wherever a figure is unavailable."""
    return _COLS.format(
        pattern,
        domain,
        alias,
        pci,
        f"{iops:.0f}" if iops is not None else "-",
        f"{iops / 1e6:.2f}" if iops is not None else "-",
        f"{bw_mb_s:.1f} MB/s" if bw_mb_s is not None else "-",
    )


def _totals(iops_vals, bw_vals):
    """Sums, or None if any part is missing: a partial sum reads as a real total."""
    iops = sum(iops_vals) if iops_vals and all(v is not None for v in iops_vals) else None
    bw = sum(bw_vals) if bw_vals and all(v is not None for v in bw_vals) else None
    return iops, bw


def _by_domain(items):
    out: Dict[str, list] = {}
    for it in items:
        out.setdefault(it.domain, []).append(it)
    return out


def _pattern_req_size(p: str) -> int:
    """Results carry the actual resolved bs/qs values, not the
    "bsX_..._qsY_..." job template, so summary tables order unvme patterns by the
    request size embedded in the result label itself, matching UNVME_REQ_SIZES order.
    """
    m = re.search(r"_rs(\d+)$", p)
    return int(m.group(1)) if m else 0


def render_result(res: TestResult, colorize: bool = True) -> str:
    if res.errors and not res.fio and not res.unvme:
        return "\n".join(["Errors:"] + [f"  {e}" for e in res.errors])
    hl = _colorize if colorize else (lambda s: s)
    lines = [f"=== Test results for config '{res.config}' (modes: {', '.join(res.modes)}) ==="]
    header = _COLS.format("pattern", "domain", "alias", "pci_bus_id", "iops", "Miops", "bandwidth")
    if res.fio:
        lines.append("")
        lines.append("fio:")
        lines.append(header)
        by_pattern: Dict[str, List[FioJobResult]] = {}
        for r in res.fio:
            by_pattern.setdefault(r.pattern, []).append(r)
        for pattern, rows in by_pattern.items():
            domains = _by_domain(rows)
            for domain, drows in domains.items():
                if len(drows) == 1:
                    # Single drive: no separate "1 drive(s)" subtotal needed, it'd just
                    # duplicate this row.
                    r = drows[0]
                    bw = r.bandwidth_bytes_s / 1e6 if r.bandwidth_bytes_s else None
                    row = _row(pattern, domain, r.alias or "", r.pci_bus_id, r.iops, bw)
                    lines.append(hl(row) if len(domains) == 1 else row)
                    continue
                for r in drows:
                    bw = r.bandwidth_bytes_s / 1e6 if r.bandwidth_bytes_s else None
                    lines.append(_row(pattern, domain, r.alias or "", r.pci_bus_id, r.iops, bw))
                iops, bw = _totals([r.iops for r in drows], [r.bandwidth_bytes_s for r in drows])
                subtotal_row = _row(
                    pattern,
                    domain,
                    "subtotal",
                    f"{len(drows)} drive(s)",
                    iops,
                    bw / 1e6 if bw is not None else None,
                )
                # Single domain: this subtotal is also the whole-config aggregate.
                lines.append(hl(subtotal_row) if len(domains) == 1 else subtotal_row)
            # One fio invocation drives every job, so per-drive figures overlap in time and sum.
            if len(domains) > 1:
                iops, bw = _totals([r.iops for r in rows], [r.bandwidth_bytes_s for r in rows])
                lines.append(
                    hl(
                        _row(
                            pattern,
                            "all",
                            "aggregate",
                            f"{len(rows)} drive(s)",
                            iops,
                            bw / 1e6 if bw is not None else None,
                        )
                    )
                )
    if res.unvme:
        lines.append("")
        lines.append("unvme:")
        lines.append(header)
        by_pattern: Dict[str, List[UnvmeResult]] = {}
        for u in res.unvme:
            by_pattern.setdefault(u.pattern, []).append(u)
        for pattern, rows in by_pattern.items():
            for u in rows:
                aliases = u.aliases or [""] * len(u.pci_bus_ids)
                bw = u.bandwidth_gb_s * 1000 if u.bandwidth_gb_s is not None else None
                if len(u.pci_bus_ids) == 1:
                    # Single drive: the aggregate figure is this drive's own, so put it
                    # directly on the row instead of a separate "1 drive(s)" subtotal.
                    row = _row(pattern, u.domain, aliases[0], u.pci_bus_ids[0], u.iops, bw)
                    lines.append(hl(row) if len(rows) == 1 else row)
                    continue
                # One figure per domain; drive rows just name the participants.
                for alias, pci in zip(aliases, u.pci_bus_ids):
                    lines.append(_row(pattern, u.domain, alias, pci, None, None))
                subtotal_row = _row(
                    pattern,
                    u.domain,
                    "subtotal",
                    f"{len(u.pci_bus_ids)} drive(s)",
                    u.iops,
                    bw,
                )
                # Single domain: this subtotal is also the whole-config aggregate.
                lines.append(hl(subtotal_row) if len(rows) == 1 else subtotal_row)
            if len(rows) > 1:
                iops, bw = _totals([u.iops for u in rows], [u.bandwidth_gb_s for u in rows])
                ndev = sum(len(u.pci_bus_ids) for u in rows)
                lines.append(
                    hl(
                        _row(
                            pattern,
                            "all",
                            "aggregate",
                            f"{ndev} drive(s)",
                            iops,
                            bw * 1000 if bw is not None else None,
                        )
                    )
                )
    if res.errors:
        lines.append("")
        lines.append("Errors:")
        for e in res.errors:
            lines.append(f"  {e}")
    return "\n".join(lines)


def render_scale_result(res: ScaleResult) -> str:
    if res.errors and not res.steps:
        return "\n".join(["Errors:"] + [f"  {e}" for e in res.errors])

    lines: List[str] = []
    for step in res.steps:
        lines.append(f"=== {step.n} drive(s) ===")
        lines.append(render_result(step.result))
        lines.append("")

    lines.append(
        f"=== Scale summary for config '{res.config}' (modes: {', '.join(res.modes)}, "
        f"{res.max_n}/{res.pool_size} drive(s)) ==="
    )
    header = _COLS.format("pattern", "drives", "alias", "pci_bus_id", "iops", "Miops", "bandwidth")

    fio_patterns = [p for _, p, _ in FIO_PATTERNS if any(r.pattern == p for step in res.steps for r in step.result.fio)]
    if fio_patterns:
        lines.append("")
        lines.append("fio:")
        lines.append(header)
        for pattern in fio_patterns:
            for step in res.steps:
                rows = [r for r in step.result.fio if r.pattern == pattern]
                if not rows:
                    continue
                iops, bw = _totals([r.iops for r in rows], [r.bandwidth_bytes_s for r in rows])
                lines.append(
                    _row(
                        pattern,
                        f"{step.n} drive(s)",
                        "",
                        "",
                        iops,
                        bw / 1e6 if bw is not None else None,
                    )
                )

    # Results carry the actual resolved bs/qs values, not the
    # "bsX_..._qsY_..." job template, so collect patterns from the results
    # themselves; order by request size to match UNVME_REQ_SIZES.
    seen_unvme_patterns = {u.pattern for step in res.steps for u in step.result.unvme}
    unvme_patterns = sorted(seen_unvme_patterns, key=_pattern_req_size)
    if unvme_patterns:
        lines.append("")
        lines.append("unvme:")
        lines.append(header)
        for pattern in unvme_patterns:
            for step in res.steps:
                rows = [u for u in step.result.unvme if u.pattern == pattern]
                if not rows:
                    continue
                iops, bw = _totals([u.iops for u in rows], [u.bandwidth_gb_s for u in rows])
                lines.append(
                    _row(
                        pattern,
                        f"{step.n} drive(s)",
                        "",
                        "",
                        iops,
                        bw * 1000 if bw is not None else None,
                    )
                )

    if res.aborted_at:
        lines.append("")
        lines.append(f"Stopped after {res.aborted_at} drive(s); see Errors above for that step.")
    if res.errors:
        lines.append("")
        lines.append("Errors:")
        for e in res.errors:
            lines.append(f"  {e}")
    return "\n".join(lines)


def render_cycle_result(res: CycleResult) -> str:
    if res.errors and not res.steps:
        return "\n".join(["Errors:"] + [f"  {e}" for e in res.errors])

    lines: List[str] = []
    for step in res.steps:
        label = step.drive.alias or step.drive.pci_bus_id
        lines.append(f"=== {label} ({step.drive.domain}) ===")
        lines.append(render_result(step.result, colorize=False))
        lines.append("")

    lines.append(
        f"=== Cycle summary for config '{res.config}' (modes: {', '.join(res.modes)}, {res.pool_size} drive(s)) ==="
    )
    header = _COLS.format("pattern", "domain", "alias", "pci_bus_id", "iops", "Miops", "bandwidth")

    fio_patterns = [p for _, p, _ in FIO_PATTERNS if any(r.pattern == p for step in res.steps for r in step.result.fio)]
    if fio_patterns:
        lines.append("")
        lines.append("fio:")
        lines.append(header)
        for pattern in fio_patterns:
            for step in res.steps:
                rows = [r for r in step.result.fio if r.pattern == pattern]
                if not rows:
                    continue
                iops, bw = _totals([r.iops for r in rows], [r.bandwidth_bytes_s for r in rows])
                lines.append(
                    _row(
                        pattern,
                        step.drive.domain,
                        step.drive.alias or "",
                        step.drive.pci_bus_id,
                        iops,
                        bw / 1e6 if bw is not None else None,
                    )
                )

    seen_unvme_patterns = {u.pattern for step in res.steps for u in step.result.unvme}
    unvme_patterns = sorted(seen_unvme_patterns, key=_pattern_req_size)
    if unvme_patterns:
        lines.append("")
        lines.append("unvme:")
        lines.append(header)
        for pattern in unvme_patterns:
            for step in res.steps:
                rows = [u for u in step.result.unvme if u.pattern == pattern]
                if not rows:
                    continue
                iops, bw = _totals([u.iops for u in rows], [u.bandwidth_gb_s for u in rows])
                lines.append(
                    _row(
                        pattern,
                        step.drive.domain,
                        step.drive.alias or "",
                        step.drive.pci_bus_id,
                        iops,
                        bw * 1000 if bw is not None else None,
                    )
                )

    if res.errors:
        lines.append("")
        lines.append("Errors:")
        for e in res.errors:
            lines.append(f"  {e}")
    return "\n".join(lines)
