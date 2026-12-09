# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared ``doctor`` check primitives used by both ``checks_pci.py`` and
``diagnostics.py``: the ``Check`` result type and the privileged-subprocess
helpers checks use to read host state.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Tuple


class Status(Enum):
    """Check result severity."""

    FAIL = auto()
    OK = auto()
    WARN = auto()


@dataclass
class Check:
    status: Status
    detail: str = ""
    method: str = ""
    fix: str = ""
    fix_bdfs: List[str] = field(default_factory=list)
    # Host checks get ``id`` and ``name`` from ``_CHECKS``; domain checks set ``name``.
    id: Optional[str] = None
    name: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status.name,
            "detail": self.detail,
            "method": self.method,
            "fix": self.fix,
        }


def run(cmd: List[str]) -> Optional["subprocess.CompletedProcess[str]"]:
    """Run cmd, swallowing OSError/timeout into a ``None`` result."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None


def has_passwordless_sudo() -> bool:
    result = run(["sudo", "-n", "true"])
    return result is not None and result.returncode == 0


def resolve_sudo() -> Tuple[bool, bool]:
    """Returns ``(use_sudo, unavailable)`` for a privileged host-state read."""
    if os.geteuid() == 0:
        return False, False
    if has_passwordless_sudo():
        return True, False
    return False, True


def sudo_wrap(cmd: List[str], use_sudo: bool) -> List[str]:
    return ["sudo", "-n", *cmd] if use_sudo else cmd
