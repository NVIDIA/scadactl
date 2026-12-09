# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""backend/launcher.py: per-domain log-path normalization."""

from __future__ import annotations

import io
import os
import socket
from pathlib import Path

import pytest

from scadactl.backend import launcher
from scadactl.backend.launcher import connected_clients


def test_domain_log_dir_normal():
    assert launcher.domain_log_dir("cfg", "gpu0_domain") == ("/var/log/scada/cfg/gpu0_domain")


def _contained(d):
    # A proper boundary check: startswith("/var/log/scada") would also accept a
    # sibling like /var/log/scada2, so compare on path components instead.
    root = os.path.realpath("/var/log/scada")
    return os.path.commonpath([os.path.realpath(d), root]) == root


def test_domain_log_dir_rejects_traversal():
    # config/domain are unconstrained strings; separators or .. must not escape
    # LOG_ROOT when makedirs runs as root at launch.
    d = launcher.domain_log_dir("../../etc", "..")
    assert d.startswith("/var/log/scada/")
    assert _contained(d)


def test_domain_log_dir_is_injective():
    # A component with a separator is percent-encoded to a single segment rather
    # than collapsed to its basename, so distinct names never share one log dir
    # (and thus never share a pidfile / overwrite each other's logs).
    assert launcher.domain_log_dir("a/b", "c/d") == "/var/log/scada/a%2Fb/c%2Fd"
    assert launcher.domain_log_dir("foo/bar", "d") != launcher.domain_log_dir("bar", "d")
    assert launcher.domain_log_dir("a", "x/y") != launcher.domain_log_dir("a", "y")
    assert _contained(launcher.domain_log_dir("foo/bar", "x/y"))


def _launch_cmd(**kw):
    return launcher.launch_domain(
        config="c",
        domain="d0",
        host_cuda_index="3",
        unvme_devices=["/dev/unvme0"],
        resolved_server_env={},
        dry_run=True,
        **kw,
    ).cmd


def test_launch_forwards_socket_group_as_group_flag():
    # socket_group must reach manage-scada-domains as `--group NAME`, else the
    # server creates a root-owned socket and unprivileged clients cannot connect.
    cmd = _launch_cmd(socket_group="scada-users")
    assert "--group" in cmd
    assert cmd[cmd.index("--group") + 1] == "scada-users"


def test_launch_omits_group_flag_when_unset():
    # No socket_group -> no --group (server default: root-owned socket).
    assert "--group" not in _launch_cmd()
    assert "--group" not in _launch_cmd(socket_group=None)


def test_launch_forwards_profiler_socket():
    cmd = _launch_cmd(profiler_socket="/var/run/scada/scadad.profiler.gpu3.sock")
    assert "--profiler-socket" in cmd
    assert cmd[cmd.index("--profiler-socket") + 1] == "/var/run/scada/scadad.profiler.gpu3.sock"


def test_lender_launch_uses_the_packaged_binary_and_backend_flag():
    cmd = launcher.launch_domain(
        config="c",
        domain="d0",
        host_cuda_index="3",
        unvme_devices=["0000:3c:00.0"],
        resolved_server_env={},
        storage_backend="lender",
        dry_run=True,
    ).cmd
    assert cmd[cmd.index("--storage-backend") + 1] == "lender"
    assert cmd[cmd.index("--domain-binary") + 1] == "scada-swap-domain"


def test_manage_script_requires_absolute_override(monkeypatch):
    monkeypatch.setenv("SCADA_MANAGE_SCRIPT", "scripts/manage-scada-domains")
    with pytest.raises(ValueError, match="SCADA_MANAGE_SCRIPT must be an absolute path"):
        launcher.manage_script_path()


def test_manage_script_accepts_absolute_override(monkeypatch):
    monkeypatch.setenv("SCADA_MANAGE_SCRIPT", "/opt/scada/manage-scada-domains")
    assert launcher.manage_script_path() == "/opt/scada/manage-scada-domains"


@pytest.mark.parametrize("state,starttime,exited", [("S", "118", False), ("Z", "118", True), ("S", "119", True)])
def test_process_exited_checks_state_and_start_time(monkeypatch, state, starttime, exited):
    # The command name may contain spaces and ')'. Start time is stat field 22.
    proc_stat = f"817 (scada) domain) {state} " + "0 " * 18 + starttime + " 0"
    monkeypatch.setattr(Path, "read_text", lambda path: proc_stat)
    launch = launcher.LaunchResult(returncode=0, pid=817, starttime="118")
    assert launch.process_exited() is exited


def test_launch_failure_uses_log_announced_by_manager(tmp_path, monkeypatch):
    log_dir = tmp_path / "c" / "d0"
    log_dir.mkdir(parents=True)
    stale_log = log_dir / "scada-swap-domain.gpu3.stale.log"
    stale_log.write_text("unrelated failure\n")
    log = log_dir / "scada-swap-domain.gpu3.current.log"
    log.write_text("failed to initialize CUDA\n")
    monkeypatch.setattr(launcher, "LOG_ROOT", str(tmp_path))

    def run(cmd, **kwargs):
        return launcher.subprocess.CompletedProcess(
            cmd, 1, f"[manage-scada-domains] [launch]   log file: {log}\n", "domain exited right after start"
        )

    monkeypatch.setattr(launcher.subprocess, "run", run)
    launch = launcher.launch_domain("c", "d0", "3", ["/dev/unvme0"], {})

    assert not launch.ok
    assert launch.startup_log() == f"server log: {log}\nfailed to initialize CUDA"


@pytest.mark.parametrize("kind", [socket.SOCK_STREAM, socket.SOCK_SEQPACKET])
def test_connected_clients_real_socket(tmp_path, kind):
    path = str(tmp_path / "d.sock")
    with socket.socket(socket.AF_UNIX, kind) as server:
        server.bind(path)
        server.listen()
        assert connected_clients(path) == 0
        with socket.socket(socket.AF_UNIX, kind) as client:
            client.connect(path)
            with server.accept()[0]:
                assert connected_clients(path) == 1
        assert connected_clients(path) == 0


def test_connected_clients_counts_only_connected_rows(monkeypatch):
    table = (
        "Num RefCount Protocol Flags Type St Inode Path\n"
        "0: 2 0 00010000 0001 01 10 /tmp/my domain.sock\n"  # listener
        "0: 3 0 00000000 0001 03 11 /tmp/my domain.sock\n"
        "0: 3 0 00000000 0005 03 12 /tmp/my domain.sock\n"
        "0: 3 0 00000000 0002 03 13 /tmp/my domain.sock\n"  # datagram
        "0: 3 0 00000000 0001 02 14 /tmp/my domain.sock\n"  # not connected
        "0: 3 0 00000000 0001 03 15 /tmp/my domain.sock.other\n"
        "0: 3 0 00000000 0001 03 16\n"  # no path
    )
    monkeypatch.setattr("builtins.open", lambda *args, **kwargs: io.StringIO(table))
    assert connected_clients("/tmp/my domain.sock") == 2


@pytest.mark.parametrize("table", ["", "bad header\n", "Num RefCount Protocol Flags Type St Inode Path\nbad\n"])
def test_connected_clients_malformed_table_is_unknown(monkeypatch, table):
    monkeypatch.setattr("builtins.open", lambda *args, **kwargs: io.StringIO(table))
    assert connected_clients("/tmp/d.sock") is None


def test_connected_clients_unreadable_table_is_unknown(monkeypatch):
    def deny(*args, **kwargs):
        raise PermissionError

    monkeypatch.setattr("builtins.open", deny)
    assert connected_clients("/tmp/d.sock") is None


def test_connected_clients_empty_path_is_unknown():
    assert connected_clients("") is None
