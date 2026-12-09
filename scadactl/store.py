# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Managed config store: a CLI-owned directory of config YAMLs keyed by name.

Configs become name-addressable so users don't depend on keeping a copy of the
YAML file. The store lives at ``/etc/scada/conf-available`` by default
(world-readable, root-writable; ``/etc/scada`` holds persistent configuration).
Override ``/etc/scada`` with ``SCADA_CONFIG_DIR`` (used by tests).

Reads (``list``/``load``) are unprivileged. Writes (``save``/``delete``) need
write access to the store directory -- i.e. root on a default install -- and
raise :class:`StoreError` with an actionable message otherwise.

``conf-enabled/`` holds a ``NAME.yaml -> ../conf-available/NAME.yaml`` link for
each config that external schedulers (such as Kubernetes) may offer. Missing or
empty means none. Enabled configs must not clash; changes that check this hold
:func:`lock`.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import stat
from typing import Iterator, List

from scadactl import config as config_mod, inventory as inventory_mod
from scadactl.models import Config, Inventory

DEFAULT_CONFIG_DIR = "/etc/scada"
AVAILABLE_SUBDIR = "conf-available"
ENABLED_SUBDIR = "conf-enabled"
LOCK_FILENAME = ".lock"


class StoreError(RuntimeError):
    """Raised for store I/O problems (missing config, permission denied, …)."""


class EnabledError(StoreError):
    """Raised when ``save`` refuses a change to an enabled config."""


def config_dir() -> str:
    return os.environ.get("SCADA_CONFIG_DIR") or DEFAULT_CONFIG_DIR


def available_dir() -> str:
    return os.path.join(config_dir(), AVAILABLE_SUBDIR)


def enabled_dir() -> str:
    return os.path.join(config_dir(), ENABLED_SUBDIR)


def lock_path() -> str:
    """In the store, where ``config init --output`` cannot replace it."""
    return os.path.join(available_dir(), LOCK_FILENAME)


@contextlib.contextmanager
def lock() -> Iterator[None]:
    """Serialize enable, ``save`` and ``delete`` on ``.lock`` in the store (0600: readers cannot hold it).

    Not re-entrant.
    """
    import fcntl

    d = available_dir()
    try:
        # The admin's: leave an existing one's mode alone.
        if not os.path.isdir(config_dir()):
            _make_dir(config_dir())
        _make_dir(d)
        fd = os.open(lock_path(), os.O_WRONLY | os.O_CREAT | os.O_CLOEXEC, 0o600)
    except OSError as exc:
        raise StoreError(f"cannot lock the config store {d} (need root?): {exc}") from exc
    try:
        # A restrictive umask could leave the owner unable to reopen it.
        with contextlib.suppress(OSError):
            os.fchmod(fd, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as exc:  # e.g. ENOLCK on a filesystem without flock
            raise StoreError(f"cannot lock the config store {d}: {exc}") from exc
        yield
    finally:
        os.close(fd)


def _validate_name(name: str) -> None:
    """Reject config names that would escape the store directory.

    A config name is a single filename; any path separator, a ``.``/``..``
    component, or a NUL is refused so ``scadactl config show '../policy'`` cannot
    read (nor ``config rm`` delete) files outside the store.
    """
    if (
        not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or os.path.basename(name) != name
    ):
        raise StoreError(f"invalid config name {name!r}: use a bare name without path separators or '..'")


def _path(name: str) -> str:
    _validate_name(name)
    return os.path.join(available_dir(), f"{name}.yaml")


def _enabled_path(name: str) -> str:
    _validate_name(name)
    return os.path.join(enabled_dir(), f"{name}.yaml")


def exists(name: str) -> bool:
    """True if ``name`` is stored; False for a name the store cannot hold (``a/b``, from a config file)."""
    try:
        return os.path.isfile(_path(name))
    except StoreError:
        return False


def _link_exists(link: str) -> bool:
    """``os.path.lexists``, but raises :class:`StoreError` if it cannot tell (e.g. no permission)."""
    try:
        os.lstat(link)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise StoreError(f"cannot read {link}: {exc}") from exc
    return True


def is_enabled(name: str) -> bool:
    """True if ``name`` has a link in ``conf-enabled/``; False for a name the store cannot hold."""
    try:
        link = _enabled_path(name)
    except StoreError:
        return False
    return _link_exists(link)


def _make_dir(d: str) -> None:
    os.makedirs(d, exist_ok=True)
    # World-readable whatever the umask, so unprivileged `config list` works.
    # Best-effort: never block a write on a dir we do not own.
    try:
        os.chmod(d, 0o755)
    except OSError:
        pass


def list_names() -> List[str]:
    """Return the sorted names of stored configs.

    An absent store directory is normal (no configs yet) -> ``[]``. A store that
    exists but cannot be listed is NOT normal: the store is world-readable by
    design, so a permission error means the directory was created with the wrong
    mode. Surface that instead of masking it as "no configs" (which contradicts a
    ``config init`` that still sees a config via a bare stat).
    """
    d = available_dir()
    try:
        return sorted(fn[: -len(".yaml")] for fn in os.listdir(d) if fn.endswith(".yaml"))
    except FileNotFoundError:
        return []
    except PermissionError as exc:
        raise StoreError(
            f"cannot read the config store {d}: {exc}. The store is meant to be "
            f"world-readable; an admin can repair it with: "
            f"sudo chmod -R a+rX {config_dir()}"
        ) from exc
    except OSError:
        return []


def enabled_names() -> List[str]:
    """The sorted names linked in ``conf-enabled/``; ``[]`` if it is missing."""
    d = enabled_dir()
    try:
        return sorted(fn[: -len(".yaml")] for fn in os.listdir(d) if fn.endswith(".yaml"))
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise StoreError(f"cannot read {d}: {exc}") from exc


def _check_enabled_entry(name: str) -> None:
    """Raise :class:`StoreError` unless ``conf-enabled/NAME.yaml`` links to ``conf-available/NAME.yaml``.

    Schedulers read the entry and the checks the stored file, so they must be one file.
    """
    link, path = _enabled_path(name), _path(name)
    try:
        is_link = stat.S_ISLNK(os.lstat(link).st_mode)
    except OSError as exc:
        raise StoreError(f"cannot read {link}: {exc}") from exc
    if not is_link or os.path.realpath(link) != os.path.realpath(path):
        raise StoreError(f"{link} is not a link to {path}; disable '{name}' and enable it again")


def load_enabled(name: str) -> Config:
    """Load enabled config ``name`` if its entry is sound and it passes the enable checks that need no inventory."""
    _check_enabled_entry(name)
    config = load(name)
    errors = config_mod.validate_config(config).errors + config_mod.enable_errors(config)
    if errors:
        raise StoreError(f"enabled config '{name}' is invalid: {'; '.join(errors)}; fix it, or disable it")
    return config


def enabled_clashes(configs: List[Config]) -> List[str]:
    """How ``configs`` clash with each other or the other enabled configs.

    Raises :class:`StoreError` if another enabled config fails :func:`load_enabled` (``configs``' own
    entries: only the link check).
    """
    names = {c.name for c in configs}
    others = []
    try:
        for n in enabled_names():
            if n in names:
                _check_enabled_entry(n)  # compared by its new content, in configs
            else:
                others.append(load_enabled(n))
    except StoreError as exc:
        raise StoreError(f"cannot check the enabled configs: {exc}") from exc
    return config_mod.validate_composition(others + list(configs)).errors


def load(name: str) -> Config:
    path = _path(name)
    if not os.path.isfile(path):
        raise StoreError(
            f"no stored config named '{name}' (looked in {available_dir()}); list with 'scadactl config list'"
        )
    try:
        return config_mod.load_config(path)
    except Exception as exc:  # noqa: BLE001 - a malformed file can fail any way (e.g. `mps: true`)
        raise StoreError(f"cannot read stored config '{name}': {exc}") from exc


def host_inventory() -> Inventory:
    """This host's inventory; :class:`StoreError` if it cannot be collected (the enable checks need it)."""
    try:
        return inventory_mod.collect_inventory()
    except Exception as exc:  # noqa: BLE001
        raise StoreError(f"cannot check against this host: inventory unavailable ({exc})") from exc


def _validation_errors(config: Config) -> List[str]:
    """``config enable``'s validation: against this host's inventory, not the registry."""
    try:
        inventory = host_inventory()
    except StoreError as exc:
        raise EnabledError(f"config '{config.name}' is enabled; {exc}") from exc
    return config_mod.validate_config(config, inventory=inventory, refuse_blocked=True).errors


def save(config: Config, overwrite: bool = False, allow_enabled: bool = True) -> str:
    """Write ``config`` into the store keyed by its name. Returns the path.

    Raises :class:`StoreError` if it already exists and ``overwrite`` is False,
    or if the store directory is not writable (needs root on a default install);
    :class:`EnabledError` if it is enabled and ``allow_enabled`` is False or
    ``config enable`` would refuse it (invalid, incomplete, or clashing).
    """
    if not config.name:
        raise StoreError("config has no name; cannot store it")
    path = _path(config.name)
    exists = f"config '{config.name}' already exists in the store; pass --force to overwrite"
    # Also checked before locking, so it is reported without the right to lock.
    if os.path.isfile(path) and not overwrite:
        raise StoreError(exists)
    with lock():
        if os.path.isfile(path) and not overwrite:
            raise StoreError(exists)
        if is_enabled(config.name):
            if not allow_enabled:
                raise EnabledError(f"config '{config.name}' is enabled; disable it first, or pass --force")
            invalid = _validation_errors(config)
            if invalid:
                raise EnabledError(f"config '{config.name}' is enabled and invalid: {'; '.join(invalid)}")
            incomplete = config_mod.enable_errors(config)
            if incomplete:
                raise EnabledError(f"config '{config.name}' is enabled and incomplete: {'; '.join(incomplete)}")
            try:
                clashes = enabled_clashes([config])
            except StoreError as exc:
                raise EnabledError(str(exc)) from exc
            if clashes:
                raise EnabledError(f"config '{config.name}' is enabled and would clash: {'; '.join(clashes)}")
        d = available_dir()
        try:
            _make_dir(d)
            config_mod.save_config(config, path)
        except PermissionError as exc:
            raise StoreError(f"cannot write to the config store {d} (need root?): {exc}") from exc
        except OSError as exc:
            raise StoreError(f"cannot write config to {path}: {exc}") from exc
        # Best-effort: enable makes it when needed.
        with contextlib.suppress(OSError):
            _make_dir(enabled_dir())
    return path


def delete(name: str) -> None:
    path = _path(name)
    # Also before locking: a typo needs no root and creates no store.
    if not os.path.isfile(path):
        raise StoreError(f"no stored config named '{name}'")
    with lock():
        if not os.path.isfile(path):
            raise StoreError(f"no stored config named '{name}'")
        if is_enabled(name):
            cmd = shlex.join(["scadactl", "config", "disable", "--", name])
            raise StoreError(f"config '{name}' is enabled; disable it first: {cmd}")
        try:
            os.remove(path)
        except PermissionError as exc:
            raise StoreError(f"cannot delete '{name}' from the store (need root?): {exc}") from exc
        except OSError as exc:
            raise StoreError(f"cannot delete '{name}': {exc}") from exc


def enable(name: str) -> bool:
    """Link stored config ``name`` into ``conf-enabled/``. Returns False if it was already enabled.

    Unchecked: callers check first, under the same :func:`lock`.
    """
    path = _path(name)
    if not os.path.isfile(path):
        raise StoreError(f"no stored config named '{name}'")
    link = _enabled_path(name)
    if _link_exists(link):
        return False
    d = enabled_dir()
    try:
        _make_dir(d)
        # Relative from the real dir, as it resolves; via the conf-available entry, so it follows a re-point.
        store = os.path.relpath(os.path.join(os.path.realpath(config_dir()), AVAILABLE_SUBDIR), os.path.realpath(d))
        os.symlink(os.path.join(store, f"{name}.yaml"), link)
    except PermissionError as exc:
        raise StoreError(f"cannot write to {d} (need root?): {exc}") from exc
    except OSError as exc:
        raise StoreError(f"cannot enable '{name}': {exc}") from exc
    return True


def disable(name: str) -> bool:
    """Remove ``name``'s link from ``conf-enabled/``. Returns False if it was not enabled."""
    link = _enabled_path(name)
    if not _link_exists(link):
        if not os.path.isfile(_path(name)):
            raise StoreError(f"no stored config named '{name}'")
        return False
    try:
        os.remove(link)
    except PermissionError as exc:
        raise StoreError(f"cannot write to {enabled_dir()} (need root?): {exc}") from exc
    except OSError as exc:
        raise StoreError(f"cannot disable '{name}': {exc}") from exc
    return True
