# Changelog

All notable changes to `scadactl` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.6.1 - 2026-11-18

### Added

- Apache-2.0 project licensing and SPDX source headers.
- Standalone Python packaging and Debian system packaging.
- `manage-scada-domains` as a project-owned runtime component.
- Security, support, governance, contribution, and release documentation.
- GitHub issue and pull-request templates.
- `scadactl test` command to run benchmarks against a config's drives.
- `scadactl doctor` checks for PCIe link, NVMe, driver, and IOMMU.
- `scadactl doctor --json` for machine-readable diagnostics.
- `apply --domains a,b` / `stop --domains a,b`: apply or stop only some domains
  of a config.
- `apply --module-only` / `stop --module-only`: bind or release only the
  config's NVMe drives, without MPS, domains or registry changes.
- `stop -f FILE`, like `apply -f FILE`: stops the domains the file defines.
- `config enable` / `config disable`: enable or disable offering a stored config
  to external schedulers (such as Kubernetes), through a link in
  `/etc/scada/conf-enabled`. Enabled configs need a domain, must give every
  GPU and drive by both ids (UUID or serial, and PCI bus id; a Storage Lender
  drive by PCI bus id alone), and must not share a GPU, drive or domain name.
  `config rm` refuses an enabled config, and `config edit` refuses one without
  `--force`. `policy block`/`allow`/`unallow` refuse to block a device of an
  enabled config.
- `config list --enabled --flatten`: the enabled configs' domains, one row each.

### Changed

- `apply` waits up to 30 seconds per domain for its socket by default, reports
  early exits with the server log path and recent output when available, and
  rolls back if startup fails.
- The config store moved from `/etc/scada/configs` to
  `/etc/scada/conf-available`, and enabled configs from
  `/etc/scada/configs/enabled` to `/etc/scada/conf-enabled`, linked as
  `NAME.yaml -> ../conf-available/NAME.yaml`. `SCADA_CONFIG_DIR` shall name
  `/etc/scada`.
- Kernel module loading and unloading are explicit UNVMe runtime capabilities.
- NVMe aliases are derived from the enumerated controller device name instead
  of PCI ordering.
- Controllers exposing multiple namespaces are rejected because the persisted
  serial and PCI identity cannot distinguish their namespaces safely.
- `scadactl stop` refuses to stop a domain while clients are connected to its
  socket; `--force` overrides.
- `apply` of an active config builds its domains that are not running, including
  ones added to the file; a changed or removed running domain is still refused.
- `apply` of an active config refuses a change to its running domains' groups.
- Config validation and `config add-domain` refuse invalid domain and group names.
- Config validation refuses a domain with no GPU id.
- Names that YAML reads as a number, boolean or null (e.g. `007`) must be quoted.
- A YAML null GPU id (e.g. a bare `gpu_uuid:`) loads as absent, not as the
  string `None`, as drive ids already did.
- `config init --output`, `config edit -f` and `config add-domain -f`/`--output`
  refuse a file in the config store, which only the store commands write.

### Removed

- `run --domain` and `env --domain`. Use `--domains NAME[,NAME...]` for one or more names.
- `SCADA_RUNTIME_DIR` no longer overrides the managed socket, registry, or lock
  paths under `/var/run/scada`.
