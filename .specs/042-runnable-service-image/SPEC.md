# Feature: Runnable service image

## Overview

The service image that `.github/workflows/service.yml` builds and pushes on every push to `main`
(and on a weekly cron) **cannot start**. Three separate faults are stacked, and fixing any one
only reveals the next:

1. **It runs as root, but the app was installed for `runner`.** `service.pkr.hcl:2` sets only
   `EXPOSE 8000` and `CMD ["/run.sh"]`: no `USER`, no `WORKDIR`. `run.sh:4` sources
   `~/.local/pipx/venvs/colors-of-meaning/bin/activate`, but `service.pkr.hcl:43` ran
   `pipx install` as `runner`, so as root the file does not exist:
   `/root/.local/pipx/venvs/colors-of-meaning/bin/activate: No such file or directory`, exit 1.
2. **Run as `runner`, the API cannot find its config.** The FastAPI app is built at import
   (`interface/api/main.py:188`). It loads `DEFAULT_EXPERIMENT_CONFIG_PATH = "configs/base.yaml"`
   (`shared/configuration.py:10`), which is relative to the working directory, and the wheel ships
   no `configs/` (`pyproject.toml:85-87`). Result: `ExperimentConfigurationError`, exit 1.
3. **With a config, it cannot write its working directory.** Importing the API constructs
   `FileColorCodebookRepository`, which runs `mkdir` on the CWD-relative `artifacts/codebooks`
   (`infrastructure/persistence/file_color_codebook_repository.py:12-14`). With the image's
   default working directory `/`, that is `PermissionError: 'artifacts'`.

Nothing catches any of this, because `service.yml` goes straight from `Docker:Build` to
`Docker:Push` with no check in between.

Two neighbouring defects make the image dishonest even once it starts:

- **The lock is not used.** The wheel declares bare dependency names (`pyproject.toml:18-40`).
  `pipx` resolves them fresh from PyPI at build time, so the image never sees `uv.lock`. `pipx`
  also upgrades `pip`, `setuptools` and `wheel` unpinned into the app venv, and `--include-deps`
  exposes 32 dependency CLIs.
- **Production runs uvicorn's reloader.** `application.properties` sets `reload=false`.
  `_apply_property` (`configuration.py:60-62`) assigns it with a bare `setattr`, which pydantic
  does not validate by default, so `settings.reload` is the **string** `'false'`. That string is
  truthy, and uvicorn starts `Started reloader process … using WatchFiles`. Separately,
  `ApplicationSettingProvider.get` (`:74`) is `override or settings`, so any falsy override
  (`override("reload", False)`) is silently ignored.

This feature makes the image start as a non-root user from a writable working directory. It
installs runtime dependencies from `uv.lock` with hash checking, ships the default experiment
config inside the package so the API finds its config wherever it is launched (it still needs a
writable working directory for `artifacts/`), fixes the
reload coercion and the falsy override, and puts a smoke test between build and push that fails
the workflow before a broken image is published.

On a repository whose purpose is to show production competence honestly, a published image
that exits 1 on `docker run` is the most visible defect it has. This spec is the first fix in
the sequence the 2026-12-14 review recommended.

## User Stories

- As an evaluator, I want `docker run` on the published image to start the API, so that the
  README's claim that the service is containerised is true.
- As an operator, I want the service to run as a non-root user with dependencies pinned to the
  same lock CI tests against, so that the image I run is the code that was tested.
- As a maintainer, I want CI to refuse to push an image that does not start, so that a broken
  image never reaches the registry again.
- As a maintainer, I want the API to find its default config wherever it is launched, so that
  `pip install` plus the console script works from any writable directory outside a repository
  checkout.
- As an operator, I want `reload=false` to mean false, so that production never runs a
  file-watching reloader.

## Acceptance Criteria

### Image

- [ ] Given the built service image, when it is inspected, then `User` is `1000:1000`,
  `WorkingDir` is `/home/runner`, port `8000/tcp` is exposed, and `Cmd` is the exec-form
  console script `/opt/colors-of-meaning/bin/colors-of-meaning`. `run.sh` no longer exists in the
  repository or the image. (Packer's commit leaves `Entrypoint` as `[""]`, which is harmless:
  the `Cmd` still runs as PID 1.)
- [ ] Given the built image, when it is started with plain `docker run` (no flags, no mounts, no
  environment), then within 120 s `GET /health/live` answers `200 {"status":"up"}`, PID 1 is the
  Python process running as uid 1000, and the logs contain no `Started reloader process`.
- [ ] Given the running container, when `docker stop -t 10` is sent, then the container
  exits with code 0 or 143 (uvicorn re-raises SIGTERM after a graceful shutdown), never 137.
- [ ] Given the image's virtual environment, when its installed distributions are compared with
  `uv.lock` for linux/CPython 3.11, then every runtime pin matches exactly (including
  `torch==2.12.1+cpu`), no `nvidia-*`, `cuda` or `triton` package is present, `pip check` is clean
  at build time, and the only extra distribution is the project wheel. The venv's bootstrap
  `pip` (Debian's ensurepip copy, outside the lock and unhashed) is uninstalled after `pip check`.
- [ ] Given the image, when uid 1000 tries to write under `/opt/colors-of-meaning`, then it is
  denied, and `/tmp` holds neither the wheel nor the requirements export.
- [ ] Given a `uv.lock` that is stale against `pyproject.toml`, when `bin/create-service` runs,
  then it exits non-zero **before** `packer build` and prints no `VERSION=` line.
- [ ] Given a successful `bin/create-service`, when its output is read, then the last line is
  still `VERSION=<version>` (the `service.yml` output parsing at `:72-73` is unchanged), and the
  requirements export is not echoed into the log.

### Smoke test and CI

- [ ] Given `bin/smoke-service <image>`, when it runs against a healthy image, then it exits 0
  and prints one summary line. It needs no `curl` in the image, no published port and no
  `HEALTHCHECK`, so it runs unchanged on a GitHub runner and against a remote Docker daemon.
- [ ] Given `bin/smoke-service`, when it runs against each of these broken images, then it exits
  1 with its own message and prints the container logs: PID 1 as root; uvicorn reloader on; API
  bound to `127.0.0.1` only; missing packaged config; read-only working directory; a shell as
  PID 1 that swallows SIGTERM.
- [ ] Given an image that is not present locally, or a `SMOKE_CONTAINER_NAME` that an existing
  container already uses, when `bin/smoke-service` runs, then it exits 1 with its own message,
  pulls nothing, and removes no container it did not create.
- [ ] Given `DOCKER_DEFAULT_PLATFORM` set to a platform other than the image's (the development
  VM exports `linux/amd64` on an arm64 daemon), when `bin/smoke-service` runs, then it starts the
  container on the image's own platform and the result is the same as without the variable.
- [ ] Given `.github/workflows/service.yml`, when it runs, then a `Docker:Smoke` step runs
  `./bin/smoke-service` against the tag `Docker:Build` just produced, after `OpenAPI:Upload` and
  immediately before `Docker:Push`. A smoke failure means the push does not run on push to main,
  on the weekly cron, or on `workflow_dispatch`. The image reference reaches the script through
  `env:`, not by interpolating `${{ }}` into `run:`.
- [ ] Given the PR gate's `shellcheck -x ./*.sh bin/*`, when it runs, then `bin/smoke-service` is
  checked and passes. Deleting `run.sh` also removes the repository's only
  `# shellcheck disable` directive.

### Configuration

- [ ] Given an installed wheel, when `DEFAULT_EXPERIMENT_CONFIG_PATH` is read, then it is an
  absolute path to `colors_of_meaning/resources/base.yaml` inside the package, and the file is
  byte-identical to `configs/base.yaml`.
- [ ] Given a test that edits `configs/base.yaml` without updating the packaged copy, when tox
  runs, then a drift guard fails.
- [ ] Given an empty working directory and no `APP_*` environment, when `create_app()` is called
  from the installed wheel, then `GET /health/live` answers `200 {"status":"up"}`.
- [ ] Given `APP_EXPERIMENT_CONFIG` or an `experiment_config` property, when the API starts, then
  that path still wins over the packaged default. If it does not exist, startup still fails fast
  naming the path, preserving the spec 014 contract.
- [ ] Given `reload=false` in `application.properties`, when `ApplicationSettings()` is built,
  then `settings.reload is False` (a `bool`), and `main()` passes `reload=False` to
  `uvicorn.run`. Given `reload=nonsense`, then construction raises a pydantic `ValidationError`
  (`bool_parsing`) instead of starting.
- [ ] Given `provider.override("reload", False)`, when `provider.get("reload")` is called, then
  it returns `False`. Given `provider.override("host", "")`, then `get("host")` raises the same
  `ValueError` an empty configured host raises today, so no source can hand uvicorn an empty
  host.
- [ ] Given the 12 CLIs under `interface/cli/` whose `--config` default is `configs/base.yaml`,
  when their arguments are parsed, then that default is still the literal `configs/base.yaml`,
  resolved from the working directory as documented in `docs/cli.md`. No CLI file changes, so
  the CLI contract from spec 014 is unchanged.

### Docs and gate

- [ ] Given `README.MD`, when read, then a `### Service image` subsection under Development
  states, in this order:
  - how the image is built;
  - that runtime dependencies come from `uv.lock` with `--require-hashes`;
  - that it runs as `runner` (uid 1000) from `/home/runner` on port 8000;
  - what the smoke test checks;
  - that `/health/ready` answers 503 until the codebook and projector exist under
    `/home/runner/artifacts/`, and `POST /query/palette` answers 503 unless the encoded corpus is
    present when the container starts;
  - that `APP_EXPERIMENT_CONFIG` selects another config.

  The Development table lists `./bin/smoke-service <image>`.
- [ ] Given the README, when the new text is read, then it does not claim a fully hashed build
  (hnswlib is built from an sdist whose build dependencies pip fetches unhashed), and it names no
  CPU architecture.
- [ ] Given `test_docs_claims_consistency.py`, when run, then two README-only guards fail if the
  Service image subsection loses its liveness-probe or smoke-script statement. They read only
  the subsection's text, so the Development-table row cannot satisfy them.
- [ ] Given `tox`, when run, then every gate passes with 100% branch coverage. Each new test has
  one assertion and a `test_should_…_when_…` name, and each new behavioural test fails on the
  pre-change code.

## Hexagonal Layer Impact

### Domain Layer (`src/colors_of_meaning/domain/`)

No change.

### Application Layer (`src/colors_of_meaning/application/`)

No change.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

No source change. `FileColorCodebookRepository`'s import-time `mkdir` is the reason the working
directory must be writable. It is accommodated by `WORKDIR /home/runner`, not changed here.

### Interface Layer (`src/colors_of_meaning/interface/`)

No source change. `interface/api/main.py` already reads the experiment config through
`ApplicationSettingProvider`. It gets the packaged default and the corrected `reload` without
edits. `__main__.py` and the `colors-of-meaning` console script (`pyproject.toml:73`) already
call `interface.api.main:run`. The image's `CMD` now invokes the console script directly.

### Shared Layer (`src/colors_of_meaning/shared/`, `src/colors_of_meaning/resources/`)

- `shared/configuration.py`:
  - `DEFAULT_EXPERIMENT_CONFIG_PATH` becomes `get_resource_path("base.yaml")`, resolved at module
    scope.
  - `ApplicationSettings.model_config` gains `validate_assignment=True`.
  - `ApplicationSettingProvider.get` resolves an override by membership (`key in
    self.override_settings`), not truthiness, and applies the empty-host guard after
    resolution, so it covers overrides as well.
  - `_get_from_overrides` is removed.
- `resources/base.yaml` (new): a byte copy of `configs/base.yaml`, shipped as package data.

`importlib.resources.files()` would be the textbook way to read package data. It is not used
because the tox semgrep gate rejects it: rule
`python.lang.compatibility.python37.python37-compatibility-importlib2`, exit 1 under `--error`
(VERIFIED). The existing `get_resource_path` helper already resolves `application.properties`
and `concreteness_norms.tsv` and passes every gate.

### Build, image and CI (outside `src/`)

- `infrastructure/packer/service.pkr.hcl`: `USER`/`WORKDIR`/exec-form `CMD`. Copy the wheel and
  the lock export to `/tmp`, install into a root-owned venv at `/opt/colors-of-meaning` with
  `pip --require-hashes --no-deps`, run `pip check`, uninstall the venv's bootstrap `pip`, then
  delete both inputs. Set `PIP_NO_CACHE_DIR=1` so the hnswlib build environment leaves no cache
  behind. Drop the `run.sh` provisioner.
- `infrastructure/ansible/playbook-service.yml`: drop the `pipx` role. The role itself stays,
  because `playbook-builder.yml:8` and `playbook-development.yml:62` still use it.
- `bin/create-service`: run
  `uv export --quiet --format requirements.txt --locked --no-dev --no-emit-project
  --emit-index-url --output-file build/service-requirements.txt` before `packer build`.
- `bin/smoke-service` (new, executable).
- `.github/workflows/service.yml`: add the `Docker:Smoke` step.
- `run.sh`: deleted.
- `pyproject.toml`: `"colors_of_meaning.resources"` package data gains `"*.yaml"`.

## API Contracts

No endpoint, request or response shape changes. Two observable behaviours are now guaranteed in
the image:
- `GET /health/live` answers `200 {"status":"up"}` without artifacts.
- `GET /health/ready` answers `503 {"status":"not_ready"}` until the codebook and projector are
  provided. This is unchanged and now documented.

## CLI Impact

No Python CLI changes. The `--config` default for every CLI stays `configs/base.yaml`, relative
to the working directory. The packaged copy is the **API's** default only. This narrows spec
014's statement that the API and CLIs share the `configs/base.yaml` default. It does not change
the CLI half of that contract.

New shell entry point: `bin/smoke-service <image>`. Environment knobs:
- `SMOKE_TIMEOUT_SECONDS` (default 120);
- `SMOKE_CONTAINER_NAME` (default `colors-of-meaning-smoke-<pid>`).

## Dependency Injection

No new Lagom registrations.

## Observability

No new logging. The smoke test reads uvicorn's startup log only for the absence of
`Started reloader process`; it checks PID 1 by the owner of `/proc/1`, not by a log line.
Startup logs are plain text without correlation IDs. That is pre-existing and belongs to the
later logging fix, not this spec.

## Evidence from the prototype

A throwaway clone carrying the full change set was built for real with Packer 1.12.0:
- natively on arm64, in 3 min 41 s;
- on amd64 under QEMU, in 14 min 54 s.

Every acceptance criterion above was checked against those images (VERIFIED unless marked):

- `docker image inspect` shows `1000:1000 /home/runner ["/opt/colors-of-meaning/bin/colors-of-meaning"]`
  with `8000/tcp`. `bin/smoke-service` passes in about 3 s on arm64 and also passes on amd64.
- All 83 applicable lock pins are installed exactly, including `torch 2.12.1+cpu`, with no CUDA
  stack. `pip check` is clean, and a tampered hash is rejected.
- All six broken images make the smoke test exit 1 with their own message.
- A stale lock stops `bin/create-service` before packer. `tox -e build`'s own
  `uv sync --locked` exits 1 first; the new export line alone exits 2, as a second guard.
- Full `tox` passed: 2,073 passed, 4 skipped, 100.00% coverage, semgrep 0 findings, mypy clean,
  xenon A. `shellcheck -x ./*.sh bin/*` and `ansible-lint` were clean.
- Not run in GitHub Actions or inside the builder image, so the following are INFERRED:
  - that a failed smoke step skips the push (from the `success()` default on `image-push`);
  - the builder's unpinned `uv` honouring `--locked`.

Three findings from the real builds shaped the criteria:

- **Exit 143 vs 0.** uvicorn 0.51 re-raises SIGTERM after a graceful shutdown. On a native
  kernel, PID 1 ignores that self-signal and exits 0. Under QEMU it exits 143. Both mean a clean
  shutdown; 137 (SIGKILL after the timeout) does not.
- **Cache left behind.** `pip install --no-cache-dir` does not reach pip's isolated build
  environment for the hnswlib sdist, which left 20 MB in `/root/.cache/pip`.
  `PIP_NO_CACHE_DIR=1` removes it.
- **Readiness and queries are decided separately.** `/health/ready` checks the codebook and
  projector on every request (`health_checks.py:53-61,72-80`). Whether `POST /query/palette`
  serves is decided once, at startup, by whether the corpus is present (`main.py:176-180`). The
  README text keeps the two apart.

## Verification of the implementation

The implementation was built for real from the working tree on 2026-12-14 with Packer 1.12.0,
natively on arm64 (about 3.5 min) and on amd64 under QEMU (about 15 min):

- Each task's tests failed on the previous code for their intended reason, and the full `tox`
  gate passed after every task. The final run: 2,077 passed, 100.00% coverage, semgrep 0 findings.
- `bin/smoke-service` passes on both architectures, with `DOCKER_DEFAULT_PLATFORM` set and unset.
  The six broken images each fail with their own message. A missing image and a container name
  already in use each exit 1 and remove nothing the script did not create.
- On both architectures the installed distributions equal the 83 applicable lock pins, the only
  extra being the project wheel. `pip` is absent, `torch` is `2.12.1+cpu`, and there is no CUDA
  stack.
- Without artifacts, `/health/ready` and `POST /query/palette` both answer 503. `reload` is a
  `bool` `False`, the reloader never starts, and `docker stop` exits 0 natively and 143 under QEMU.
- A stale lock stops `bin/create-service` before packer.
- One amd64 attempt crashed under QEMU in the pre-existing `python : Install pip3` apt task, a
  segfault in `python3-pkg-resources`' postinst. The retry and a later build were clean. CI
  builds amd64 natively.
- An independent review, with each finding re-checked by a second reviewer trying to refute it,
  found four defects; all four were fixed and the fixes re-verified as above:
  - the smoke-script README guard was satisfied by the Development-table row;
  - the smoke script could remove a same-named container it did not create;
  - the smoke script failed under the development VM's `DOCKER_DEFAULT_PLATFORM`;
  - the runtime venv carried an unlocked `pip`.
- Still INFERRED: GitHub Actions skipping `Docker:Push` after a failed smoke step, and the builder
  image's `uv` running the export.

## Out of Scope (recorded follow-ups)

These were found while specifying, and are deliberately left for later fixes in the review's
sequence:
- `.env` loses to `application.properties`.
- `extra=forbid` crashes settings construction when a `.env` holds `ANTHROPIC_API_KEY`; this is
  also why the `.claude/CLAUDE.md` claim about `.env` secrets is unverified.
- The health-check semantics, which are review finding 4.
- A `HEALTHCHECK` (not a documented Packer `changes` directive).
- Image slimming: the image is about 3.4 GB, and `build-essential`, `python3-full` and
  `openssh-server` are installed by shared roles.
- Pinning the builder image's `uv`.
- Wrapping YAML parse errors in `ExperimentConfigurationError`.
- The Architecture paragraph's "Images are multi-arch (amd64, arm64)" sentence, which belongs to
  the claims fix.
- Fully hashed builds: pip's build isolation fetches the hnswlib sdist's build dependencies
  without hashes. The README does not claim otherwise.
- Release tags and the weekly re-push of the same version tag, which belong to the CI fix.

## Open Questions

1. **A packaged copy of `configs/base.yaml`, guarded against drift: recommended.** The
   alternatives are:
   - move the file into the package and repoint the 12 CLI defaults, which breaks the
     documented `configs/base.yaml` CLI contract;
   - a symlink, which would be the repository's first and is untested on the VM's shared
     folder;
   - `ENV APP_EXPERIMENT_CONFIG` plus a Packer file copy, which fixes the image but not the
     wheel, and is not checked at PR time.

   The duplicate is 27 lines, and the byte-equality test makes it impossible to change one
   without the other.
2. **A plain venv instead of `pipx`: recommended.** `pipx` cannot install from a hashed
   requirements file (VERIFIED: hashed constraints fail). It also upgrades `pip`, `setuptools`
   and `wheel` unpinned, and its venv lives under the installing user's home. A root-owned venv
   is not writable by the service user.
3. **No smoke test on pull requests.** Building the image needs the builder image and roughly
   4–15 minutes. Spec 031 deliberately kept the PR gate free of the builder-image coupling. PR
   time is covered in-process instead: the config, coercion and `create_app()`-from-an-empty-
   directory tests run in `tox` against the installed wheel and fail on the old code.
