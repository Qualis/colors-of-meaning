# Plan: Runnable service image

## Implementation Strategy

The defect is a stack of three startup faults and a gap in CI. The fix goes from the inside out:

1. **Python first.** Make the installed package start from any directory with a correct `reload`.
   That part can be proved by tox on every PR.
2. **Then the image recipe.** It consumes the fixed package.
3. **Then the smoke test.** It proves the image, and CI uses it as a gate.
4. **Then the prose.** It describes what now exists.

Every task ends green under `tox`, so each one can be committed and reverted on its own.

Two decisions carry the design. Both were settled by a scored comparison of three independent
designs and proved in a real Packer build of a throwaway clone (see SPEC "Evidence"):

- **The default experiment config becomes package data, read through the existing
  `get_resource_path`.** `importlib.resources.files()` is the idiomatic reader, but the tox semgrep
  gate rejects it (`python37-compatibility-importlib2`, VERIFIED). The default is resolved at
  module scope, not lazily. The 3 existing tests that make the patched `get_resource_path` raise
  `FileNotFoundError` for the properties file therefore still see a string default; a
  `default_factory` would call the patched function and break them.
- **The image installs from a hashed `uv export`, not through `pipx`.** The export is generated in
  `bin/create-service` at build time and never committed, so `uv.lock` stays the single source of
  truth and Dependabot lock bumps need no second file. `--locked` makes a stale lock abort the
  build. `--emit-index-url` is mandatory: `torch==2.12.1+cpu` exists only on the PyTorch CPU index
  (VERIFIED: without it pip finds no matching distribution). `--quiet` keeps the 2,100-line export
  out of the CI log that `service.yml` tees and parses.

New files, which follows the prefer-editing rule:
- `src/colors_of_meaning/resources/base.yaml`: the package data itself;
- `bin/smoke-service`: no existing script can host it without breaking `create-service`'s
  `VERSION`-is-last-line contract;
- this spec pair.

One file is deleted: `run.sh`.

## Layer Changes

### Domain Layer (`src/colors_of_meaning/domain/`)
- No change.

### Application Layer (`src/colors_of_meaning/application/`)
- No change.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)
- No source change. The import-time `mkdir` in `FileColorCodebookRepository` stays. The image
  accommodates it with a writable `WORKDIR`.

### Interface Layer (`src/colors_of_meaning/interface/`)
- No source change. `main.py` already resolves `experiment_config` and `reload` through
  `ApplicationSettingProvider`, so it gets the fixes by construction.

### Shared Layer (`src/colors_of_meaning/shared/`, `src/colors_of_meaning/resources/`)

`resources/base.yaml` (new)
- `cp configs/base.yaml src/colors_of_meaning/resources/base.yaml`, a byte-identical copy.

`shared/configuration.py`
- Replace `DEFAULT_EXPERIMENT_CONFIG_PATH = "configs/base.yaml"` with:
  ```python
  DEFAULT_EXPERIMENT_CONFIG_RESOURCE = "base.yaml"
  DEFAULT_EXPERIMENT_CONFIG_PATH = get_resource_path(DEFAULT_EXPERIMENT_CONFIG_RESOURCE)
  ```
- Add `validate_assignment=True` to `ApplicationSettings.model_config`. The bare `setattr` in
  `_apply_property` then runs pydantic's coercion: `'false'` becomes `False`, and an unparseable
  value raises `ValidationError` (`bool_parsing`). The `os.environ` precedence guard in
  `_apply_property` is unchanged.
- Rewrite `ApplicationSettingProvider.get`. It resolves through `_get_overridden_or_configured`,
  which takes the override when `key in self.override_settings` and otherwise uses
  `_get_from_settings`. It then raises the existing
  `ValueError("Host setting not found in properties file or environment")` when
  `key == "host"` and the value is falsy.
- Delete `_get_from_overrides`. `_get_from_settings` keeps only the `hasattr`/`getattr`
  lookup and its `Setting {key} not found` error.

Every new branch has a test on each side, and the methods stay at xenon grade A.

`pyproject.toml`
- `"colors_of_meaning.resources" = ["*.properties", "*.tsv", "*.yaml"]`.

### Build, image and CI

`bin/create-service`
- After `cp build/openapi.json …` and before `packer build`, add:
  ```bash
  uv export --quiet --format requirements.txt --locked --no-dev --no-emit-project --emit-index-url --output-file build/service-requirements.txt
  ```
  The export goes in `build/`, not `dist/`, because `twine check dist/*` would reject it there.
  `set -euo pipefail` is already on, so a stale lock exits 2 before packer and no `VERSION=` line
  is printed.

`infrastructure/packer/service.pkr.hcl`
- Add `locals { venv = "/opt/colors-of-meaning" }`.
- Set `changes = ["USER 1000:1000", "WORKDIR /home/runner", "EXPOSE 8000", "CMD [\"${local.venv}/bin/colors-of-meaning\"]"]`.
- Copy the wheel and `build/service-requirements.txt` to `/tmp/`.
- Replace the `pipx` shell provisioner with one that sets
  `environment_vars = ["PIP_NO_CACHE_DIR=1"]` and runs:
  - `python3 -m venv ${local.venv}`;
  - `pip install --no-cache-dir --require-hashes --no-deps --requirement /tmp/service-requirements.txt`;
  - `pip install --no-cache-dir --no-deps /tmp/${var.whl}`;
  - `pip check`;
  - `python -m pip uninstall --yes pip`, so the venv holds only the locked runtime packages and
    the wheel (the bootstrap `pip` is not in the lock and is not hash-checked);
  - `rm` of both inputs.
- Delete the `run.sh` file provisioner.
- The `runner` user creation (uid/gid 1000, `-m`) is already there and stays.

`infrastructure/ansible/playbook-service.yml`
- Remove `- pipx` from `roles`. The builder and development playbooks still use the role.

`run.sh`
- Delete it. Its only reference is the provisioner removed above.

`bin/smoke-service` (new, mode 100755)
- `set -euo pipefail`. It takes the image as `$1`, with `SMOKE_TIMEOUT_SECONDS` (default 120)
  and `SMOKE_CONTAINER_NAME` (default `colors-of-meaning-smoke-$$`).
- Read the image's platform with `docker image inspect --format '{{.Os}}/{{.Architecture}}'`;
  an image it cannot inspect exits 1 with a message.
- `docker create --pull never --platform <image platform>`, so `DOCKER_DEFAULT_PLATFORM`
  (exported as `linux/amd64` on the arm64 development VM) cannot break a native image. Creation
  fails atomically when the name is in use, and the `EXIT` trap is armed on the returned
  container ID, so the trap only ever removes the container this run created. Then
  `docker start`, and every later command addresses the container by that ID.
- Poll `docker exec <ctr> python3 -c <probe>` every 2 s. The probe opens
  `http://<container's own non-loopback IP>:8000/health/live` with `urllib` and exits 0 only on
  the exact body `{"status": "up"}`. Using the container's own IP catches a `127.0.0.1` bind.
  The loop fails fast if the container stops, and fails after the timeout.
- Require `stat -c %u /proc/1` to be non-zero.
- Fail if `docker logs` contains `Started reloader process`.
- `docker stop -t 10`, then require `ExitCode` to be 0 or 143. `-t` is the short form on both
  sides of the CLI's rename of `--time` to `--timeout`, so no deprecation warning is printed.
- Every failure prints a reason and the container logs to stderr and exits 1. On success it
  prints one summary line.

`.github/workflows/service.yml`
- Insert after `upload-openapi-artifact` and before `image-push`:
  ```yaml
  - id: image-smoke
    name: Docker:Smoke
    shell: bash
    timeout-minutes: 10
    env:
      SERVICE_IMAGE: svanosselaer/colors-of-meaning-service:${{ steps.docker-build.outputs.VERSION }}
    run: |
      ./bin/smoke-service "$SERVICE_IMAGE"
  ```
- No other step changes. `image-push` keeps its default `success()` condition, which is what
  makes the smoke step a gate.

### Docs

`README.MD`
- Add a Development-table row: `./bin/smoke-service <image>` — "Start a service image and check
  it is live, non-root, and stops cleanly".
- Add a `### Service image` subsection after `### API access` with the content the SPEC's docs
  criterion lists. It does not claim a fully hashed build and names no architecture.
- The Architecture paragraph's logging, contract-test and multi-arch sentences are left for the
  claims fix.

## Dependency Injection
- None.

## Task List

Every task is TDD. Write the tests, watch them fail on the current code for the stated reason,
implement, then run the full `tox`. One commit per task on a `042-runnable-service-image`
branch, merged through a pull request so `pr-gate.yml` runs. Conventional-commit subjects, with
no `Co-Authored-By` trailer.

1. [ ] **shared: package the default experiment config.**
   - Tests first:
     - `TestPackagedExperimentConfig` in `test_configuration.py`:
       - `test_should_resolve_default_experiment_config_to_absolute_path_when_unset`;
       - `test_should_match_repository_base_config_when_packaged_config_is_read`, the drift guard,
         which reads through `get_resource_path` so it cannot pass vacuously;
       - `test_should_load_packaged_config_when_working_directory_has_no_configs`.
     - Re-point `test_should_default_experiment_config_when_missing_properties_file` to
       `…_to_packaged_resource_when_properties_file_is_missing`.
     - In `test_configuration_integration.py`, rename and re-point the integration default test.
     - In `test_main_app.py`, add `TestServiceStartsOutsideRepository`, which runs
       `monkeypatch.chdir(tmp_path)`, then `create_app()`, then `/health/live`. It has two tests:
       status 200, and body `{"status": "up"}`.
   - To see RED per test rather than one collection error, add the
     `DEFAULT_EXPERIMENT_CONFIG_RESOURCE` constant first. On the current code, the 7 new or
     re-pointed tests fail, each for its intended reason, and the other 64 in the three files pass
     (VERIFIED). The empty-directory config test asserts `dataset.max_samples == 12000`, a value
     only `base.yaml` supplies, so an empty packaged file fails it.
   - Implement: `resources/base.yaml`, the `pyproject.toml` package data, and the module-scope
     default.
2. [ ] **shared: coerce `reload` and other properties through pydantic.**
   - Tests first:
     - `test_should_parse_reload_as_false_when_properties_file_sets_false`;
     - `test_should_parse_reload_as_true_when_properties_file_sets_true`, renamed from
       `test_should_load_reload_setting_from_properties_file`. Asserting identity with `True`
       makes it RED, because the old code stored the string `'true'`;
     - `test_should_raise_validation_error_when_properties_file_sets_non_boolean_reload`;
     - `test_should_parse_packaged_reload_as_false_when_environment_has_no_overrides`;
     - in `test_main_config.py`,
       `test_should_pass_boolean_false_reload_to_uvicorn_when_packaged_properties_disable_reload`,
       which uses the real provider and a patched `uvicorn.run`, and asserts
       `is_same_as(False)`.
   - Also rename `test_should_handle_reload_setting_from_environment` to
     `test_should_use_environment_reload_when_properties_file_disables_reload`. This one is a
     tightening, not a RED test: it already passes on the current code, because `APP_RELOAD`
     goes through pydantic's env coercion.
   - 5 tests are RED on the current code (VERIFIED).
   - Implement: `validate_assignment=True`.
3. [ ] **shared: resolve overrides by membership and guard the host after resolution.**
   - Tests first:
     - `test_should_return_false_when_reload_is_overridden_to_false`;
     - `test_should_raise_error_when_host_is_overridden_to_empty`.
   - Both are RED on the current code (VERIFIED). The existing host and missing-setting tests
     must stay green unchanged.
   - Implement: the `get` rewrite and delete `_get_from_overrides`.
4. [ ] **image: install from the lock into a root-owned venv, run as `runner`.**
   - Change `bin/create-service`, `service.pkr.hcl` and `playbook-service.yml`, and delete
     `run.sh`.
   - There is no unit-test surface. Verification is task 7.
   - Run `shellcheck -x ./*.sh bin/*` and `ansible-lint -p infrastructure/ansible/playbook-*.yml`,
     both of which must pass.
5. [ ] **ci: add `bin/smoke-service` and the `Docker:Smoke` step.**
   - shellcheck must pass.
   - `python -c 'import yaml; …'` must show the step order: `docker-build`, then `image-smoke`,
     then `image-push`.
6. [ ] **docs: README Service image subsection, Development row, and two guards.**
   - Tests first, in `test_docs_claims_consistency.py`, following its `_read_readme()` pattern:
     - `TestReadmeDescribesServiceImage.test_should_document_liveness_probe_when_reading_service_image_section`;
     - `…test_should_document_smoke_script_when_reading_service_image_section`.
   - Both read only the README's `### Service image` subsection, up to the next heading of any
     level. The whole README would not do: the Development-table row also names the script and
     would satisfy the smoke-script guard on its own. They stay README-only, per the spec 040
     lesson that guard term lists must not scan their own spec.
7. [ ] **verify end to end** (no commit):
   - Run `tox` with all gates and 100% coverage.
   - Run the real image build locally with a copy of the template whose tag repository is
     renamed (for example `spec042-local/colors-of-meaning-service`). Build natively with
     `env -u DOCKER_DEFAULT_PLATFORM`, because the VM exports `linux/amd64`, and QEMU takes about
     15 min against about 4.
   - Run `bin/smoke-service` on that image. It must exit 0.
   - Run it against the six derived broken images (`docker commit --change …` variants). Each
     must exit 1 with its message.
   - Run `docker image inspect` to check `User`, `WorkingDir` and `Cmd`.
   - Compare the installed distributions with `uv.lock`, and confirm `pip` is gone.
   - Run the smoke test with `DOCKER_DEFAULT_PLATFORM` left set, and against a missing image and
     an already-used container name.
   - Point `bin/create-service` at a deliberately stale lock in a scratch clone. It must exit
     non-zero before packer: `tox -e build`'s `uv sync --locked` exits 1 first, and the export
     line on its own exits 2.
   - Remove every container and image the run created.

Coverage of the acceptance criteria:

| Criterion | Task |
|---|---|
| image metadata, start, stop | 4, 5, 7 |
| lock fidelity, root-owned venv | 4, 7 |
| stale lock, `VERSION` last line | 4, 7 |
| smoke script and negatives | 5, 7 |
| `Docker:Smoke` placement | 5 |
| shellcheck | 4, 5 |
| packaged config, drift guard, empty-dir start | 1 |
| env override precedence | 1, existing tests |
| `reload` coercion | 2 |
| override membership, host guard | 3 |
| CLI defaults unchanged | no CLI file changes |
| README section and guards | 6 |
| tox | every task |

## Testing Strategy
- One assertion per test, `test_should_<behaviour>_when_<condition>` names, `assertpy` for
  configuration and settings tests.
- RED before GREEN for every behavioural test. The one exception is the renamed
  environment-`reload` test, a tightening that already passes on the old code. The renamed
  true-`reload` test and the re-pointed integration default are both RED on the old code.
- Unit tests patch `get_resource_path` and `load_properties_file` as the existing ones do.
- Two tests exercise the real installed wheel, with no mocks:
  - the empty-working-directory `create_app()` test;
  - the drift guard.

  tox installs the package non-editable (`tox.ini:12`), so these prove that the **wheel** ships
  `base.yaml`, not just the source tree.
- No pytest test touches Docker: tox has no `docker.sock`, and the gate must stay hermetic. The
  image is proved by `bin/smoke-service` in `service.yml` and in task 7.
- Iterate against `/tmp/.tox/default` with a non-editable reinstall for mypy, then finish with a
  plain `tox`. A new package-data file only appears after a reinstall.
- `uv sync` for any direct test run needs `--compile-bytecode`. Without it, `-W error` trips on
  third-party docstrings at collection.

## Observability Plan
- No new log statements. The smoke test relies on uvicorn's existing startup lines.
- Plain-text startup logs and the missing correlation-id formatter are a pre-existing gap,
  tracked by the later logging fix.

## Risks and Mitigations
- **Risk:** the builder image installs `uv` unpinned on its weekly rebuild. A uv ≥ 0.14 fails
  `required-version` (`pyproject.toml:93`), and now also fails `uv export`.
  **Mitigation:** this is not a new failure mode: the same ceiling already breaks `tox -e build`
  in the same script first. It is recorded as the "pin the builder's uv" follow-up. Today PyPI's
  latest is 0.13.15, inside the window (VERIFIED).
- **Risk:** the smoke step's skip-the-push behaviour is INFERRED, not observed on GitHub.
  **Mitigation:** `image-push` has no `if:`, so the `success()` default applies. The first run on
  the PR's merge commit is watched, and the six negative images prove the script's exit codes
  locally.
- **Risk:** the exit code after `docker stop` differs by kernel: 0 natively, 143 under QEMU or
  with `--init`. **Mitigation:** accept both and reject 137. A shell as PID 1 still fails
  (VERIFIED).
- **Risk:** `configs/base.yaml` and the packaged copy drift. **Mitigation:** the byte-equality
  test fails on any one-sided edit (VERIFIED by appending a line).
- **Risk:** a wheel built without `base.yaml` fails at API import, because the module-scope
  `get_resource_path` raises. **Mitigation:** that is the intended fail-fast. The CLIs never
  import `shared.configuration` (VERIFIED by grep), so only the API is affected, and the
  empty-directory test catches it at PR time.
- **Risk:** the image is about 3.4 GB, and the hnswlib sdist compiles during the build (about
  2 min native, about 12 min under QEMU). **Mitigation:** out of scope. Recorded as
  image-slimming. The install step adds no time over the current pipx path.
- **Risk:** `validate_assignment=True` makes a malformed `application.properties` fail the API
  at import. **Mitigation:** intended. The packaged file holds only `reload=false` and
  `host=0.0.0.0`, both valid, and a test pins the failure mode.
