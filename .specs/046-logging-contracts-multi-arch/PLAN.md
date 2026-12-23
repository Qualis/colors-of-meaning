# Plan: Make the logging, contract-test and multi-arch claims true

## Prerequisite

PR #32 merges, and this branch is rebased onto the new `main` before commit 1 is gated. The
uncommitted `tox.ini` and `docs/security/audit-suppressions.md` edits in the working tree are PR
#32's. Snapshots are built from `HEAD` plus explicitly named paths, never `git add -A`, so those
edits cannot enter a spec 046 commit before the rebase removes them.

## Implementation Strategy

Six commits, inside out. Each passes the full `tox` gate on its own, with the gate tools CI
installs (tox-uv 1.40.1, uv 0.14.0):

1. The correlation-id accessors and the JSON logging adapter, tested in isolation, with no callers
   yet.
2. Wire them in: one id per CLI run, one per request, the 41 call sites, the audit event, and the
   smoke-test check.
3. The API contract: declared responses, enums, the liveness 503, the snapshot and the
   conformance tests, and the test renames.
4. The typed `effort` and the autospecced SDK mock.
5. The multi-arch service build and its guard tests.
6. The docs, the docs guards, the ROADMAP, the approved `.claude/` edits and the SPEC's
   verification section.

Existing files are edited wherever possible. Nine new files are needed. Each new source module
has no existing home, and each test module mirrors its source module, as the suite does
throughout:

| New file | Why it cannot be an edit |
|---|---|
| `src/colors_of_meaning/shared/correlation_id.py` | Shared state every layer reads; no shared module owns context |
| `src/colors_of_meaning/infrastructure/observability/json_logging.py` | The empty `observability/` package exists for exactly this |
| `src/colors_of_meaning/interface/api/correlation_id_middleware.py` | `api/main.py` is already the composition root; the middleware is its own unit |
| `src/colors_of_meaning/interface/cli/entry_point.py` | Shared by all 23 CLI modules |
| `tests/colors_of_meaning/shared/test_correlation_id.py` | Mirrors its module |
| `tests/colors_of_meaning/infrastructure/observability/test_json_logging.py` | Mirrors its module; the test package already exists |
| `tests/colors_of_meaning/interface/api/test_correlation_id_middleware.py` | Mirrors its module |
| `tests/colors_of_meaning/interface/cli/test_entry_point.py` | Mirrors its module |
| `tests/colors_of_meaning/interface/api/openapi_contract.json` | The committed snapshot |

The snapshot and conformance tests go in `test_main_app.py`, replacing `TestQueryApiContract`. The
build-definition guards go in `tests/colors_of_meaning/shared/test_docs_claims_consistency.py`,
beside the README service-image guards they extend.

## Layer Changes

### Domain Layer (`src/colors_of_meaning/domain/`)

No change.

### Application Layer (`src/colors_of_meaning/application/`)

- 16 use-case modules (19 call sites): `str(uuid.uuid4())` becomes `current_correlation_id()`,
  and `import uuid` goes where it is no longer used.
  - Where a use case takes a `correlation_id` parameter defaulting to a fresh uuid
    (`compare_structure_objectives_use_case.py:68`, `rate_distortion_sweep_use_case.py:39`), the
    default becomes `None` and resolves to `current_correlation_id()`.
  - `generate_book_use_case.py:53` mints one id per `execute`; it reads the current id instead.
- `query_by_palette_use_case.py`: a module logger and one INFO event, "Palette query served",
  with `palette_size`, `k`, `match_count` and `correlation_id`.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

- `observability/json_logging.py`:
  - `JsonLinesFormatter`:
    - It writes `timestamp`, `level`, `logger`, `message` and `correlation_id`, then the
      record's extra attributes in sorted order, then `exception` when `exc_info` is set.
    - Extra attributes are every attribute absent from a bare `LogRecord`. That set is computed
      once from a bare record, so it also covers 3.12's `taskName`.
    - `timestamp` comes from `record.created`, in UTC.
    - It serialises with `json.dumps(..., default=str, ensure_ascii=False, allow_nan=False)`.
      On `ValueError` it serialises again from a copy whose non-finite floats, at any depth, are
      replaced with `str(value)`.
    - The extras selection, the exception rendering and the non-finite walk are module-level
      helpers, which keeps the class at xenon grade A.
  - `CurrentStderrHandler(logging.StreamHandler[TextIO])`: `stream` is a property returning
    `sys.stderr` at call time, with a setter that ignores the value. This follows
    `logging.lastResort`'s `_StderrHandler`.
  - `CorrelationIdFilter`: sets `record.correlation_id = current_correlation_id()` only if the
    record has none, and always returns `True`.
  - `configure_logging(level: int = logging.INFO) -> None`: on the `colors_of_meaning` logger,
    adds one `CurrentStderrHandler` carrying the formatter and filter unless one is already
    there, then sets the level. It touches no other logger.
- 7 adapter modules: the same call-site swap.
- `generation/anthropic_text_generator_adapter.py:92`: returns
  `OutputConfigParam(effort=self._config.effort)` and drops the `cast` import.

### Interface Layer (`src/colors_of_meaning/interface/`)

- `api/correlation_id_middleware.py`:
  - `CORRELATION_HEADER = "X-Correlation-ID"` and a compiled `[A-Za-z0-9._-]{1,128}`, applied
    with `fullmatch`.
  - A pure ASGI `CorrelationIdMiddleware(app)`. A non-`http` scope passes straight through.
    For `http` it reads the header (latin-1 decoded, as ASGI specifies), keeps it if valid and
    otherwise passes `None`, and runs the rest of the request inside
    `with correlation_id_scope(value) as correlation_id:`.
  - It wraps `send` to append the header to `http.response.start`.
  - On an exception it calls `logger.exception("Unhandled request error", extra=...)` and
    re-raises. Leaving the `with` block restores the id bound before the request.
- `api/main.py`: `create_app()` first calls `configure_logging()` and `bind_correlation_id()`,
  passes the startup id into the startup log calls, and calls
  `app.add_middleware(CorrelationIdMiddleware)`. The `_correlation_id` helper at `:58-59` goes.
- `api/controller/health_controller.py`:
  - the `_correlation_id` helper goes;
  - the healthy-probe event drops to DEBUG;
  - liveness takes `response: Response` and sets 503 when unhealthy;
  - both routes get `responses={503: {"model": ..., "description": ...}}`.
- `api/controller/query_controller.py`:
  - Both routers register `/query/palette` with the same `name="query_by_palette"`, description
    and `response_description`.
  - Both use one module constant, annotated so mypy accepts it for FastAPI's invariant parameter:
    `QUERY_PALETTE_RESPONSES: Dict[Union[int, str], Dict[str, Any]] = {200: {"model":
    PaletteQueryResponseDTO, "description": ...}, 503: {"model": QueryUnavailableDTO,
    "description": ...}}`.
  - With every field shared, the two corpus states produce one operation and one operation id.
- `api/data_transfer_object/health_dto.py`: `status: Literal["up", "down"]` and
  `status: Literal["ready", "not_ready"]`.
- `cli/entry_point.py`: `run_cli(main: Callable[[ArgsT], None], args_type: type[ArgsT]) -> None`
  calls `configure_logging()`, then `bind_correlation_id()`, then `main(tyro.cli(args_type))`.
- 23 CLI modules:
  - each `__main__` block becomes `run_cli(main, <Args>)`;
  - the now-unused `import tyro` goes from each (ruff F401).
- 12 CLI modules: the call-site swap. Where a CLI mints an id and passes it to a use case
  (`compare_objectives.py:649`, `rate_distortion.py:630`), it passes `current_correlation_id()`.
- `cli/generate.py:55`: `effort: Effort = "high"`, with `Effort` the shared `Literal` alias.

### Shared Layer (`src/colors_of_meaning/shared/`)

- `correlation_id.py`: one `ContextVar[Optional[str]]` named `colors_of_meaning_correlation_id`,
  defaulting to `None`, and three functions:
  - `bind_correlation_id(value: Optional[str] = None) -> str` binds `value`, or a fresh `uuid4`
    when it is `None`, and returns the bound id. `run_cli` and `create_app` call it.
  - `correlation_id_scope(value: Optional[str]) -> Iterator[str]`, a
    `contextlib.contextmanager` that binds like `bind_correlation_id`, yields the id, and resets
    the variable's token on exit. The middleware uses it.
  - `current_correlation_id() -> str` returns the bound id, binding a fresh one when none is
    bound, so it never returns an empty value.
- `synesthetic_config.py:77`: `effort: Effort = "high"`, where `Effort = Literal["low",
  "medium", "high", "xhigh", "max"]` is defined, so the CLI and the config share it.

### Outside `src/`

- `bin/smoke-service`: after the liveness loop, a second in-container probe sends
  `GET /health/ready` with `X-Correlation-ID: smoke-<pid>`. It expects 503, because the image
  ships no artifacts, and prints the echoed header. The script then evaluates two checks and
  reports every one that fails before exiting non-zero:
  - the echoed value is the one sent;
  - `docker logs` holds a line that parses as JSON with that `correlation_id`.

  The unhealthy-probe WARNING is that line. The probe runs after `uvicorn.run` has applied its
  own `dictConfig`, so it proves the package handler still writes in the running service.
- The multi-arch files are listed under task 10.

## Dependency Injection

No container change. `create_app()` adds the middleware to the app it builds. The query
conformance and snapshot tests build `create_app()` with the corpus loaders patched, as the
suite already does. The health conformance tests do not build the real health checker, whose
readiness reads the git-ignored `artifacts/` and whose liveness cannot fail. They mount
`create_health_controller(MagicMock(spec=HealthUseCase))` on a bare FastAPI app, as
`test_health_controller.py` does, with a fixed result for each outcome.

## Commits

| # | Subject | Contents |
|---|---|---|
| 1 | `feat(observability): emit the package's logs as JSON lines` | `shared/correlation_id.py`, `infrastructure/observability/json_logging.py`, their tests, and the SPEC and PLAN |
| 2 | `feat(logging): give each CLI run and each request one correlation id` | middleware, `run_cli`, `create_app` wiring, the 41 call sites, the 23 `__main__` blocks, the audit event, the DEBUG probe, the invariant test, the inverted and renamed tests, `bin/smoke-service` |
| 3 | `feat(api): declare every response and pin the OpenAPI contract` | `responses=`, one query operation, the enums, the liveness 503, the snapshot fixture and tests, the conformance tests, the renames |
| 4 | `fix(generation): type effort so mypy checks it against the SDK` | the `Effort` alias, the CLI and config fields, no `cast`, autospec in the adapter tests |
| 5 | `feat(ci): build and publish the service image for amd64 and arm64` | `service.pkr.hcl`, `bin/create-service`, `build-service.sh`, `create-latest.sh`, `service.yml`, the build-definition guard tests |
| 6 | `docs: make the logging, contract and multi-arch claims true` | README, `docs/cli.md`, `docs/design.md`, ROADMAP, the approved `.claude/` edits, the docs guards, the SPEC's verification section |

Each commit's tree is snapshotted with a temporary `GIT_INDEX_FILE` from `HEAD` plus named
paths, gated in a clean worktree, and committed only on the owner's approval, as in specs
042-045.

## Task List

1. [ ] **shared + infrastructure: correlation id and JSON logging** (commit 1)
   - Write the tests first, then the two modules.
   - Every test that binds an id runs inside `contextvars.Context().run(...)`, so no id leaks
     across tests under `--random-order`.
   - Formatter tests use hand-built `LogRecord`s. They include extras holding `NaN`, `inf` and a
     nested list with `nan`, and parse the output strictly with `json.loads(line,
     parse_constant=<raise>)`.
   - Handler tests attach to a throwaway logger, patch `sys.stderr` after construction, and
     remove the handler in `finally`.
   - Tests of `configure_logging` use a fixture that saves the package logger's handlers and
     level, clears them (`handlers[:] = []`, `setLevel(NOTSET)`), and restores both afterwards.
     A full run imports `api/main.py` at collection, which has already attached the handler.
     These tests cover:
     - one handler attached after two calls;
     - the level set;
     - the root logger's handlers and level unchanged, under a fixture that saves and restores
       the root logger;
     - `logging.config.dictConfig` and `logging.basicConfig` never called (patched).
2. [ ] **interface: middleware, `run_cli`, `create_app`** (commit 2)
   - Middleware tests through TestClient on a minimal Starlette app:
     - a valid inbound id is echoed;
     - an absent one is minted and echoed;
     - an invalid one is replaced: 129 characters, a space, an embedded newline, a trailing
       newline (`"abc\n"`);
     - a record logged inside an async endpoint carries the response's header value;
     - a record logged inside a sync endpoint, which Starlette runs in its thread pool, does too;
     - with `TestClient(raise_server_exceptions=False)`, an exception is logged at ERROR with the
       id, and `response.text == "Internal Server Error"`, which only Starlette's error
       middleware sends;
     - with the default `TestClient`, the exception escapes (`pytest.raises(RuntimeError)`), so a
       middleware that swallowed it would fail;
     - a `lifespan` scope passes through.
   - Restore test, driven directly, not through TestClient. TestClient runs the app in its own
     thread and context, so it cannot see a leak. Inside
     `contextvars.Context().run(asyncio.run, drive())`, the test binds `"outer"`, awaits
     `CorrelationIdMiddleware(stub_app)(scope, receive, send)` with an inbound `"inner"`, and
     asserts `current_correlation_id() == "outer"`.
   - `run_cli` tests, each in a fresh `contextvars.Context()` and under the package-logger
     fixture from task 1:
     - it attaches the handler;
     - `main` receives the args tyro parsed from a patched `sys.argv`;
     - the id `main` captured equals `current_correlation_id()` after `run_cli` returns, and is
       not a sentinel the test bound beforehand. This proves `run_cli` binds before `main`.
       Lazy binding would let a truthiness check pass even if it bound after.
   - `create_app` tests:
     - the middleware is installed;
     - in a fresh `Context` with `bind_correlation_id` patched to bind a known value, every
       startup record carries that value.
3. [ ] **swap the call sites** (commit 2)
   - The 41 sites in 37 modules, the two `correlation_id` defaults, and the
     `generate_book_use_case` per-execute id.
   - Invert `test_evaluate_interpretability_use_case.py:356-360` to require one id across the
     run's events.
   - Rename `test_compare_structure_objectives_use_case.py:227` to
     `test_should_log_each_arm_and_seed_when_executed`, which is what it asserts. `:233` already
     asserts the id.
4. [ ] **audit event and probe level** (commit 2)
   - `QueryByPaletteUseCase` logs one event, with one test per field.
   - Two new probe tests, using
     `caplog.at_level(logging.DEBUG, logger="colors_of_meaning.interface.api.controller.health_controller")`:
     - the healthy record's `levelno` is DEBUG;
     - the unhealthy record's is WARNING.

     The level goes on the module logger: after collection the package logger is pinned at
     INFO, so a root-only `at_level` passes alone and fails in the full suite. No existing test
     covers the probe's log.
5. [ ] **invariant test** (commit 2)
   - In `tests/colors_of_meaning/test_architecture.py`, an AST walk over `src/colors_of_meaning`
     checks two things:
     - no `uuid.uuid4()` or `uuid4()` call outside `shared/correlation_id.py`;
     - every `if __name__ == "__main__":` block under `interface/cli/` (23 today, all tyro)
       calls `run_cli`.
   - `src/colors_of_meaning/__main__.py` is outside `interface/cli/` and is not covered.
   - Helpers keep each test grade A for xenon.
6. [ ] **smoke check** (commit 2)
   - The probe and the two checks in `bin/smoke-service`. They are verified on a locally built
     image in task 11, since the script needs a container.
7. [ ] **declared responses** (commit 3)
   - The query and health controllers, the liveness 503 and the enums.
   - `test_health_controller.py:122` calls `liveness_handler()` with no arguments. It becomes
     `liveness_handler(Response())`, as the readiness test at `:130` does.
   - A new direct-call test asserts the passed `Response` gets `status_code == 503` when liveness
     is unhealthy.
8. [ ] **OpenAPI snapshot and conformance** (commit 3), in `test_main_app.py`
   - The projection is built by per-level helpers, each grade A for xenon:
     - `_project_paths`;
     - `_project_operation`;
     - `_project_responses`, keyed by status code, never by list position;
     - `_own_schemas`.
   - Two projection tests, one per corpus state. Each compares `json.loads(fixture)` with the
     projection as dicts.
   - On a mismatch the test writes `json.dumps(projection, indent=2, sort_keys=True)` to the
     git-ignored `build/openapi_contract.json`, next to the `build/openapi.json` the suite already
     writes. Its message names `cp build/openapi_contract.json
     tests/colors_of_meaning/interface/api/openapi_contract.json`.
   - Conformance tests, one per interaction: query 200, 422 and 503; ready 200 and 503; live 200
     and 503. Each asserts `assert_that(_conformance_violations(openapi, method, path,
     response)).is_empty()`.
     - The helper checks that the status code is declared for the route.
     - It resolves the declared `$ref` to a DTO class through an explicit name-to-class map and
       validates the body.
     - A 422 body is validated against a test-local Pydantic mirror of FastAPI's
       `HTTPValidationError` (`detail: List[{loc, msg, type}]`).
   - Health outcomes come from the stubbed controller described under Dependency Injection.
   - Replace `TestQueryApiContract`.
   - Rename `test_use_case_contracts.py` to `test_use_case_orchestration.py`, and its classes
     from `…Contract` to `…Orchestration`. Only a historical spec 044 plan mentions the old name.
9. [ ] **typed effort and autospec** (commit 4)
   - The `Effort` alias, the CLI and config fields, and no `cast`.
   - A tyro test asserts that `--effort hihg` exits with a usage error.
   - The adapter tests build their client as
     `SimpleNamespace(messages=create_autospec(Messages, instance=True))`. The stream context
     manager is reached through `.return_value.__enter__.return_value`.
   - A scratch mutation of `effort` to an invalid literal must fail mypy.
10. [ ] **multi-arch service build** (commit 5)
    - `service.pkr.hcl`:
      - sources `amd64` and `arm64`, each with `platform`, a container named
        `packer-service-<arch>`, and `ansible_host=packer-service-${source.name}`;
      - `sources = ["source.docker.amd64", "source.docker.arm64"]`;
      - `variable "repository"`, defaulting to `svanosselaer/colors-of-meaning-service`;
      - tags `["${var.version}-${source.name}"]` under `var.repository`.
    - `bin/create-service [arch]`:
      - reads `architecture=${1:-}`, safe under `set -u`;
      - runs `packer build ... ${architecture:+-only=docker.${architecture}} ...`;
      - drops the `cp build/openapi.json "build/${version}.json"` line;
      - still prints `VERSION=<version>` last, for the workflow output.
    - `build-service.sh`: passes `"$@"` to `./bin/create-service`.
    - `create-latest.sh <image> [version]`:
      - With no version, today's commands, byte for byte.
      - With a version, one `&&` chain: create and push `:${version}` from `:${version}-amd64` and
        `:${version}-arm64`, then create and push `:latest` from the same two. Any failure exits
        non-zero before `latest` moves.
    - `service.yml`:
      - top-level `concurrency`, in block style:
        ```yaml
        concurrency:
          group: build-service-${{ github.ref }}
          cancel-in-progress: false
        ```
      - the `build` job takes the `builder.yml` matrix and
        `runs-on: ${{ matrix.configuration.runner }}`;
      - Test runs on amd64 only (`if: matrix.configuration.platform == 'amd64'`);
      - Docker:Build runs `./build-service.sh ${{ matrix.configuration.platform }}`;
      - a new amd64-only `OpenAPI:Stage` step runs
        `cp build/openapi.json "build/${{ steps.docker-build.outputs.VERSION }}.json"`;
      - the `pytest` and `openapi` uploads use
        `if: ${{ always() && matrix.configuration.platform == 'amd64' }}`;
      - Smoke uses `:${VERSION}-${platform}`;
      - Push runs `./push.sh service "${VERSION}-${platform}"`, with
        `if: github.ref == 'refs/heads/main'`;
      - a new `service-latest` job (`needs: build`, same `if`) logs in and runs
        `./create-latest.sh service "${{ needs.build.outputs.VERSION }}"`;
      - the disabled mock and documentation jobs are left as they are.
    - On the job output: a matrix job's output comes from whichever leg sets it last. Both legs
      build the same commit, so the version is the same. If it ever differed, `docker manifest
      create` would fail on the missing `<version>-<arch>` tag rather than publish a mixed
      manifest.
    - Guard tests in `test_docs_claims_consistency.py`, one assertion each, parsing YAML with
      PyYAML. They assert:
      - the template declares `linux/amd64` and `linux/arm64/v8`;
      - its tags contain no `latest`;
      - the matrix pairs `arm64` with `ubuntu-24.04-arm`;
      - `jobs.build.runs-on` is `${{ matrix.configuration.runner }}`;
      - `service-latest`'s `if` is exactly `github.ref == 'refs/heads/main'`;
      - its step runs `create-latest.sh service` with `needs.build.outputs.VERSION`;
      - `concurrency` exists with `cancel-in-progress: false`;
      - `create-latest.sh`'s no-version branch still amends `:amd64` and `:arm64`.
11. [ ] **local image verification** (no commit)
    - In a clean clone with no `build/` directory, run
      `env -u DOCKER_DEFAULT_PLATFORM PKR_VAR_repository=spec046-local/colors-of-meaning-service ./bin/create-service arm64`
      on the VM's Packer 1.12.0. This is the real script, end to end. Nothing is pushed.
    - Run `bin/smoke-service` on the `<version>-arm64` image, and require exit 0.
    - Run `./bin/create-service` with no argument and a `packer` shim first on `PATH`, which
      prints its arguments. The shim must show both sources selected and no `-only`.
    - Build main's image from a clean clone of `main` with a template copy whose repository is
      renamed. Main's script still copies `build/openapi.json`, so give it a placeholder.
    - Run the new `bin/smoke-service` against main's image. It must report both failures: no
      echoed id, and no JSON line with the id.
12. [ ] **docs and approvals** (commit 6)
    - README:
      - the paragraph from the SPEC;
      - the `### Service image` section (:505-515);
      - the Development table's smoke-service row (:487).
    - `docs/cli.md:522-523`.
    - `docs/design.md`: the dependency-injection sentence, a logging paragraph, and the module map
      entries.
    - The ROADMAP entry.
    - The Decision 15 edits, if approved.
    - In `test_docs_claims_consistency.py`, two guards:
      - "consumer-driven" stays out of README.MD, `docs/design.md` and `docs/cli.md`;
      - the header name in the README equals `CORRELATION_HEADER`.
    - The SPEC's verification section.
13. [ ] **branch run** (no commit; after the Prerequisite; owner approval at the time)
    - Run `gh workflow run "Build Service" --ref 046-logging-contracts-multi-arch`.
    - Confirm from the logs:
      - both legs build and smoke;
      - the arm64 leg's `df -h` leaves room;
      - Push and `service-latest` are skipped.
14. [ ] **after merge**
    - Read the first `main` run's log, and confirm both legs pushed their tags and
      `service-latest` pushed `:<version>` and `:latest`.

## Acceptance Criteria Coverage

| SPEC section | Tasks |
|---|---|
| Prerequisite | before task 1, and before task 13 |
| Logging output | 1, 2, 4 |
| Correlation | 2, 3, 4, 5, 6, 11 |
| API contract | 7, 8, 9 |
| Multi-arch service image | 10, 11, 13, 14 |
| README and docs | 12 |
| Gate | every commit; the regeneration check below |

## Testing Strategy

- One assertion per test, named `test_should_<behaviour>_when_<condition>`; `assertpy` for the
  plain-value tests.
- New tests bind ids only inside a fresh `contextvars.Context()`. Importing `api/main.py` runs
  `create_app()`, which binds one id for the whole session. No test asserts that ids differ
  across tests, so that binding is harmless.
- Only the `configure_logging` and `run_cli` tests touch the package logger. They run under the
  fixture that clears and restores its handlers and level.
- Mutation targets: each must make at least one test fail, applied one at a time to the commit's
  code and recorded in the SPEC.
  1. The filter overwrites an existing id.
  2. `configure_logging` attaches a second handler.
  3. `configure_logging` adds a handler to the root logger.
  4. The handler caches the stream at construction.
  5. The formatter writes a bare `NaN`.
  6. The middleware echoes an invalid inbound id, including `"abc\n"`.
  7. The middleware skips the echo.
  8. The middleware does not restore the previous id.
  9. The middleware swallows the exception.
  10. `run_cli` binds the id after `main`.
  11. `create_app` does not bind a startup id.
  12. A use case mints its own `uuid4`.
  13. The audit event drops `k`.
  14. The healthy probe logs at INFO.
  15. The query 200 response is not declared.
  16. Liveness returns 200 when down.
  17. The `effort` `cast` comes back. mypy cannot see it: a dict display is never the TypedDict
      type, so `warn_redundant_casts` never fires. An AST guard in `test_architecture.py` fails
      instead. Widening either `effort` field to `str` fails mypy.
  18. `create-latest.sh` builds a manifest list from the wrong tags, with or without a version
      (guard tests that run the script against a recording `docker`).
  19. `service-latest` is set to `if: false` (guard test).
  20. The smoke script against main's image (task 11).
- Real tox for every SDK-sensitive test: the fast venv has `anthropic` 2.16.0 against 2.19.0 in
  `uv.lock`, and `fastapi` 0.165.0 against 0.166.0.
- Regeneration check: `./bin/generate --only compass` produces byte-identical reports, since logs
  reach only stderr.

## Observability Plan

This spec is the observability work. The plan delivers the following:

- **JSON log lines.** The application's records reach stderr as JSON lines.
- **Correlation ids.** Each CLI run has one id, and so does each HTTP request. A request's id is
  honoured from or echoed in `X-Correlation-ID`.
- **Correlated errors.** An unhandled exception is logged with the request's id.
- **Audit events.** A palette query logs one event.

Metrics and tracing stay unimplemented.

## Risks and Mitigations

- **The pillow advisory blocks the gate.**
  → The Prerequisite: PR #32 merges, then the rebase, before any gate run or branch run.
- **Import-time configuration.** `api/main.py` runs `create_app()` at import, so the package
  logger is configured for the whole test session.
  → The prototype ran the full suite in that state: 2,424 passed, random order, no logging
  errors. The handler resolves `sys.stderr` on write, and `configure_logging` is idempotent.
  Tests that need a bare package logger clear and restore it.
- **Tests that cannot fail.** TestClient isolates context, and lazy binding hides a missing
  bind.
  → Restore is tested by driving the middleware directly. Binding is tested by identity against
  a sentinel. Exception propagation is tested with the default TestClient. Each mutation target
  above is applied once.
- **ContextVar leakage between tests.**
  → New tests bind only inside a fresh context. Existing tests assert truthy or explicit ids, and
  the inverted test asserts equality within one run.
- **The first arm64 Build Service run.** `bin/create-service` has never run inside the arm64
  builder, and disk headroom on `ubuntu-24.04-arm` is unmeasured.
  → Task 11 runs the real script natively on arm64 with no `build/` directory, and task 13 runs
  the branch workflow. Task 13 reads the arm64 leg's `df -h` output.
- **The manifest step is proven only on `main`.**
  → It uses the same `docker manifest` commands that `create-latest.sh` runs for builder and
  development every week. The guards pin its wiring, and task 14 reads the first `main` run. A
  failure there leaves the per-arch tags pushed and the previous `latest` in place.
- **Test does not gate the arm64 push.**
  → An amd64 Test failure after the arm64 push leaves a stray `<version>-arm64` tag and no
  manifest. This is accepted (Decision 13).
- **Builder drift now hits two legs.**
  → Test runs on amd64 only. The arm64 leg's build runs `tox -e build` and the `uv export`,
  exposed to the same drift as the amd64 leg.
- **Snapshot churn on FastAPI or Pydantic bumps.**
  → The projection leaves out FastAPI's own schemas and version-dependent details. It was
  identical across FastAPI 0.115 to 0.166 and pydantic 2.11 to 2.14. A mismatch writes the
  replacement.
- **Log volume in CLI runs.** Every INFO event now reaches stderr.
  → These are the audit events the README promises. Reports are written to files, never from
  stderr.
- **Echoing an untrusted header.**
  → The whole value must match a 128-character allow-list before it is used.
- **`.claude/` edits.**
  → They happen only with the owner's approval of Decision 15. Otherwise the PR says those lines
  are unchanged.
