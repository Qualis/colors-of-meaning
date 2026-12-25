# Feature: Make the logging, contract-test and multi-arch claims true

## Overview

README.MD:536-538 ends the architecture section with four claims:

> Dependency injection uses [Lagom](https://github.com/meadsteve/lagom). Logging is structured with
> correlation IDs. Service interactions are covered by consumer-driven contract tests. Images are
> multi-arch (amd64, arm64), built with Packer and Ansible.

Review fix #5 asked for the logging, contract-test and multi-arch claims to be implemented or
deleted. The investigation for this spec found all three false or partly false on `main`
(3cade12):

- **Logging.** Nothing in `src`, `bin`, `tox.ini`, `pyproject.toml` or the service image
  configures logging, so all 50 INFO events print nothing. The 4 WARNING and ERROR records reach
  stderr only through Python's last-resort handler, as bare messages with no level, logger or id.
  39 of the 54 log calls mint a fresh `uuid4` for that one record. So every request, and most CLI
  runs, log under many ids. Only the `compare_objectives` and `rate_distortion` CLIs thread one
  id through their use case.
- **Contract tests.** No consumer-driven contract test exists. The four test sites named
  "contract" are use-case unit tests, a producer test whose schema check is circular, and two
  port-conformance tests. The investigation also found two defects in the API contract the
  service publishes: `GET /health/ready` returns a 503 it does not declare, and the OpenAPI
  document CI publishes for `POST /query/palette` has no 200 response.
- **Multi-arch.** The builder and development images are built natively on amd64 and arm64 and
  published under multi-arch `latest` tags. The service image, the one the README describes, is
  built and pushed for amd64 only.

On 2026-12-22 the owner chose to implement all three rather than reword them away:

- **Logging:** the application's logs become JSON lines on stderr, with one correlation id per
  CLI run and one per HTTP request.
- **Contracts:** the API's declared responses become complete and are pinned by a committed
  OpenAPI snapshot, and the Anthropic adapter's one untyped request field gets a type, so mypy
  checks every request field against the SDK. The claim is reworded without "consumer-driven",
  because no provider verifies a consumer's expectations here.
- **Multi-arch:** the service image is built natively for amd64 and arm64 and published as
  multi-arch manifest lists.

The README's dependency-injection sentence shares the paragraph and is only partly true, so it is
reworded in the same change.

## User Stories

- As an operator running the service, I want each log line to be machine-readable and to carry the
  id of the request that produced it, so I can follow one request through the logs and quote that
  id back from the response header.
- As a researcher running a CLI, I want every event of one run to share an id, so a run's audit
  trail can be pulled out of a shared log.
- As an API consumer, I want the OpenAPI document to declare every status code each route returns
  by design, the same document whether or not the corpus is loaded, and a test that fails if it
  drifts. An unhandled-error 500 is the one undeclared response.
- As an evaluator reading the README, I want every claim in the architecture paragraph to be true
  and guarded by a test, so I can trust the rest of it.
- As someone on an arm64 host, I want to pull the service image and get a native build.

## Prerequisite

PR #32, which suppresses the pillow ImageMath advisory CVE-2026-137940, merges first, and this
branch is rebased onto the new `main`. Until then, `tox` fails at pip-audit on every commit, and
the Build Service branch run fails at Test. The uncommitted `tox.ini` and
`docs/security/audit-suppressions.md` edits in this working tree are PR #32's. They are kept out
of every spec 046 snapshot and disappear in the rebase.

## Acceptance Criteria

### Logging output

- [ ] Given a CLI run through its `python -m` entry point, when it logs at INFO or above, then
      each record reaches stderr as one JSON object per line.
- [ ] Each JSON line carries `timestamp` (UTC, ISO 8601), `level`, `logger`, `message` and
      `correlation_id`, followed by the record's `extra` fields. A record with `exc_info` also
      carries `exception`, the formatted traceback. Values JSON cannot encode are rendered with
      `str`. Non-finite floats (`NaN`, `Infinity`), at any depth, are written as strings, so each
      line parses as strict JSON.
- [ ] Only the `colors_of_meaning` package logger is configured. The root logger's handlers and
      level, uvicorn's loggers and every other library's handlers are untouched.
- [ ] pytest's `caplog` still sees every record the package logger's level lets through. Once
      the API module is imported, that level is INFO, so a DEBUG test sets the level on the
      module or package logger.
- [ ] Configuring logging twice in one process attaches one handler, not two.
- [ ] The handler resolves `sys.stderr` when it writes, so a handler created while a test had
      replaced stderr does not write to a closed stream later.

### Correlation

- [ ] Every event of one CLI run carries the same correlation id, from the CLI's own startup event
      to the last use-case and adapter event.
- [ ] Every event logged while handling one HTTP request carries the same id, including events
      from sync endpoints, which Starlette runs in its thread pool.
- [ ] A request header `X-Correlation-ID` whose whole value matches `[A-Za-z0-9._-]{1,128}` is
      used as the request's id. The check uses `fullmatch`, so a trailing newline fails it.
      Otherwise an id is generated. The response carries the id in `X-Correlation-ID`.
- [ ] An unhandled exception while handling a request is logged at ERROR, with the request's id
      and the traceback, before it propagates. Starlette's outermost error middleware then sends
      the 500, without the header (Decision 7).
- [ ] The API's startup events, emitted when `create_app()` runs, share one id, which
      `create_app()` binds.
- [ ] `POST /query/palette` and the `query` CLI log one INFO audit event per query, carrying the
      palette size, `k` and the number of matches returned.
- [ ] No code outside `shared/correlation_id.py` calls `uuid.uuid4()`. Each of the 23 tyro
      `__main__` blocks under `interface/cli/` calls the shared entry-point helper. A test checks
      both by parsing the source, so neither can creep back.
- [ ] The test that required a distinct id per interpretability event now requires one id for the
      whole run (`test_evaluate_interpretability_use_case.py:356-360`).
      `test_compare_structure_objectives_use_case.py:227` is named for a correlation id but
      asserts only `arm`. It is renamed for what it asserts; the id is already asserted by the
      test at `:233`.
- [ ] The healthy-probe event drops from INFO to DEBUG, so liveness polling does not flood the
      log. The unhealthy-probe event stays at WARNING. New tests assert both levels.
- [ ] `bin/smoke-service` sends `GET /health/ready` with a known `X-Correlation-ID`. The
      artifact-less image answers 503 and logs its unhealthy-probe WARNING. The script fails if
      the response does not echo that id, or if no JSON line in the container's log carries it.
      It reports both failures when both fail. This one check covers the middleware, the request
      context and the handler in the real image, after uvicorn has configured its own loggers.

### API contract

- [ ] `POST /query/palette` declares 200 (`PaletteQueryResponseDTO`), 422 and 503
      (`QueryUnavailableDTO`) whether the corpus artifact is present or not. Both states register
      the same name, description and declared responses, so they produce the same operation id
      and the same OpenAPI document.
- [ ] `GET /health/ready` declares 200 and 503, both with `ReadinessResponseDataTransferObject`.
- [ ] `GET /health/live` returns 503 when the liveness check fails, and declares 200 and 503
      (Decision 10).
- [ ] The health DTOs' `status` fields are enums: `"up" | "down"` for liveness and
      `"ready" | "not_ready"` for readiness.
- [ ] A committed snapshot pins a normalised projection of the OpenAPI document. It holds every
      path, method, operation id, declared status code and its schema reference, and the project's
      own component schemas. A test builds the app in both corpus states and fails if either
      projection differs from the snapshot. On a mismatch it writes the current projection to a
      git-ignored file and names the copy command that would update the snapshot (Decision 11).
- [ ] A conformance test drives each route through every outcome it returns by design: query
      200, 422 and 503; ready 200 and 503; live 200 and 503. The health outcomes come from a stub
      health use case, so no result depends on the working directory's `artifacts/`. Each test
      makes one assertion: that the response conforms to the route's declared contract. The
      status code is declared, and the body validates against that code's model, with FastAPI's
      validation-error shape for 422.
- [ ] `effort` is typed `Literal["low", "medium", "high", "xhigh", "max"]` in `GenerateArgs` and
      the generation config, and the adapter passes it without a `cast`. tyro rejects an invalid
      `--effort`, and mypy checks the value against the SDK's `OutputConfigParam` (Decision 12).
      On the config dataclass the `Literal` is a static annotation; the CLI's `--effort`
      supersedes the YAML value, as it does today.
- [ ] The Anthropic adapter tests use a mock specified from the SDK's `Messages` class
      (`create_autospec`), so a call to a method or keyword the real class lacks fails the test.
- [ ] The misleading contract names go. `tests/colors_of_meaning/test_use_case_contracts.py` and
      its classes are renamed for what they test. `TestQueryApiContract` is replaced by the
      snapshot and conformance tests. The two port-conformance tests keep the word, which they use
      in its design-by-contract sense.

### Multi-arch service image

- [ ] `infrastructure/packer/service.pkr.hcl` declares an `amd64` source (`linux/amd64`) and an
      `arm64` source (`linux/arm64/v8`). As in `builder.pkr.hcl`, each has its own container name
      and Ansible host. Each tags only `<version>-<arch>`, so no leg writes a shared tag. The
      repository becomes a variable that defaults to the published name, so `bin/create-service`
      run directly with `PKR_VAR_repository` set tags under another name. `build-service.sh`
      runs it inside the builder container and does not pass that variable through.
- [ ] `bin/create-service` and `build-service.sh` take an optional architecture and build only
      that source when one is given. With none, both sources build, as today's single source does.
- [ ] `bin/create-service` no longer copies `build/openapi.json`, which only the test run writes.
      The amd64 leg stages that file for its `openapi` artifact upload, so the arm64 leg, which
      runs no tests, can build.
- [ ] `create-latest.sh` takes an optional version. Without one it behaves exactly as today, which
      builder and development rely on. With one, it creates and pushes `<image>:<version>` and
      then `<image>:latest` from the `<version>-amd64` and `<version>-arm64` tags. Each step
      depends on the one before, so any failure exits non-zero and leaves the previous `latest` in
      place.
- [ ] `.github/workflows/service.yml`:
  - the `build` job runs as a matrix on `ubuntu-latest` (amd64) and `ubuntu-24.04-arm` (arm64);
  - Test, the `pytest` upload and the `openapi` staging and upload run on the amd64 leg only
    (Decision 13);
  - each leg builds its architecture and runs `bin/smoke-service` on its `<version>-<arch>` tag;
  - each leg pushes that tag only on `main`;
  - a `service-latest` job runs after both legs, only on `main`, and calls
    `create-latest.sh service <version>`;
  - a workflow-level `concurrency` group per ref, with `cancel-in-progress: false`, keeps two runs
    from building or publishing at once. Each published manifest list is therefore stitched from
    one commit's per-arch images.
- [ ] Guard tests fail on each regression that would make the README's multi-arch sentence false
      after merge, which no PR check would otherwise catch, because Build Service does not run on
      PRs. They fail if:
  - the template lacks either platform, or tags `latest`;
  - the build matrix does not pair `arm64` with `ubuntu-24.04-arm`;
  - the `build` job does not run on the matrix runner;
  - `service-latest` is not guarded by exactly `github.ref == 'refs/heads/main'`;
  - `service-latest` does not pass the build's version to `create-latest.sh service`;
  - the `concurrency` group is missing or cancels in-progress runs;
  - `create-latest.sh` builds `latest` from anything but the `:amd64` and `:arm64` tags when run
    without a version, or, with a version, builds `<version>` and `latest` from anything but
    `<version>-amd64` and `<version>-arm64`, or pushes `latest` before `<version>`.

### README and docs

- [ ] README.MD:536-538 becomes (Decision 16):
  > Use cases receive their collaborators through their constructors; a
  > [Lagom](https://github.com/meadsteve/lagom) container composes the API, and each CLI wires
  > its own adapters at its entry point. The application logs JSON lines on stderr, and every
  > record carries a correlation ID: one per CLI run, and one per HTTP request, taken from a valid
  > `X-Correlation-ID` request header or generated, and echoed in the response (except on an
  > unhandled-error 500). uvicorn's own server and access lines keep uvicorn's format. The API's
  > declared responses are pinned by a committed OpenAPI snapshot test, and mypy checks the
  > Anthropic adapter's requests against the SDK's published types. The builder, development and
  > service images are built natively on amd64 and arm64 runners with Packer and Ansible and
  > published as multi-arch manifest lists.
- [ ] README.MD's `### Service image` section (:505-515) documents three things.
  - `./build-service.sh [amd64|arm64]`: the local `<version>-<arch>` tag, and that with no
    argument both architectures build, the foreign one under emulation.
  - What CI publishes on `main`: `<version>-<arch>`, and `<version>` and `latest` as multi-arch
    manifest lists.
  - The smoke script's correlation check.
  The Development table's `./bin/smoke-service` row (:487) mentions that check too. The section
  keeps `/health/live` and `./bin/smoke-service`, which the existing guards require.
- [ ] `docs/cli.md:522-523` stops calling the adapter tests "a consumer-driven contract test" and
      says what they are: a mock specified from the SDK's `Messages` class, with mypy checking the
      adapter's calls against the SDK's types.
- [ ] `docs/design.md:56-57` gets the same accurate dependency-injection wording. A short logging
      paragraph says where each piece lives, and the module map (:61-94) lists
      `infrastructure/observability/`, `shared/correlation_id`, the API middleware and
      `cli/entry_point`.
- [ ] Guard tests in `tests/colors_of_meaning/shared/test_docs_claims_consistency.py` keep
      "consumer-driven" out of README.MD, `docs/design.md` and `docs/cli.md`. They also require
      the README's header name to equal the middleware's header constant. The new wording avoids
      every term the existing guards ban in that file, including "distributed tracing",
      "Terraform" and "validated".
- [ ] `.specs/ROADMAP.md` records spec 046.
- [ ] With the owner's approval (Decision 15), `.claude/CLAUDE.md`, `.claude/skills/plan/SKILL.md`
      and `.claude/skills/specify/SKILL.md` take the exact wording Decision 15 gives.

### Gate

- [ ] `tox` passes with every gate and 100% coverage after each commit, using the gate tools CI
      installs (tox-uv 1.40.1, uv 0.14.0), once the Prerequisite holds.
- [ ] No committed report changes: logs go to stderr, and nothing captures stderr into
      `reports/`.

## Hexagonal Layer Impact

### Domain Layer (`src/colors_of_meaning/domain/`)

No change. The domain has no log calls and stays free of I/O.

### Application Layer (`src/colors_of_meaning/application/`)

- 16 use-case modules (19 call sites) replace a per-record `str(uuid.uuid4())` with
  `current_correlation_id()` from `shared`.
- `query_by_palette_use_case.py` logs the palette-query audit event.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

- New `observability/json_logging.py` (the package exists and is empty) holds four pieces:
  - the JSON-lines formatter;
  - the handler that resolves `sys.stderr` on write;
  - the filter that backfills a missing `correlation_id`;
  - `configure_logging(level)`, which attaches its handler to the `colors_of_meaning` logger once
    and touches nothing else (Decision 4).
- 7 adapter modules replace their per-record id. The three epoch-loss logs get their id from the
  filter.
- `generation/anthropic_text_generator_adapter.py` drops the `cast` around `effort`.

### Interface Layer (`src/colors_of_meaning/interface/`)

- New `api/correlation_id_middleware.py`: a pure ASGI middleware. It binds the request's id
  within a scope, echoes it in the response header, and logs an unhandled exception with the id
  before re-raising.
- `api/main.py` `create_app()`: configures logging, binds the startup id, adds the middleware,
  and loses its `_correlation_id` helper.
- `api/controller/health_controller.py` and `query_controller.py`: declared responses, the
  liveness 503, the DEBUG healthy-probe event, and the helper removed.
- `api/data_transfer_object/health_dto.py`: the status enums.
- New `cli/entry_point.py`: `run_cli(main, args_type)` configures logging, binds one id, and runs
  `main(tyro.cli(args_type))`. All 23 tyro `__main__` blocks call it.
- 12 CLI modules replace their minted id. `cli/generate.py` types `effort`.

### Shared Layer (`src/colors_of_meaning/shared/`)

- New `correlation_id.py`, standard library only so that every layer may import it. It holds a
  `ContextVar` and three functions:
  - `bind_correlation_id(value=None) -> str` binds an id;
  - `correlation_id_scope(value) -> Iterator[str]` binds one for the length of a `with` block;
  - `current_correlation_id() -> str` binds a fresh id on first use, so it never returns an
    empty value.
- `synesthetic_config.py`: the generation config's `effort` becomes the same `Literal`.

### Outside `src/`

- `bin/smoke-service`: the correlation check.
- `infrastructure/packer/service.pkr.hcl`, `bin/create-service`, `build-service.sh`,
  `create-latest.sh` and `.github/workflows/service.yml`: the multi-arch build.
- `tests/`:
  - new tests for each piece;
  - the renames, and the inverted and renamed tests;
  - the OpenAPI snapshot fixture;
  - the guard tests.
- README.MD, `docs/cli.md`, `docs/design.md` and `.specs/ROADMAP.md`.
- If approved, `.claude/CLAUDE.md`, `.claude/skills/plan/SKILL.md` and
  `.claude/skills/specify/SKILL.md`.

## API Contracts

| Route | Today | After |
|---|---|---|
| `POST /query/palette` | Declares 200 + 422 with the corpus, 422 + 503 without; the operation id differs between the two | Declares 200, 422 and 503 in both states, with one operation id |
| `GET /health/ready` | Declares 200; also returns an undeclared 503 | Declares 200 and 503 |
| `GET /health/live` | Declares 200; returns 200 even when the body says `"down"` | Returns 503 when down; declares 200 and 503 |
| every route | No correlation header | Echoes `X-Correlation-ID`, except on an unhandled-error 500 |

Response bodies keep their fields. The health `status` values were already the ones the enums
name, so the only body-level change is that the schema now lists them. The `X-Correlation-ID`
echo is runtime behaviour, checked by the middleware tests and the smoke run; the OpenAPI
document does not declare the header.

## CLI Impact

No new commands or flags. `generate --effort` now accepts only `low`, `medium`, `high`, `xhigh`
or `max`; tyro rejects anything else before any API call. Every CLI now prints its INFO events to
stderr as JSON lines, beside its existing stdout output.

## Dependency Injection

No new container registrations. `create_app()` adds the middleware to the app it builds. The
logging setup is process-level wiring, done at the composition roots (`create_app()` and
`run_cli`). Nothing receives it as a dependency.

## Observability

This spec is the observability work. Beyond the acceptance criteria above:

- Metrics and tracing remain unimplemented, as `.claude/CLAUDE.md` already says.
- uvicorn's access and server lines keep uvicorn's format and carry no id (Out of Scope).

## Evidence from the investigation and review

Four investigations ran on 2026-12-22 against `main` at 3cade12, each re-checked by an
independent verifier. Of the 65 facts, 63 were confirmed and 2 marked uncertain; neither affects
a decision.

An adversarial review of the first draft then prototyped the whole design in scratch clones,
against the locked versions: fastapi 0.166.0, starlette 1.10.0, anyio 4.16.0, uvicorn 0.51.0,
anthropic 2.19.0, tyro 1.0.17 and mypy 2.4.1. It raised 41 findings, each re-checked by a second
agent trying to refute it. 39 were confirmed: 2 blockers, both the arm64 build below, and 37
majors and minors. 2 were refuted. Every confirmed finding is folded into this SPEC and the PLAN.

Evidence scripts and outputs are in the session scratchpad: `spec046/logging`,
`spec046/contracts`, `spec046/multiarch` and `spec046/review`.

**Logging**
- No `basicConfig`, `dictConfig`, handler, formatter or level is set anywhere in `src/`, `bin/`,
  `tox.ini`, `pyproject.toml` or the Packer and Ansible service build. `uvicorn.run` gets no
  `log_config` (`api/main.py:196-200`).
- The root logger stays at WARNING with no handlers. uvicorn 0.51.0's `LOGGING_CONFIG`
  configures only its own loggers, with `disable_existing_loggers: false`.
- A real CLI run (`encode_lossless`) wrote 0 bytes to stderr. The same run with a handler attached
  printed the event.
- Under TestClient and uvicorn, API startup emitted 4 records with 4 different ids. Two liveness
  calls got two more ids, and neither was echoed. `/query/palette` logs nothing.
- The 54 log calls are 50 INFO, 3 WARNING and 1 ERROR, all in the application, infrastructure and
  interface layers.
- 41 `uuid.uuid4()` call sites in 37 files mint correlation ids:
  - 16 use-case files (19 sites), 7 infrastructure files, 12 CLI files and 2 API files.
  - Only `compare_objectives.py:649` and `rate_distortion.py:630` pass their id into a use case.
  - 12 log calls reuse an id passed in for one run. The 3 epoch-loss calls carry none.
- 22 tests take the `caplog` fixture. Five assert on `correlation_id`, one of which requires a
  distinct id per event. A sixth, `:227` above, is named for the id but asserts only `arm`.
- `dictConfig` closes every handler in the process and resets every `colors_of_meaning.*` child
  logger on each call. That is why Decision 4 attaches a handler once instead.
- The prototype, run in the real app under `uvicorn.run` in a subprocess:
  - The package handler attached at import kept writing after uvicorn's `dictConfig`, which
    closes handlers but does not detach them.
  - The 4 startup records shared one id.
  - `GET /health/ready` with `X-Correlation-ID: smoke-4242` returned 503, echoed the header, and
    logged the unhealthy-probe WARNING as a JSON line carrying `smoke-4242`.
  - A sync endpoint ran in an AnyIO worker thread and saw the request's id.
  - An unhandled error was logged with the id, and the 500 went out without the header.
- With the prototype wired in, the full existing suite passed under `-W error` in random order
  with seeds 1 and 2, apart from the one test the plan inverts (2,424 passed, 4 skipped). A `-s`
  run printed 841 JSON lines and no "Logging error".
- Under `fork`, the default on Linux for Python 3.11, process-pool workers keep the bound id and
  the handler. Under `spawn` they get a fresh id and no handler (Out of Scope).

**Contracts**
- `test_use_case_contracts.py` holds 9 classes of Mock-based use-case unit tests.
  `TestQueryApiContract` (`test_main_app.py:266-288`) validates a response against the DTO that
  produced it. In a scratch copy, renaming the wire field `distance` to `score` left all three of
  its tests passing.
- The OpenAPI document for `/query/palette` changes with whether the corpus artifact is present.
  The copy CI published from 87026c0 declares only 422 and 503.
- Shared declarations make the two corpus states produce dict-equal documents, with operation id
  `query_by_palette_query_palette_post` and 422 declared in both. The projection is identical
  across FastAPI 0.115.14 to 0.166.0, and the DTO schemas across pydantic 2.11.10 to 2.14.4.
- The adapter's client is typed `anthropic.Anthropic`, and mypy already rejects scratch mutations
  of a request: a renamed keyword, a typo in a literal, a bad role key. The only gap is
  `cast(OutputConfigParam, {"effort": ...})` at `anthropic_text_generator_adapter.py:92`, which
  wraps a free `str` (`cli/generate.py:55`, `synesthetic_config.py:77`). anthropic 2.19.0 types
  that field `Optional[Literal["low", "medium", "high", "xhigh", "max"]]`.
- Every outbound service is third-party: the Anthropic API, the Hugging Face Hub, the sklearn
  download, and the checksum-pinned Glasgow CSV. No in-repo HTTP client calls the API except
  `bin/smoke-service`. That is why Pact fits neither side. Only the Anthropic SDK ships typed
  request bindings.
- The liveness check is `len(gc.get_counts()) > 0`, so a 503 from it can be produced only with a
  stub.

**Multi-arch**
- Builder and development: `builder.yml:18-26` runs a native amd64 and arm64 matrix, and
  `create-latest.sh` stitches `latest`. CI history confirms both. The builder image is published
  for arm64.
- Service: one `ubuntu-latest` job (`service.yml:12-96`). The template sets no platform
  (`service.pkr.hcl:5-10`). `push.sh service` pushes `latest` and the version as one amd64 image,
  and no manifest is created.
- Mock and documentation: amd64 and arm64 templates exist, but every job has been `if: false`
  since 9b601d3, and neither uses Ansible.
- The service template built natively on arm64 in spec 042, and its smoke test passed there.
- The planned two-source template passes `packer validate` on Packer 1.12.0, the version the
  builder pins, and `-only=docker.amd64` selects one source. The planned workflow passes
  actionlint 1.7.12 once `concurrency` is written in block style.
- `bin/create-service:21` copies `build/openapi.json`. Only the test run writes that file, and
  `build/` is git-ignored, so a leg that skips Test cannot build. That is why the copy moves to
  the amd64 leg.
- `service.yml` has no `concurrency` group. On 2026-12-17 two runs created 18 s apart overlapped,
  and `latest` pointed at the older commit's build for about 3.5 minutes.

## Out of Scope (recorded follow-ups)

- uvicorn's access and server log lines in JSON with the request id. That needs a uvicorn
  `log_config` and an access-log filter.
- Passing the id and the handler to process-pool workers under `spawn` or `forkserver` (the
  latter is Linux's default from Python 3.14). A pool initializer could do both.
- Echoing the id on unhandled-error 500 responses (Decision 7).
- Revision-pinning the Hugging Face dataset and model downloads.
- Deleting or reviving the disabled mock and documentation image jobs and their scripts.
- Release tags and the weekly re-push of each `<version>-<arch>` tag, which belong to review
  fix #9.
- Schemathesis property tests and Pact. They are worth revisiting if a fourth route or a real
  consumer appears.
- Unifying CLI wiring behind the Lagom container (review fix #7). This spec only makes the
  sentence about it true.
- The `hexagonal-architecture-scaffolder` skill's templates. They mint entity ids with
  `uuid.uuid4()` in the use case, which the architecture guard now allows only in
  `shared/correlation_id.py`, raise 404, 409, 400 and 500 without declaring them, and return a
  plain dict from the create route. Bringing them in line is a `.claude/` change beyond
  Decision 15, for the owner to approve.
- The `colors-of-meaning-cli` click scaffold (`interface/cli/main.py`). It has no `__main__`
  block and is not part of the pipeline.

## Decisions

1. **Implement all three claims** (owner, 2026-12-22): implement logging, add the producer
   contract with the reworded claim, and build the multi-arch service image in this spec.
2. **One id mechanism: call-site `extra` plus a backfilling filter.** Call sites pass
   `extra={"correlation_id": current_correlation_id()}`, which keeps `caplog` assertions working.
   The handler's filter fills the id only where a record lacks one. There is no `LogRecord`
   factory: combined with call-site extras, it raises "Attempt to overwrite".
3. **Placement.**
   - `shared/correlation_id.py` holds only the `ContextVar` accessors, so application code can
     read the id without depending on outer layers.
   - The handler, formatter, filter and `configure_logging` are I/O wiring, so they live in
     `infrastructure/observability/`.
   - The middleware and `run_cli` are composition, so they live in `interface/`.
4. **Attach once; never use `dictConfig` or `basicConfig`.** `configure_logging` adds its handler
   to the `colors_of_meaning` logger only if no handler of its class is there, and sets that
   logger's level. Propagation stays on, so `caplog` and any host-configured root handler still
   see the records.
5. **JSON lines.** A text format would hide the `extra` fields that carry the audit content, so
   "structured" means one JSON object per line.
6. **Header validation.** An inbound `X-Correlation-ID` is used only if its whole value
   (`fullmatch`) is 1 to 128 characters from `[A-Za-z0-9._-]`. That keeps untrusted input out of
   log lines and response headers.
7. **No header on unhandled-error 500s.** Starlette's `ServerErrorMiddleware` sits outside user
   middleware, and catching exceptions earlier to build our own 500 would bypass its handling.
   The middleware logs the exception with the id before re-raising, so the log is still
   correlated.
8. **One audit event per palette query, in the use case.** The query path logs nothing today. The
   event makes `.claude/CLAUDE.md`'s "auditing of key domain events" true for the API's only
   domain operation, and the `query` CLI gets it too.
9. **The healthy probe logs at DEBUG.** Liveness is polled every few seconds; the unhealthy event
   stays at WARNING.
10. **Liveness returns 503 when down.** Today it returns 200 with `"down"` in the body, which an
    orchestrator reading only the status code cannot act on. This matches readiness.
    `bin/smoke-service` already retries on anything but `{"status": "up"}`, and no Packer,
    Ansible or CI step depends on a 200 from a failing check.
11. **Snapshot a projection, not the whole document.**
    - The projection holds paths, methods, operation ids, status codes and schema references,
      keyed by status code, plus the project's own component schemas.
    - It leaves out FastAPI's built-in validation-error schemas and version-dependent details, so
      a routine FastAPI bump does not turn Dependabot PRs red.
    - The test compares the parsed fixture with the projection as dicts, so key order cannot
      matter.
    - On a mismatch it writes the projection to `build/openapi_contract.json` and names the `cp`
      that would update the fixture.
12. **Consumer side: types, not Pact.** mypy already checks the adapter's requests against the
    SDK's published types. Typing `effort` closes the one hole, and autospec keeps the test mock
    honest. The wording calls this what it is, not "consumer-driven".
13. **Multi-arch on native runners, from per-commit tags.**
    - Build on `ubuntu-24.04-arm` rather than under QEMU: about 4 minutes against about 15.
    - Tag `<version>-<arch>` only, and stitch `<version>` and `latest` from those tags in one job.
      The version comes from setuptools-scm and names one commit. A rerun of the same commit
      rewrites its tags with an equivalent build.
    - Serialise runs per ref with a `concurrency` group.
    - Run Test on amd64 only: the suite already passes natively on aarch64, and a second Test leg
      would double the exposure to builder drift without new evidence.
    - The arm64 leg may push its tag before a late amd64 Test failure. That leaves a stray
      `<version>-arm64` tag and no manifest. `service-latest` needs both legs, so `<version>` and
      `latest` stay unchanged, and that outcome is accepted.
14. **Verification before and after merge.**
    - Before: on the development VM, the real `./bin/create-service arm64` runs in a clean clone
      with no `build/`, tagging under a local repository name that cannot push. Then
      `bin/smoke-service` runs against the result, as spec 042 did.
    - Before, after the Prerequisite and with the owner's approval at that time: a
      `workflow_dispatch` run of Build Service on this branch proves both legs' builds and smoke
      tests. Push and manifest are guarded to `main`, so it publishes nothing.
    - After: the first `main` run's log proves the manifest step.
15. **`.claude/` edits need the owner's approval.** Proposed exact wording:
    - `CLAUDE.md:337-355`: the heading becomes "### API Contract Testing", and the two placeholder
      examples are removed. The body becomes:
      > **Required for:** every API route the project provides. Its declared responses are pinned
      > by the OpenAPI snapshot test, and every status code a handler returns by design must be
      > declared (an unhandled-error 500 excepted). Where an external provider ships typed
      > request bindings (today the Anthropic SDK), call it through them so mypy checks each
      > request against the provider's published types. Untyped providers (Hugging Face, the
      > sklearn 20 Newsgroups download, the Glasgow norms download) stay behind one adapter or
      > script each and are mocked in unit tests.
    - `CLAUDE.md:468`: "- 100% test coverage, integration tests, and API contract tests (a
      committed OpenAPI snapshot)."
    - `CLAUDE.md:625`: "8. **Skipping API contract tests** - every route's declared responses
      must match the OpenAPI snapshot".
    - `CLAUDE.md:641`: "- [ ] The OpenAPI contract snapshot matches the API".
    - `skills/plan/SKILL.md:56`: "- Observability: JSON logging with correlation-id
      (`observability/`); metrics and tracing are not implemented".
    - `skills/plan/SKILL.md:63`: "- Use cases take their collaborators through constructors; the
      API's Lagom container composes them".
    - `skills/plan/SKILL.md:91`: "- API contract tests (OpenAPI snapshot) for any route change".
    - `skills/plan/SKILL.md:95-98`: the Observability Plan section keeps "Structured log entries
      with correlation-id". Its metrics and tracing bullets become "Metrics and tracing are not
      implemented; add them behind a port only if the feature needs them".
    - `skills/specify/SKILL.md:73`: "Required structured logging (JSON lines with
      correlation-id). Metrics and tracing are not implemented."

    The logging and audit status lines (`CLAUDE.md:417`, `422`, `435`, `452`, `457`) become true
    with this spec and stay unchanged. Without approval, every line above stays as it is, and the
    PR says so.
16. **Reword the dependency-injection sentence too.** It shares the paragraph and is only partly
    true. Lagom composes only the API, while use cases everywhere receive their collaborators
    through constructors.

## Open Questions

Decision 15's wording was approved. Decision 14's branch run passed on 2026-12-23.

## Verification of the implementation

The implementation was verified on the development VM on 2026-12-22, and again on 2026-12-23
after the two reviews below, with the tox environment from `uv.lock` and the CI toolchain
(tox 4.71.1, tox-uv 1.40.1, uv 0.14.0):

- **Gate after every commit.** Each commit, rebased onto `main` after PR #32 merged, was checked
  out into a clean worktree, without `artifacts/` and `documents/` as in CI, and passed a full
  `tox -r` at 100% coverage with every static gate green and semgrep at 0 findings: 2,489, 2,524, 2,542, 2,550, 2,567 and 2,571 passed, 4 skipped each,
  against 2,425 on `main`.
- **Tests that can fail.** Each mutation target in the PLAN, applied alone to its commit's code,
  failed at least one test; target 20, which needs an image, is under the arm64 image below.
  Beyond the list:
  - the middleware accepting a trailing newline, the run without `configure_logging`, the app
    without the middleware, a CLI that bypasses `run_cli`, and the interpretability use case
    minting an ID per event;
  - readiness without its 503 declaration, the unavailable query route answering 200, the two
    corpus states getting different operation IDs, the liveness enum widened to `str`, and the
    wire field `distance` renamed `score`, which the old producer test let through;
  - `create-latest.sh` building `latest` from the wrong tag, dropping an `:arm64` amend with or
    without a version, routing the no-version call into the versioned branch, and publishing
    `latest` before `<version>` or alone.
- **The `cast` is invisible to mypy.** Target 17 as first written could not fail: a dict display
  is never the TypedDict type, so restoring `cast(OutputConfigParam, {...})` passes mypy, even
  with the config field widened back to `str`. An AST guard now fails on it. Widening either
  `effort` field to `str`, or a typo in the alias, fails mypy. At both SDK calls, passing
  `effort` as a top-level keyword in place of `output_config` fails 25 adapter tests with the
  autospecced `Messages`, against 1 with `main`'s `MagicMock`; an unknown extra keyword fails the
  same 25, against none.
- **The running service.** Under uvicorn, `GET /health/ready` with `X-Correlation-ID:
  smoke-e2e-1` answered 503, echoed the ID, and wrote it in a JSON line on stderr after
  uvicorn's own `dictConfig`. The snippets `bin/smoke-service` runs found that line and did not
  find an ID that was never sent.
- **The arm64 image.** The development VM's Docker daemon is arm64. In a clean worktree of the
  last commit, `./bin/create-service arm64`, with `PKR_VAR_repository` set to a local name, built
  only the arm64 source, in 3 minutes 24 seconds, and tagged only `<version>-arm64`.
  `./bin/smoke-service` passed on it: live as uid 1000, the ID echoed and logged as JSON, no
  reloader, a clean stop. With `create_app`'s `configure_logging()` and middleware removed from
  that image, the smoke check failed and reported both the missing echo and the missing JSON line
  (target 20).
- **Regeneration.** `./bin/generate --only compass`, run as its CLI, rewrote
  `reports/story_compass.md` and its figure byte for byte, and its JSON lines carried one ID.
- **Found while implementing.**
  - The planned `cp build/openapi.json` in the new OpenAPI:Stage step would fail on every run:
    Test writes `build/` as root inside the builder container, and the step runs on the host.
    It uses `sudo cp`, as the workflow already does for container-written files.
  - `packer build -only=docker.<arch>` with an unknown architecture prints "No builds to run" and
    exits 1, so a mistyped argument to `./build-service.sh` fails rather than building nothing.
  - The first `create-latest.sh` guard read the script as text after its last `fi`, so a change
    that routed the no-version call elsewhere passed, and the versioned path the service uses
    had no guard. The guards now run the script against a `docker` that records its calls.
- **Review.** An adversarial review of the six commits found, and the branch now fixes:
  - an `extra` named `level`, `logger` or `timestamp` overwrote the core field, one named
    `exception` posed as a traceback, and a numpy-integer, tuple or NaN dict key made
    `json.dumps` raise, losing the record. Clashing extras now keep the core field and log as
    `extra_<name>`, keys JSON cannot carry become strings, a self-reference inside an extra logs
    `<cycle>` instead of recursing, and `stack_info` logs as `stack`;
  - the contract projection left out parameters and whether a request body is required, and the
    conformance check accepted any declared status, so a 422 passed as the unavailable 503. The
    projection now carries both, each conformance test names the status it expects, bodies
    validate strictly from the response text, and the two corpus states must publish the same
    OpenAPI document;
  - `create-latest.sh` had no test of a failing `docker`, and the workflow guard ignored a
    step-level `if` or `continue-on-error`. The script must now exit non-zero, and leave `latest`
    alone, when pushing `<version>` fails; the build matrix sets `fail-fast: false`;
  - the uuid guard missed an aliased import; it now also fails on `from uuid import uuid4` under
    any name. The smoke check reports readiness's status, because the log line it reads is the
    unhealthy-readiness warning;
  - this section's mutation counts for the adapter tests, the `PKR_VAR_repository` sentence and
    the ROADMAP's "every response" wording, corrected above.
- **Second review.** An independent review of those fixes found, and the branch now fixes:
  - a clashing extra's `extra_<name>` could overwrite an extra already called that; it now takes
    a further prefix. Each protected name is now tested, where only `level` and `exception` were;
  - bool and None keys had started logging as `True` and `None`; they log as JSON literals again;
  - the uuid guard, widened to every `uuid` import, also rejected the `UUID` type, which the
    criterion above allows; it now rejects only minting, by call or by importing `uuid4`;
  - the `create-latest.sh` path without a version had lost its exit-status check, and a
    job-level `continue-on-error` on `service-latest`, which would hide a failed publish, was
    unguarded;
  - the snapshot now carries each parameter's schema, so a parameter's type cannot change
    unnoticed once a route has one.
- **The branch run.** On 2026-12-23 a `workflow_dispatch` run of Build Service on this branch, at
  `c377cfb` (PLAN task 13), built the image natively on `ubuntu-latest` and `ubuntu-24.04-arm`,
  ran the tests and the OpenAPI upload on amd64 only, and passed `bin/smoke-service` on both
  `<version>-amd64` and `<version>-arm64`, including the correlation ID echo and its JSON log
  line. The push steps and `service-latest` were skipped, as they are off `main`.
- **After merge.** `main`'s first Build Service run after the merge (`9d5f9c9`, PLAN task 14)
  pushed `0.0.post1.dev1.g9d5f9c9fc-amd64` and `-arm64` from the two legs, then `service-latest`
  created and pushed the `0.0.post1.dev1.g9d5f9c9fc` manifest list and then `latest`, both with
  the digest `sha256:e911e85f8959d5aabaa9808f8ebd8832205d0c58562084453890a84817fe6444`.
