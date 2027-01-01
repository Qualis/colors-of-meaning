# Plan: Harden the Anthropic text generator

## Implementation Strategy

The work moves from the outside of the adapter inwards, then out to the CLI:

1. The first commit replaces the adapter's `SimpleNamespace` doubles with the real SDK over a
   mock transport. It changes no behaviour, so every later commit is checked by an oracle that
   sees request bodies and stop reasons.
2. The adapter learns to count every token and to fail closed. These two land together
   (SPEC Decision 7).
3. Beats are numbered by position, and the outline is checked before any prose.
4. The port carries chapters, and the prose request takes its cache layout. Token accounting is
   already complete by then, so the totals do not drop when the cache starts working.
5. The client moves to the composition root, credentials are checked before the projector
   loads, and `generate` turns a `GenerationError` into a one-line exit.
6. `generate` keeps a partial book, logs one ERROR event, and replaces its own earlier files.
   The live check (V9) runs on this tree.
7. The docs, written after V9 has shown the cache working.

Each commit's new tests are written first, and each commit leaves `tox` green.

Commits are built as tree snapshots, as in specs 047-049:
- each is gated with the CI toolchain (tox 4.71.1, tox-uv 1.40.1, uv 0.14.0, Python 3.11) and
  `shellcheck -x ./*.sh bin/*`;
- the gate runs in a clean worktree without `artifacts/` or `documents/`, so "4 skipped"
  reproduces CI;
- the final tree also passes `bin/test` in the arm64 builder image (`--pull never`);
- nothing is committed until the owner has seen every tree.

The gate script is a copy of spec 049's, in
`/tmp/claude-1000/s/357483404498/scratchpad/spec050/commits/`.

No new source files and no new test files:
- the factory joins the adapter's module;
- `GenerationFailure` joins `generated_book.py`;
- the confinement rule joins `test_synesthetic_architecture.py`;
- the transport harness lives in the adapter's existing test module.

No live API call is made until V9, and V9 needs the owner's approval at the time.

## Layer Changes

### Domain Layer (`src/colors_of_meaning/domain/`)

- `model/generated_book.py`:
  - `TokenUsage`: two cache fields with defaults, `total_input_tokens`, a new `total_tokens`,
    `__add__` and `__sub__`;
  - new `GenerationFailure`;
  - `GenerationMetadata.failure`;
  - `GeneratedBook.is_complete`.
- `service/text_generator.py`:
  - `GenerationError(message, *, stop_reason=None, request_id=None)`, collapsing whitespace;
  - `generate_beat_prose(brief, preceding_chapters: Sequence[GeneratedChapter], corrective_note=None)`.

### Application Layer (`src/colors_of_meaning/application/`)

`use_case/generate_book_use_case.py`:
- the outline-contract check;
- chapters passed as a tuple;
- per-beat `GenerationError` handling;
- a failed retry that keeps the best draft and continues;
- the ERROR and WARNING events;
- the cache split in the logs.

`_extend_context` and `preceding_context` go.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

`generation/anthropic_text_generator_adapter.py`:
- the streaming helper, with `MessageCreateParamsBase` requests and the raw outline format;
- the guards, the request id, the INFO event and its duration;
- the `AnthropicError` wrapping;
- schema bounds and normalisation;
- the prose block layout;
- a required client;
- `create_anthropic_text_generator`.

### Interface Layer (`src/colors_of_meaning/interface/`)

`cli/generate.py`:
- the factory, called first;
- the `GenerationError` exit and the partial book;
- replacement of its own earlier files;
- the slug bound and `|` escape;
- `arc.md` status, correlation id and token split.

### Shared Layer (`src/colors_of_meaning/shared/`)

`synesthetic_config.py`: `outline_max_tokens` defaults to 16,000.

### Outside `src/`

- `pyproject.toml` and `uv.lock`;
- `bin/generate`, `tox.ini:217-228`;
- `docs/cli.md`, `README.MD`, `.specs/ROADMAP.md`;
- `infrastructure/ansible/roles/anthropic-cli/` and `playbook-development.yml` (task 7);
- the tests listed per task;
- `.claude/CLAUDE.md:448`, with the owner's approval.

## Dependency Injection

`generate._build_use_case` asks `create_anthropic_text_generator(config.generation)`, with the
config passed positionally, for the generator. It does so before it builds the analyzer, and
passes the generator to `GenerateBookUseCase`. Tests build the adapter with a client whose
`http_client` runs on a mock transport. No interface module imports `anthropic`.

## Commits

| # | Message |
|---|---|
| 1 | `test(generation): drive the Anthropic adapter through the real SDK over a mock transport` (also adds this SPEC.md and PLAN.md, as specs 044-049 did) |
| 2 | `fix(generation): count every token and fail on any stop reason but end_turn` |
| 3 | `fix(generation): number beats by position and check the outline before any prose` |
| 4 | `feat(generation): cache earlier chapters as their own prompt blocks` |
| 5 | `fix(generate): build the Anthropic client at the composition root and exit with one line when it fails` |
| 6 | `fix(generate): keep the chapters written before a failure and replace the previous book` |
| 7 | `feat(infrastructure): install the Anthropic CLI in the development environment` |
| 8 | `docs: describe what book generation caches, counts and does when it fails` |

No commit carries a Co-Authored-By trailer.

## Task List

Line numbers are at 46ee4df.

1. [ ] **Drive the adapter through the real SDK** (commit 1)
   - `pyproject.toml`: add `httpx2` to the `testing` extra, and write `anthropic>=2.19` in
     place of `anthropic`. Run `uv lock` with the toolchain's uv 0.14.0. Check that the lock
     diff:
     - adds `httpx2` in two places: the extra's dependencies, and `requires-dist` with
       `marker = "extra == 'testing'"`;
     - changes the `anthropic` specifier in `requires-dist`;
     - adds no `[[package]]`.
   - `test_anthropic_text_generator_adapter.py`: replace `_usage`, `_parsed`, `_message` and
     `_client` (`:34-96`) with a transport harness, `_RecordingServer`.
     - It takes a list of scripted replies, each built by small helpers: content blocks (text
       or thinking), a stop reason (or none), usage, and a `request-id`.
     - It appends each request's JSON body to `server.requests`.
     - It answers in the request's own mode. When the body has `"stream": true`, it sends the
       SSE events (`message_start`, blocks, `message_delta`, `message_stop`). Otherwise it
       sends the equivalent JSON message, because today's `messages.parse` outline call is
       not streamed.
     - Other reply kinds:
       - an HTTP status with a body, JSON or HTML;
       - a transport exception raised before any response (`httpx2.ConnectError`);
       - a stream that yields `message_start` and then raises `httpx2.ReadError`.
     - The client is `anthropic.Anthropic(api_key="test-key", base_url="http://fixture.invalid",
       max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(server)))`.
     - The fixture config uses `model="claude-fixture-model"`.
     - Every test asks for prose through one module helper, `_write_prose(adapter, brief,
       corrective_note=None)`, so commit 4's port change edits one call, not every test.
   - The tests are kept for today's behaviour, now read from the recorded bodies:
     - the model, adaptive thinking and effort;
     - the outline schema (today's `messages.parse` sends `output_config.format`);
     - the cached system blocks;
     - the corrective note, the preceding context and the tone line;
     - token accumulation;
     - refusal, and the mapping of 429, 500, 529 and a refused connection.
   - New tests that kill today's surviving mutants, against today's code:
     - the outline and prose bodies carry `max_tokens` equal to the configured caps (999 and
       1234);
     - the prose instruction for a brief at index 0 says "Write chapter 1";
     - the bible lists "1." for index 0;
     - the tone target of the brief at position 1 is `specification.tone_target_for(1)`.
   - Delete `TestClientDouble` (`:305-312`), which tested the old double. Keep the
     construction test (`:315-320`) until commit 5.
   - `test_synesthetic_architecture.py`: add
     `test_should_import_anthropic_only_in_the_generation_adapter`. It is
     `archrule(...).match("colors_of_meaning.*").exclude("colors_of_meaning.infrastructure.generation.anthropic_text_generator_adapter")`
     with a `.should` predicate: no direct import equals `anthropic` or starts with
     `anthropic.`. Check that it fails when an import is planted in
     `interface/cli/generate.py` (recorded, not committed).
   - V7, part 1: apply each of the four mutants to a scratch copy and record which new test
     fails.

2. [ ] **Count every token and fail closed** (commit 2)
   - Tests first.
   - `test_generated_book.py`:
     - `TokenUsage(10, 20)` has zero cache fields;
     - a negative cache field is rejected with the field name;
     - `total_input_tokens` and `total_tokens` include the cache fields;
     - `+` adds all four fields;
     - `-` subtracts them.
   - `test_text_generator.py`:
     - `GenerationError("x").stop_reason is None`, and the same for `request_id`;
     - both keyword arguments are kept;
     - `str(GenerationError("a\n  b"))` is `"a b"`.
   - Adapter tests (transport), each at most two checks:
     - **Usage.**
       - A reply with cache fields is counted into all four totals.
       - A reply with `null` cache fields counts 0.
     - **The outline request.** The outline goes through `/v1/messages` with `"stream": true`
       and an `output_config` holding `effort` and a `json_schema` format. The format equals
       `anthropic.transform_schema(_OutlineSchema)` computed in the test.
     - **Stop reasons.** Each prose and outline stop reason in {`max_tokens`, `refusal`,
       `pause_turn`, `stop_sequence`, `tool_use`, `model_context_window_exceeded`,
       `schema_enforcement_failed`, no `message_delta`} raises
       `GenerationError`. The test checks it with `pytest.raises(..., match=<SPEC message>)`
       and one check that `error.stop_reason` equals the parameter (`None` for no
       `message_delta`). It is one parametrised test per call type.
     - **A large outline cap.** With `outline_max_tokens=21334`, the outline is sent with
       `"stream": true` and parsed. At 46ee4df the SDK refuses it with `ValueError`
       ("Streaming is required").
     - **Counted despite failure.** After a failing reply, `consumed_tokens()` includes that
       reply's usage.
     - **Bad outline text.** An `end_turn` outline whose text is not valid JSON raises
       `GenerationError` "did not match the schema (…)", not `ValidationError`, and its
       tokens are counted.
     - **No text.** A thinking-only `end_turn` reply, and one whose only text block is
       `"  \n"`, each raise "contained no text".
     - **One-line reasons.** An HTML 502, a JSON 400 whose message contains a newline, and a
       schema failure each give a `GenerationError` whose `str` has no `"\n"`.
     - **The API's explanation.**
       - A JSON 400 with `invalid_request_error` gives a reason containing the type and the
         API's message.
       - A 2,000-character API message is cut to 200 characters.
       - An SSE `error` event of type `overloaded_error` after `message_start` gives a reason
         containing "mid-stream" and `overloaded_error`, and no "HTTP 200".
     - **Request ids.**
       - An HTTP 429 carries the response's `request-id` in `GenerationError.request_id`.
       - A stop-reason failure carries the stream's request id.
       - A `ReadError` after `message_start` carries the stream's request id.
       - A refused connection carries `None`.
     - **Credential errors at request time.** A client built with
       `credentials=<a provider whose token call raises anthropic.CredentialsError>`, and
       another with one raising `anthropic.WorkloadIdentityError`, each raise
       `GenerationError` containing `ant auth login`. Neither sends a request.
     - **The INFO event.** Every finished call logs one INFO record, "Anthropic call
       finished". Its `vars()` hold the request id, stop reason, served model, the four token
       fields and `duration_seconds`.
     - **No secrets.** No record's `vars()` holds the API key.
   - `test_generate_book_use_case.py`:
     - The stub's `consumed_tokens()` adds distinct non-zero cache-write and cache-read
       increments per call (7 and 11).
     - The per-beat log's `(cache_write_tokens, cache_read_tokens)` for beat 1 equals the
       expected pair.
     - "Completed book generation" carries the four token fields.
     - `test_should_accumulate_token_totals_in_metadata` (`:177-182`) expects 199, not 145.
       The outline and two prose calls now each add 7 + 11 cache tokens (145 + 3 × 18).
   - `test_generate.py`: the arc report's token line shows the split.
   - `test_synesthetic_config.py`: the default `outline_max_tokens` is 16000 (`:806`).
   - Code:
     - `generated_book.py` and `text_generator.py` as tested.
     - Adapter:
       - `_outline_request()` and `_prose_request()` return
         `anthropic.types.message_create_params.MessageCreateParamsBase`, with no `stream`
         key. `MessageCreateParamsStreaming` does not type-check with `stream(**request)`.
       - `_stream_message(request, call, beat_index) -> Message`:
         - sets `request_id = None`;
         - opens `self._client.messages.stream(**request)`, assigns `request_id =
           stream.request_id` and takes `get_final_message()`;
         - times the call;
         - calls `_record` (add usage, log INFO) and then the guards.
       - Errors: `except anthropic.APIStatusError` wraps with `error.request_id`. `except
         anthropic.AnthropicError` wraps with the captured `request_id`, adding the sign-in
         hint for `CredentialsError` and `WorkloadIdentityError`. Each message is built from
         the call, the status or class name, `error.type` and `error.api_message` (cut to
         200 characters) when present, and the request id, never from `str(error)`. A status
         of 200 means an error event inside the stream, and is worded "failed mid-stream".
         The one exception is a credential error, whose SDK reason is kept.
       - `_request_outline` parses the last text block with
         `_OutlineSchema.model_validate_json` inside `try/except pydantic.ValidationError`,
         reporting the error count and the first location.
       - `_require_end_turn` replaces `_guard_refusal`, written as
         `if message.stop_reason != "end_turn":` with a message table keyed by stop reason.
         `_extract_text` also rejects text that is blank after `strip()`.
       - `messages.parse` and `ParsedMessage` go.
     - The adapter's no-cast architecture test (`test_architecture.py:393`) stays green.
     - `synesthetic_config.py:197`: 4096 → 16000.
     - The use case logs the cache split with `TokenUsage.__sub__`, and the summary gains the
       four fields.
     - The CLI's arc token line (`generate.py:136`) shows the split.

3. [ ] **Number beats by position and check the outline** (commit 3)
   - Tests first.
   - Adapter tests:
     - the outline schema sent has no `index` property;
     - three beats become briefs with indices 0, 1, 2 whatever the model writes;
     - tone targets come by position;
     - a title of `"  The\nKeeper  "` becomes `"The Keeper"`;
     - a whitespace-only title or synopsis raises `GenerationError` naming the beat;
     - a 121-character title or a 1,501-character synopsis raises `GenerationError` ("did not
       match the schema").
   - Use-case tests:
     - An outline of 2 briefs for `num_beats=3` raises `GenerationError` matching "has 2
       beats; the specification asked for 3". The generator stub's recorded calls show no
       `generate_beat_prose` call.
     - An outline with indices `[0, 2, 1]` raises with "not numbered 1 to 3 in order".
     - An empty outline raises `GenerationError`. This replaces
       `test_should_raise_when_the_outline_is_empty` (`:193`).
     - The eight existing tests that build a 2-beat outline against `_SPEC` (3 beats,
       `:121-182`) switch to a 2-beat specification. Their expected values stay, including
       commit 2's 199-token total.
   - CLI tests:
     - a 300-character title gives a file name of at most 255 bytes, checked with 4-byte
       characters too;
     - a title containing `|` gives an arc row with `\|` and exactly 8 unescaped pipes.
   - Code:
     - Adapter:
       - `_BeatBriefSchema` becomes `title: str = Field(min_length=1, max_length=120)` and
         `synopsis: str = Field(min_length=1, max_length=1500)`;
       - `_to_brief(position, beat, specification)` normalises with `" ".join(text.split())`;
       - `_parse_outline` enumerates;
       - the bible and the instruction use `brief.index + 1`, which is now the position.
     - Use case: `_require_outline_matches(outline, specification)` replaces `:55-56`, with its
       two messages.
     - CLI: `_slugify` keeps `[:60]`; `_arc_rows` escapes `|`.

4. [ ] **Cache earlier chapters** (commit 4)
   - Tests first.
   - Adapter tests (transport):
     - the first prose request's user content is one text block, the instruction, with no
       `cache_control`;
     - the third request's content is the header, two chapter blocks (`"## T\nP"`) and the
       instruction;
     - each prose request with an earlier chapter has exactly one message-level
       `cache_control`, on its last chapter block;
     - the system block still carries it;
     - no request has more than 2 breakpoints;
     - the outline request has no `cache_control` anywhere;
     - **V8, consecutive beats:** with `cache_control` removed from every block, the
       `system` and the `messages[0].content` blocks before beat 3's new chapter equal beat
       2's, compared as `json.dumps(..., sort_keys=True)`;
     - **V8, drift retry:** the retry's recorded body equals the first attempt's up to the
       instruction block, markers included.
   - Tests that break with the port, and their replacements:
     - The use-case stub (`test_generate_book_use_case.py:39-43`) and the domain stub
       (`test_text_generator.py:15`, called at `:34`) take `preceding_chapters`.
     - `test_should_not_pass_preceding_context_to_the_first_beat` (`:121`) becomes "the
       first beat receives `()`".
     - `test_should_pass_the_previous_chapter_as_context_to_later_beats` (`:129`) becomes
       "beat 3 receives a tuple of exactly the two accepted `GeneratedChapter`s".
     - A new use-case test: a retry receives the same tuple as its first attempt.
     - The adapter's `_write_prose` helper passes a tuple of chapters, and commit 1's
       "preceding context" adapter test is replaced by the block-layout tests above.
     - `test_text_generator.py`: the minimal concrete generator's override accepts a
       sequence of chapters (signature contract).
   - Code:
     - The port signature changes.
     - The use case passes `tuple(accumulator.chapters)` and drops `preceding_context` and
       `_extend_context`.
     - Adapter:
       - `_prose_messages(brief, preceding_chapters, corrective_note) -> List[MessageParam]`
         builds the blocks;
       - `_cached_text_block` is used for the bible and the last chapter;
       - the outline sends a plain premise block.

5. [ ] **Client at the composition root, a one-line exit** (commit 5)
   - Tests first.
   - Adapter tests (factory). These use `monkeypatch` to remove every `ANTHROPIC_*` variable
     and point `HOME` at an empty `tmp_path`. They build only, so they make no network call.
     - `ANTHROPIC_API_KEY=test-key` returns an adapter.
     - `ANTHROPIC_CUSTOM_HEADERS="X-Api-Key: k"` returns an adapter.
     - With nothing set, the factory raises `GenerationError` matching "no Anthropic
       credentials" and `ant auth login`.
     - `ANTHROPIC_PROFILE=missing` raises `GenerationError` containing the SDK's reason
       ("Config file not found").
     - Each failure logs one ERROR, "Anthropic credentials unavailable", whose `vars()` carry
       the correlation id and the reason.
   - CLI tests:
     - `_build_use_case` calls the factory before `_build_narrative_arc_analyzer`, checked by
       the call order on one shared mock's `mock_calls`;
     - when the factory raises, the analyzer builder is never called, and `main` raises
       `SystemExit` whose `code` is "Book generation failed: … Nothing was written; … still
       holds any earlier book.";
     - retarget the three patches of the removed class name (`test_generate.py:155`, `:217`
       and `:302`) to `create_anthropic_text_generator`. Do not delete them:
       `_distance_factory_under_main` would otherwise build a real client.
   - `test_bin_generate_commands.py`:
     - `_dry_run` takes an environment parameter;
     - the new test removes every `ANTHROPIC_*` variable and injects none;
     - the trace's `tox_calls` include `generate` for `--only book --with-book`;
     - `PLACEHOLDER_API_KEY` and its injection go, so the every-stage fixtures also run
       without credentials;
     - check that the new test fails at 46ee4df, where the stage prints "Skipping".
   - Code:
     - The adapter's `__init__(config, client)` takes a required client.
     - Add `create_anthropic_text_generator(config)`. Its presence check is: no credentials
       provider, and no `authorization` or `x-api-key` key (case-insensitive) in
       `client.default_headers`.
     - `generate.py`:
       - imports the factory, not the class, and binds `text_generator` first;
       - `_generate_book` wraps building and executing in `try/except GenerationError`,
         raising `SystemExit` with the "Book generation failed" line.
     - `bin/generate`:
       - the skip at `:598-601` goes;
       - `:89` reads "needs --with-book and Anthropic credentials";
       - `:126-127` says "needs Anthropic credentials (ant auth login or ANTHROPIC_API_KEY)".
     - `tox.ini:217`: "(requires Anthropic credentials; not run in CI)". Add
       `ANTHROPIC_CUSTOM_HEADERS` to the environment's `passenv` (`:220-228`), so a gateway
       key passed as a custom header reaches the factory through tox.
     - The construction test (`:315-320`) is replaced by the factory tests.

6. [ ] **Keep a partial book and replace the previous one** (commit 6)
   - Tests first.
   - `test_generated_book.py`:
     - `GenerationFailure` keeps its fields;
     - `GenerationMetadata()` defaults to `failure=None`;
     - `is_complete` is `True` without a failure and `False` with one.
   - Use-case tests. A stub generator is scripted to raise on the k-th prose call.
     - A first-draft failure at beat 2 of 3 returns a book of 2 chapters. Its
       `metadata.failure` has `beat_index=2` and the error's reason, stop reason and request
       id.
     - The arc covers 2 beats.
     - A first-draft failure at beat 0 re-raises the same `GenerationError`.
     - An outline failure re-raises, and an outline-contract failure re-raises.
     - A failed drift retry at beat 1 keeps the beat's first draft, flagged when it drifts,
       and the book goes on to beat 2.
     - That retry failure logs exactly one WARNING, "Drift retry failed", and no ERROR.
     - A failed drift retry on chapter 1 of a 1-beat book gives a complete 1-chapter book.
     - A failed drift retry on the last beat gives a complete book with that beat flagged.
     - Every failure that ends the run logs exactly one ERROR, "Book generation failed". The
       contract failure is included, with `beat_index` `None`. The event's `vars()` carry the
       correlation id, beat index, reason, stop reason, request id, chapters accepted and four
       token fields. One test per fact.
     - "Completed book generation" carries `is_complete`.
   - CLI tests. A helper runs `main` inside `pytest.raises(SystemExit)` and returns the exit.
     That is allowed: `_hidden_assertions` counts only `assert` statements and `assert_*`
     calls outside tests.
     - A partial book writes its chapter files.
     - Its `arc.md` contains "Status: incomplete — chapter 3 of 3 failed", the correlation id
       and "2 of 3".
     - It renders the figure.
     - Its `SystemExit.code` is "Book generation stopped at chapter 3 of 3: …. Saved 2
       chapters to …".
     - A complete book does not raise.
     - Writing removes earlier `01_a.md`, `100_b.md` and `arc.md` from the output directory.
       It leaves alone `notes.md`, `1_x.md`, a name with non-ASCII digits (`١٢_x.md`) and a
       subdirectory `01_dir.md/`.
     - A run that writes nothing removes nothing.
     - The removal logs its count.
   - Code:
     - Domain types as tested.
     - Use case:
       - `_write_chapters` wraps each beat's first draft in `try/except GenerationError`;
       - the retry loop catches a retry's `GenerationError`, logs the WARNING and stops
         retrying;
       - `execute` builds the metadata with the failure, or re-raises when no chapter was
         accepted;
       - `_log_failure`.
     - CLI:
       - after `_write_book`, `_render_figure` and `_print_summary`, an incomplete book raises
         `SystemExit` with the stop line;
       - `_remove_earlier_book(output_dir)` removes `arc.md` and the regular files whose whole
         name is `(?:0[1-9]|[1-9][0-9]+)_<slug>.md` with a slug `_slugify` returns unchanged;
       - the arc table's `chapter` column and the summary's "Flagged chapters" count from 1;
       - `_arc_report_lines` adds the correlation id and the status line, with chapters as
         "n of N".
     - Keep each function at xenon grade A by splitting the report lines, the removal and the
       retry loop into helpers.
   - **V9 runs on this tree** (see Testing Strategy), before task 8.

7. [ ] **Install `ant` in the development environment** (commit 7, Decision 18)
   - New role `infrastructure/ansible/roles/anthropic-cli`:
     - `defaults/main.yml`: `anthropic_cli_version` 2.24.0, `anthropic_cli_archive_sha256` for
       `amd64` and `arm64` (from the release's `ant_2.24.0_checksums.txt`), and
       `anthropic_cli_install_dir` `/usr/local/bin`.
     - `vars/main.yml`: the `aarch64`/`x86_64` to `arm64`/`amd64` map and the releases URL.
     - `tasks/main.yml`:
       - assert the role pins a release for the architecture;
       - read the installed `ant --version`, and stop when a program there does not answer
         `ant version <n>`;
       - under `--check`, report the install instead of downloading;
       - when it is not the pinned version, in a block:
         - download the archive into a temporary directory, with `get_url`'s `checksum`;
         - unpack only `ant`;
         - check the unpacked `ant --version`;
         - copy it to the install directory as root, mode 0755;
         - and, in `always`, remove the temporary directory;
       - verify the installed `ant --version`, outside `--check`.
   - `playbook-development.yml` lists `anthropic-cli` after `claude-code`. The builder and
     service playbooks do not.
   - Verify with V10 and `ansible-lint`.

8. [ ] **Docs** (commit 8, after V9)
   - `docs/cli.md`, `generate` section:
     - `:754-757` becomes the credentials paragraph (`ant auth login` first, then
       `ANTHROPIC_API_KEY`; the factory checks presence only) and a sentence on how tests
       drive the SDK.
     - `:782-787` is rewritten per SPEC's docs criterion:
       - the cache layout and what V9 measured;
       - the 1,024-token minimum and the 5-minute lifetime;
       - the `input_tokens` definition;
       - stop reasons and the caps to raise;
       - the partial book and the failed drift retry;
       - the replaced files;
       - the SDK's retries and timeouts.
     - The `export` line in the example becomes `ant auth login   # or export
       ANTHROPIC_API_KEY=...`.
     - `:809-811`: `tox -e cli` passes `HOME`, so an `ant auth login` profile works through
       it. An environment key reaches `generate` only through `tox -e generate`.
   - `README.MD`:
     - `:417-430`: "~16.1k input" becomes "~16.1k input tokens outside the cache (that run
       predates cache accounting)", and the credential line is updated the same way;
     - `:246`: "needs Anthropic credentials".
   - `test_docs_claims_consistency.py`: `RETIRED_GENERATION_CLAIMS = ["pay only for the delta",
     "caching the summary-and-outline context"]`, checked against README, `docs/cli.md` and
     `docs/design.md`, in the style of `RETIRED_SHORTLIST_PHRASES` (`:524-545`).
   - `.specs/ROADMAP.md`: a `050` entry in the style of `049`'s (`:102`).
   - `.claude/CLAUDE.md:448`: SPEC Decision 17's wording, only if the owner approves it with
     this spec. `.claude/` is outside every gate, so the edit is checked by reading it.
   - Add a "Verification of the implementation" section to SPEC.md, after its "Verification
     plan": gate counts, V2-V8 results, and
     V9's request ids, durations and usage. No generated output is committed.

## Acceptance Criteria Coverage

| Criterion | Task | Evidence |
|---|---|---|
| One error type crosses the port | 2, 3, 5 | the stop-reason, schema, blank-text, HTTP, transport and credential tests; V4 |
| The reason is one line | 2 | the HTML 502, newline, schema-failure and API-explanation tests |
| The error carries its facts | 2 | the `GenerationError` and request-id tests |
| Usage counted before anything can fail | 2 | the after-failure `consumed_tokens()` tests |
| Only `end_turn` is accepted, no partial text | 2 | the parametrised stop-reason tests |
| Beats numbered by position | 3 | the position and tone tests; V7 |
| Outline must match the request | 3, 6 | the use-case contract tests; its ERROR event |
| Titles, synopses, file names bounded | 3 | the normalisation, bound, slug and pipe tests |
| `TokenUsage` cache split, logs and report | 2 | the domain, per-beat, summary and arc-line tests |
| Port carries chapters, cache layout, stable requests, no outline breakpoint | 4 | the block-layout tests; V8 |
| Live cache hit | 6 | V9 |
| Client outside the adapter, factory checks presence, check runs first | 5 | the factory and call-order tests; V6 |
| Only the adapter imports `anthropic` | 1 | the archrule and its planted-import check |
| Partial book, failed retry continues, one ERROR event, clean exit, `arc.md` status | 5, 6 | the use-case and CLI failure tests; V5 |
| Earlier output replaced, nothing removed when nothing is written | 6 | the removal tests |
| Tests through the real SDK, fixture model, `httpx2` declared, `anthropic` floor | 1, 2 | the harness; the status and stop-reason tests; the lock diff |
| Surviving mutants die | 1, 3 | V7 |
| Docs, other credential claims, doc guard, ROADMAP, `CLAUDE.md`, `bin/generate` | 5, 7 | the doc guard; the `bin/generate` test; reading |
| Gate, both SDKs | all | V1, V2, V3 |

## Testing Strategy

- **Project rules.** Every test follows them:
  - at most two checks per test;
  - assertions only inside test functions;
  - names starting `test_should_`;
  - more than bare mock calls.

  A bullet above that names several facts becomes one test per fact.
- **Log checks** read each record's `vars()`, not `caplog.text`, so a field's absence is
  checked on the record (the spec 040 lesson).
- **The transport harness.**
  - It is the only place that builds SSE bytes and JSON messages, so every adapter test speaks
    the real wire format.
  - It runs under `-W error`, with `max_retries=0` so an HTTP error test makes exactly one
    request.
  - It sends no network traffic: the base URL is `http://fixture.invalid`, and every request
    is answered by the transport.
- **No test sleeps.** The SDK's retry back-off never runs at `max_retries=0`.
- **The environment tests** remove every `ANTHROPIC_*` variable with `monkeypatch`, so a
  developer's own credentials cannot leak into a test or make it pass.
- Verification steps:
  - **V1.** Gate every commit tree with `gate.sh`: tox and shellcheck in a clean worktree.
  - V2-V8 run on commit 6's tree, where the code is complete. Commit 7 adds the `ant` role,
    checked by V1, V2 and V10. Commit 8 changes only docs and the doc-guard test, so V1 gates
    it and V2 is run again on it.
  - **V2.** Run `bin/test` in the arm64 builder image.
  - **V3.** Run `mypy src` in the 2.19.0 environment
    (`spec049/commits/toxwork/default`) and the 2.25.0 environment
    (`dependabot40/toxwork/default`), each after a non-editable install of the tree.
  - **V4.** Run each commit's new adapter tests against 46ee4df's adapter in a scratch
    worktree. For every adapter row of SPEC's failure table, record the exception type and
    message, and compare them with the table. An error raised by the harness is a harness
    defect, not evidence.
  - **V5.** Run the CLI end to end against a local fake server, on both SDKs:
    - a third-beat 400;
    - a truncated outline;
    - a whitespace-only chapter 2;
    - a complete three-beat book.

    The narrative-arc analyzer is real (cached models). Record the exit codes, the files and
    the ERROR events.
  - **V6.** Run `env -i HOME=<empty> PATH=… tox -e generate -- --summary x --model-path
    /nonexistent` on commit 6's tree and at 46ee4df, once with no credentials and once with
    `ANTHROPIC_PROFILE=missing`:
    - commit 6's tree ends with "no Anthropic credentials", then with "Anthropic credentials
      could not be loaded: Config file not found ...", each with the hint;
    - 46ee4df ends with `FileNotFoundError` from loading the projector without credentials,
      and with a `CredentialsError` traceback from building the client under the missing
      profile.
  - **V7.** The four mutants, applied to commit 6's tree in a scratch copy, each fail at
    least one test.
  - **V8.** Task 4's two stability tests, plus a manual diff of the recorded bodies.
  - **V9.** The live check, on commit 6's gated tree. It runs only after V1-V8 pass on that
    tree and the owner approves it at that time.
    - Check `ant auth status` or `ANTHROPIC_API_KEY` first.
    - Copy `configs/structured.yaml` to the scratchpad, adding `generation:
      {prose_max_tokens: 8000, outline_max_tokens: 8000}`.
    - Run `tox -e generate` with:
      - `--config` set to that copy;
      - `--summary "A lighthouse keeper on a fog-bound coast befriends the ghost of a drowned sailor."`;
      - `--num-beats 3 --words-per-beat 800 --retry-budget 0`;
      - `--output-dir` and `--figure-path` in the scratchpad.
    - Capture the JSON logs.
    - It passes on SPEC's four criteria. Record each call's request id, stop reason, duration
      and usage for task 8.
    - If a criterion fails, diagnose in SPEC's order: the write size, the start-to-start gap,
      then V8's bodies. Do not write task 8's caching text until the cause is known. A second
      live call needs its own approval.

## Observability Plan

- **Adapter:** INFO "Anthropic call finished", one per finished call, with `correlation_id`,
  `call`, `beat_index`, `request_id`, `model`, `stop_reason`, the four token fields and
  `duration_seconds`.
- **Factory:** ERROR "Anthropic credentials unavailable", with `correlation_id` and the reason.
- **Use case:**
  - "Generated book beat" gains `cache_write_tokens` and `cache_read_tokens`;
  - "Completed book generation" gains the four token fields and `is_complete`;
  - a new WARNING, "Drift retry failed";
  - a new ERROR, "Book generation failed" (fields in the SPEC).
- **CLI:** INFO "Removed earlier book files", with `removed_files` and the correlation id.
- No credential, prompt or prose text is logged. No new metrics or tracing.

## Risks and Mitigations

- **Risk: the live run shows no cache read.**
  → *Mitigation:* V8 proves the request bodies are stable. V9's size puts chapter 2's prefix
  above 1,024 tokens. V9 runs before the docs, and its failure branch names the checks in
  order, with `duration_seconds` to rule the lifetime in or out.
- **Risk: the SDK's SSE parsing changes in a later version and the scripted events stop
  matching.**
  → *Mitigation:* the events follow the documented stream format. Dependabot PRs run the gate,
  so a mismatch fails there, not in production.
- **Risk: a future SDK deprecates `claude-opus-4-8` and `-W error` turns the warning into a
  failure.**
  → *Mitigation:* the tests use `claude-fixture-model`. Only a live run sends the configured
  model.
- **Risk: rebasing onto PR #40 conflicts in `uv.lock`.**
  → *Mitigation:* the change is the `httpx2` entries and the `anthropic` specifier. After a
  rebase, re-run `uv lock` with uv 0.14.0 rather than hand-merging.
- **Risk: `transform_schema` changes how it renders bounds.**
  → *Mitigation:* the tests compare the sent schema with
  `anthropic.transform_schema(_OutlineSchema)` computed in the test, not with a literal. The
  bounds are enforced by `model_validate_json`, whatever the model sees.
- **Risk: removing earlier files deletes something the user wanted.**
  → *Mitigation:* the rule matches only:
  - regular files named as `generate` names them;
  - in the given directory;
  - when a new book is written (Open Question 3).

  The count is logged.
- **Risk: the use case's failure handling pushes a function past xenon grade A.**
  → *Mitigation:* the first-draft attempt, the retry loop and the failure log are separate
  helpers. Run `tox` per task.
- **Risk: the disk is nearly full** (about 20 GB free).
  → *Mitigation:* this spec regenerates no reports. The gate worktree and tox workdir are
  deleted after each run.
