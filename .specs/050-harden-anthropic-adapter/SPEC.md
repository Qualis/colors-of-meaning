# Feature: Harden the Anthropic text generator

## Overview

`generate` writes a book with Claude and audits it with the colour compass (spec 024). The use
case asks a `TextGenerator` port for an outline, then for one chapter per beat. After each
chapter it measures coherence drift and, within a retry budget, rewrites a chapter that drifts.
`AnthropicTextGeneratorAdapter` is the only implementation of the port. This is review fix #8,
"harden the Anthropic adapter".

A five-agent investigation drove the adapter through the real SDK, against a local fake server,
on the locked SDK (anthropic 2.19.0) and on Dependabot PR #40's (2.25.0). A critic re-ran every
disputed case, and a four-lens review of these drafts re-ran the cases it questioned. No live
API was called. Both SDK versions behaved the same in every case. Five kinds of failure were
found (line numbers are at 46ee4df):

- **Errors escape the port.** The adapter catches only `anthropic.APIError` (adapter `:69`,
  `:88`).
  - A truncated or schema-failed outline raises a raw `pydantic.ValidationError` from
    `messages.parse`, and the tokens that call used are never counted.
  - A negative beat index, or an empty title or synopsis, raises a builtin `ValueError` from
    `BeatBrief`.
  - A chapter whose text is only whitespace raises a builtin `ValueError` in the use case.
  - With no credentials at all, the client builds and the first request raises a builtin
    `TypeError`, after the CLI has loaded the codebook and the projector.
  - With a sign-in that exists but is broken or has expired, the first request raises
    `anthropic.CredentialsError` or `anthropic.WorkloadIdentityError`. Neither is an
    `APIError`.
- **Truncated output is accepted.** Only a `refusal` stop reason is checked (`:146-148`). A
  chapter cut off at `max_tokens`, or a stream that ends cleanly with no stop reason, is
  returned as a finished chapter, and `generate` exits 0. An outline whose JSON happens to
  parse is accepted under `max_tokens`.
- **The model numbers the beats.** The outline schema asks the model for an `index` (`:16-19`).
  That number drives chapter numbers, file names, tone targets and flags. A 1-based outline
  writes files `02`-`07` for a six-beat book, and duplicate indices overwrite chapter files.
  An outline with fewer or more beats than requested passes silently. Titles have no length
  bound, and a 300-character title makes the chapter write fail with `OSError` 36.
- **A failure loses the book.** Nothing above the port catches a `GenerationError`. A failure
  at chapter 5 ends in a traceback and exit 1, with no ERROR log event. The four chapters
  already paid for are discarded, and a stale chapter file from an earlier run stays in
  `reports/book/`.
- **The cost claims are wrong.** `docs/cli.md:785-786` says the adapter caches the
  summary-and-outline context "so per-beat calls pay only for the delta".
  - No request puts a cache breakpoint in `messages`, so every earlier chapter is re-sent
    uncached on every beat and every retry.
  - The bible's breakpoint caches only when the bible reaches Opus 4.8's 1,024-token minimum.
  - The outline's breakpoint can only ever add a cache-write premium, because no later request
    shares the outline's prefix.
  - Cache reads and writes are dropped from the token totals (`:94-96`), so none of this can
    be seen.

The owner decided the four behavioural questions (Decisions 1-4):
- a failure exits cleanly and saves the chapters accepted before it;
- any stop reason other than `end_turn` fails the call;
- the prose request is restructured so earlier chapters are cached, confirmed by one short live
  run;
- beats are numbered by position, and an outline that does not match the request fails before
  any prose is written.

The rest of this spec follows from those decisions: complete token accounting, a credential
check before the projector loads, tests that drive the real SDK, and corrected docs.

## Prerequisite

None that blocks. The fail-closed guard is written `stop_reason != "end_turn"`, which type-checks
on SDK 2.19 and 2.25 under the project's `warn_unreachable` (VERIFIED, both SDKs). The literal
`"schema_enforcement_failed"` joined `StopReason` only in 2.24, so the code never names it.

Dependabot PR #40 (anthropic 2.25.0) merged on 2027-01-01, and this branch starts from main
174fca3, which includes it. The line numbers cited at 46ee4df still hold at 174fca3: between
them only `uv.lock` and two provisioning files changed. The final tree is still type-checked
against both SDK versions (V3).

## User Stories

- As someone running `generate`, I want a failed run to tell me in one line what failed, and to
  keep the chapters it already paid for, so a failure at chapter 7 does not cost me chapters 1-6.
- As someone running `generate`, I want a chapter that was cut off to fail rather than be saved
  as finished, so the book I get is the book I paid for.
- As someone paying for the run, I want earlier chapters cached and every cached and uncached
  token counted, so the reported totals match the bill.
- As someone setting up, I want a run without credentials to fail before it loads the projector,
  and to tell me how to sign in.
- As a maintainer, I want tests that send requests through the real SDK, so they catch a wrong
  request field or a missed stop reason.
- As an evaluator, I want the docs to describe what the adapter actually caches, counts and
  does on failure.

## Acceptance Criteria

### Every failure is a `GenerationError`

- [ ] **One error type crosses the port.** Given any failure of an outline or prose call, the
  adapter raises `GenerationError`, and no other exception type. This covers:
  - any SDK error (`anthropic.AnthropicError` and its subclasses). That includes
    `APIStatusError`, `APIConnectionError` and `APITimeoutError`, and the request-time
    credential errors `CredentialsError` and `WorkloadIdentityError`;
  - an outline that is not valid JSON or does not match the schema (`pydantic.ValidationError`
    is caught and wrapped);
  - any stop reason other than `end_turn`;
  - a response with no text block, or whose text is blank after stripping;
  - an outline that breaks the rules below.

  Bare `ValueError` and `TypeError` are never caught.
- [ ] **The reason is one line.** Each `GenerationError` message is fixed text plus the facts:
  the call, the chapter, the stop reason, the status code or error class, and the request id.
  It never includes a raw response body or `str(ValidationError)`; a schema failure reads "the
  outline did not match the schema (2 errors; first at beats.0.title)". As a backstop,
  `GenerationError.__init__` collapses every run of whitespace in the message to one space.
  - An `APIStatusError` adds the API's own error type and message when the body was JSON
    (`error.type` and `error.api_message`, the message cut to 200 characters), for example
    "chapter 4 failed: HTTP 400 invalid_request_error: effort: 'max' is not supported by this
    model (request req_...)". An HTML body adds nothing.
  - An error event inside the stream reaches the adapter as an `APIStatusError` with status
    200, so its reason names the event's type, not a status: "chapter 4 failed mid-stream:
    overloaded_error: Overloaded (request req_...)".
  - A credential error keeps the SDK's own reason, for example "Config file not found at
    ...", and adds the sign-in hint: "run `ant auth login`, or set ANTHROPIC_API_KEY".
- [ ] **The error carries its facts.** `GenerationError` gains two optional keyword-only
  attributes, `stop_reason` and `request_id`, each `None` when unknown.
  - The request id comes from `APIStatusError.request_id` for an HTTP error.
  - For any failure after the stream opened, it comes from the stream: a stop reason other
    than `end_turn`, a dropped connection, an idle timeout, or a mid-stream error event.
  - It stays `None` for a failure before any response, such as a refused connection or a
    credential error. A `WorkloadIdentityError`'s own request id belongs to the token endpoint,
    not to a Messages request, so it is not used.
- [ ] **Usage is counted before anything can fail.** For every call that returns a message,
  the adapter adds the message's usage to its totals before it checks the stop reason, the
  text or the outline. A truncated, refused or invalid response is still counted.

### Stop reasons fail closed

- [ ] **Only `end_turn` is accepted.** Given a prose or outline response, when its stop reason
  is anything other than `end_turn`, then the adapter raises `GenerationError` whose
  `stop_reason` is the response's stop reason. The messages are:
  - `max_tokens`: "chapter 4 stopped at the max_tokens limit (generation.prose_max_tokens =
    16000); raise it in the config", or the same for the outline and
    `generation.outline_max_tokens`;
  - `refusal`: "chapter 4 was refused by the model's safety classifier";
  - no stop reason (a stream that ends without `message_delta`): "chapter 4's response ended
    without a stop reason". Here `stop_reason` is `None`, so the message is what tells this
    case apart from an HTTP error;
  - anything else: "chapter 4 stopped with stop reason pause_turn".

  The words "before content was produced" are dropped, because a refusal can come after text
  has streamed.
- [ ] **No partial text leaves the adapter.** Text from a response that failed the guard is
  never returned, so it never reaches a chapter file or the context for a later chapter.

### The outline is checked before any prose

- [ ] **Beats are numbered by position.** The outline schema has no `index`. The adapter
  builds the `BeatBrief` for position `i` with `index=i` and
  `target_tone=specification.tone_target_for(i)`. The bible lists `i + 1`, and the prose
  instruction says "Write chapter `i + 1`".
- [ ] **The outline must match the request.** Before any prose call, the use case raises
  `GenerationError` when the outline's indices are not exactly `0 … num_beats - 1`.
  - When the counts differ: "the outline has 7 beats; the specification asked for 8".
  - When the count is right but the numbering is not: "the outline's beats are not numbered 1
    to 8 in order".

  The check replaces the `ValueError` for an empty outline (use case `:55-56`). It also
  protects the file numbering from any future adapter.
- [ ] **Titles and synopses are bounded.**
  - The schema bounds a title to 1-120 characters and a synopsis to 1-1,500 characters.
    `anthropic.transform_schema` moves those bounds into each field's description for the
    model, and `model_validate_json` enforces them (VERIFIED, both SDKs).
  - The adapter collapses every run of whitespace, newlines included, to one space and strips
    the ends.
  - A title or synopsis that is empty after that raises `GenerationError` naming the beat.
- [ ] **File names stay short.** `_slugify` keeps at most 60 characters of the title, so a
  chapter file name stays under 255 bytes even for 4-byte characters (3 + 240 + 3 bytes). The
  arc report escapes `|` in titles, so a title cannot break the table.

### Every token is counted

- [ ] **`TokenUsage` carries the cache split.**
  - It gains `cache_creation_input_tokens` and `cache_read_input_tokens`, both defaulting to 0
    and validated non-negative, so `TokenUsage(10, 20)` still means 10 in and 20 out.
  - `input_tokens` keeps the API's meaning: input neither read from nor written to the cache.
    That equals the tokens after the last breakpoint when the last breakpoint's prefix reaches
    the cache minimum. A shorter, earlier prefix that misses the minimum is cached as part of
    the later one.
  - A new `total_input_tokens` is the sum of the three input fields.
  - `total_tokens` becomes `total_input_tokens + output_tokens`.
  - `TokenUsage` supports `+` and `-`, which the adapter's totals and the use case's per-beat
    differences use.
- [ ] **The adapter reads all four fields.** A missing (`None`) cache field counts as 0.
- [ ] **Logs and the report show the split.** These all show cache writes and cache reads
  beside uncached input and output:
  - the per-beat log, "Generated book beat";
  - the summary log, "Completed book generation";
  - `arc.md`, as in V9: "Tokens: 1760 uncached input + 4049 cache writes + 3673 cache reads =
    9482 input / 5650 output."

### Earlier chapters are cached (Decision 3)

- [ ] **The port carries chapters, not a joined string.** It becomes
  `generate_beat_prose(brief, preceding_chapters: Sequence[GeneratedChapter], corrective_note=None)`.
  The use case passes `tuple(accepted_chapters)`, an immutable snapshot, in place of the
  joined string `_extend_context` built (`:183-187`, removed).
- [ ] **The prose request is laid out for the cache.**
  - `system` is one text block holding the bible, with `cache_control` (breakpoint 1, as
    today).
  - The single user message is a list of text blocks:
    1. a fixed header, "PRECEDING CHAPTERS SO FAR:";
    2. one block per accepted chapter, `"## {title}\n{prose}"`, with `cache_control` on the
       last one only (breakpoint 2);
    3. last, the instruction block, with no breakpoint: chapter number, title, synopsis, word
       target, tone and corrective note.
  - For the first chapter, which has no earlier chapters, the message is the instruction
    block alone.
  - The marker moves forward one chapter on every beat. That is the documented pattern: the
    lookback finds the previous request's entry one block back, and the hash covers content,
    not markers. A marker on every chapter block would exceed the 4-breakpoint limit from
    chapter 5 on.
- [ ] **Requests are stable.**
  - With `cache_control` removed, the system block, the header and each earlier chapter's
    block are identical from one call to the next.
  - A drift retry's request body is byte-identical to its first attempt's up to the
    instruction block, markers included.
  - Each prose request with at least one earlier chapter has exactly one message-level
    marker, on its last chapter block, and at most 2 breakpoints in all. The first prose
    request has no message-level marker, and the outline request has none at all.
- [ ] **The outline sends no breakpoint.** No later request shares the outline's prefix: prose
  requests use the bible as their system block, and the outline alone sends an output format.
  A breakpoint there can only add the 1.25× write premium when a long `--summary-file` pushes
  the premise past the minimum.
- [ ] **One live run confirms the hits** (V9, Decision 3). After implementation, and with the
  owner's approval at the time, one live run is made with the owner's credentials:
  - 3 chapters of 800 words, retry budget 0;
  - a scratchpad config that caps both calls at 8,000 output tokens;
  - output in the scratchpad.

  It passes when all of these hold, each read from the per-call INFO events:
  - chapter 2's call reports `cache_creation_input_tokens > 0`;
  - chapter 3's `cache_read_input_tokens` equals chapter 2's `cache_read_input_tokens +
    cache_creation_input_tokens`, which is the whole prefix through chapter 1;
  - chapter 3's `input_tokens` is below 1,024. The instruction block alone stays below that
    even with a 1,500-character synopsis, and a layout that left chapters 1 and 2 uncached
    would exceed 2,000;
  - `arc.md`'s totals equal the sum of the logged usage.

  No generated output is committed. The request ids and usage are recorded under
  "Verification of the implementation".

### Credentials and the composition root

- [ ] **The client is built outside the adapter.** `AnthropicTextGeneratorAdapter.__init__`
  takes `client: anthropic.Anthropic` as a required argument and never builds one.
- [ ] **A factory checks that credentials are present.** `create_anthropic_text_generator(config)`,
  in the adapter's module, builds `anthropic.Anthropic()` and raises `GenerationError` when:
  - construction raises `anthropic.CredentialsError` (a broken profile or config dir). The
    message keeps the SDK's reason and adds the sign-in hint;
  - or the client holds no credential: no credentials provider, and no `Authorization` or
    `X-Api-Key` header among its default headers. That is where `api_key`, `auth_token` and
    `ANTHROPIC_CUSTOM_HEADERS` land, so a gateway key passed as a custom header counts.
    `tox -e generate` gains `ANTHROPIC_CUSTOM_HEADERS` and the seven workload identity
    federation variables in its `passenv`, so those routes work through tox too, and a test
    checks the list. The message is "no Anthropic credentials: run `ant auth login`, or set
    ANTHROPIC_API_KEY".

  The factory checks presence only. A sign-in that is present but broken, expired or revoked
  fails at the outline call, after the projector loads. It still fails with the one-line
  `GenerationError`, because the adapter wraps the request-time credential errors.
- [ ] **The check runs before the projector loads.** `generate` builds the text generator
  before the narrative-arc analyzer, so a run without credentials fails before the codebook
  and the projector load. Sentence-transformers loads lazily, on the first `encode`, after the
  first prose call. A test proves the analyzer builder is never called.
- [ ] **Only the adapter imports `anthropic`.** An architecture test fails any module under
  `colors_of_meaning` other than the adapter that imports `anthropic`. It is written as a
  `.should` predicate over direct imports, because `should_not_import` is vacuous for external
  packages. The existing rule that the adapter does import it stays.
- [ ] **The development environment installs `ant`** (Decision 18). A role,
  `infrastructure/ansible/roles/anthropic-cli`, runs from `playbook-development.yml`, which
  builds the development image and provisions the Vagrant VM, so `ant auth login` works where
  `generate` runs. It downloads the pinned release's Linux archive for the machine's
  architecture, checks it against a SHA-256 pinned in the role, confirms that the unpacked
  program reports the pinned version, and installs it as `/usr/local/bin/ant`. A rerun at the
  same version changes nothing, and another version of the Anthropic CLI is replaced. Another
  program at that path, such as an Apache Ant launcher, and an architecture the role pins no
  release for both fail before any download. Under `--check` the role reports the install it
  would make and downloads nothing. The builder and service images never call the live API, so they
  do not install it.

### `generate` saves what it has and exits cleanly (Decision 1)

- [ ] **A mid-book failure returns a partial book.**
  - When a chapter's first draft fails after at least one chapter was accepted, the use case
    stops. It analyses the accepted beats and returns a `GeneratedBook` whose
    `metadata.failure` is a `GenerationFailure`: `beat_index` (the beat whose call failed),
    `reason`, `stop_reason` and `request_id`.
  - `GeneratedBook.is_complete` is `metadata.failure is None`.
  - When no chapter was accepted (the outline, its contract check, or chapter 1's first
    draft), the use case re-raises the `GenerationError`.
- [ ] **A failed drift retry does not end the book** (Decision 11). When a drift retry fails,
  the beat stops retrying and keeps its best finished draft, flagged if it still drifts,
  exactly as when the retry budget runs out. The use case logs one WARNING, "Drift retry
  failed", with the correlation id, the beat index, the reason, the stop reason and the
  request id. The book goes on to the next beat.
- [ ] **One ERROR event per failure that ends the run.**
  - The use case logs "Book generation failed" once, at ERROR, for every `GenerationError`
    that ends the run. That includes its own outline-contract failure, logged with
    `beat_index` `null`. The event carries:
    - `correlation_id`;
    - `beat_index`, `null` for the outline;
    - `reason`, `stop_reason` and `request_id`;
    - `chapters_accepted`;
    - the four token fields used so far.
  - A missing credential is logged once, at ERROR, by the factory, as "Anthropic credentials
    unavailable", with `correlation_id` and `reason`.
  - Nothing else logs these failures, and no event holds a credential.
- [ ] **`generate` exits 1 without a traceback.**
  - **Partial book:** `generate` writes the accepted chapters, `arc.md` marked incomplete and
    the figure. Then it exits 1 with "Book generation stopped at chapter 5 of 8: <reason>.
    Saved 4 chapters to reports/book." on stderr.
  - **Raised `GenerationError`:** it writes nothing and exits 1 with "Book generation failed:
    <reason>. Nothing was written; reports/book still holds any earlier book."
  - A complete book exits 0, as today.
  - Exceptions that are not `GenerationError` keep their traceback.
- [ ] **`arc.md` records the run.**
  - It gains the correlation id and a status line: "Status: complete", or "Status: incomplete
    — chapter 5 of 8 failed: <reason>".
  - The chapter count reads "4 of 8".
  - Its table numbers chapters from 1, in a `chapter` column, as the file names and the status
    line do, and the printed summary lists "Flagged chapters" the same way. Before this spec
    both used the 0-based beat index.

### Earlier output is replaced (Decision 12)

- [ ] **Only the command's own files are removed.** When `generate` writes at least one
  chapter, it first removes the files it would itself write from the output directory:
  `arc.md`, and the regular files named as it names a chapter. Such a name is, in full, the
  chapter number from `01` (`0[1-9]` or `[1-9][0-9]+`, ASCII digits, so chapter 100 and up are
  covered and names with other digits are not), an underscore, a slug that the command's own
  slug rule returns unchanged, and `.md`. It does not recurse. It logs how many it removed.
  Other files are left alone, among them `00_readme.md`, `007_x.md`, `01_Notes.md`,
  `01_notes.v2.md` and `01_draft.md.orig`.
- [ ] **A run with nothing to write removes nothing.** When there is no chapter to write, the
  earlier book survives, and the failure line says so.

### Tests drive the real SDK

- [ ] **The adapter's tests go through the SDK.** They use a real `anthropic.Anthropic` whose
  `http_client` is an `httpx2.Client` over `httpx2.MockTransport`.
  - The transport records each request's JSON body.
  - It replies in the request's own mode: scripted server-sent events when the body has
    `"stream": true`, otherwise the equivalent JSON message (today's outline call is not
    streamed).
  - It can also reply with an HTTP status and body, or raise a transport error before or
    after `message_start` (VERIFIED feasible under `-W error`, both SDKs).
  - Request checks read the recorded body: model, `max_tokens`, thinking, effort, output
    format, system blocks, message blocks and breakpoints.
  - Response checks cover:
    - the stop reasons `max_tokens`, `refusal`, `pause_turn`, `stop_sequence`, `tool_use`,
      `model_context_window_exceeded` and `schema_enforcement_failed`, and a stream with no
      stop reason. The tests name every literal; the source names only `end_turn`;
    - missing cache fields;
    - thinking-only and blank content;
    - HTTP 400, 429, 500, 529 and an HTML 502, with `max_retries=0`;
    - a mid-stream error event and a mid-stream drop;
    - a credentials provider that raises.
- [ ] **No fixture model is ever deprecated.** The tests use the model id
  `claude-fixture-model`, which the SDK's deprecation list can never contain. A future SDK
  that deprecates `claude-opus-4-8` therefore cannot break the gate through a
  `DeprecationWarning` under `-W error`.
- [ ] **The surviving mutants die.** These four mutants survive today, and each now fails at
  least one test (V7):
  - `max_tokens` ignored;
  - "Write chapter `{index}`" without the `+ 1`;
  - the bible listing `{index}` without the `+ 1`;
  - position-blind tone targets.
- [ ] **`httpx2` is declared, and `anthropic` has a floor.**
  - `httpx2` joins the `testing` extra. It is already in the closure (2.17.0) as the SDK's
    transport, and tests that import it should not rely on a transitive dependency.
  - `anthropic` gains the floor `>=2.19`, the oldest version the code is checked against
    (V3).
  - The lock adds no package.

### Docs tell the truth

- [ ] **`docs/cli.md` `generate`** describes:
  - credentials: `ant auth login` first, `ANTHROPIC_API_KEY` second, and that the factory
    checks only presence, so a broken or expired sign-in fails at the first call;
  - that the development VM and image install `ant`, and that the VM, which has no browser,
    signs in with `ant auth login --no-browser`;
  - what is cached, and when caching cannot help:
    - a marked prefix below 1,024 tokens on `claude-opus-4-8`;
    - after the 5-minute cache lifetime, when a chapter and its colour analysis take longer
      than that: about 15,000 output tokens at V9's rate, which `xhigh` or `max` can reach
      near the default 16,000-token cap;
  - what is counted, with `input_tokens` defined as input neither read from nor written to
    the cache;
  - fail-closed stop reasons and the config fields to raise;
  - the failure exit and the partial book;
  - what a failed drift retry does;
  - the output-directory replacement;
  - the SDK's retries: up to 2, only before the response starts, on connection errors, 408,
    409, 429 and 5xx, unless the server's `x-should-retry` header says otherwise;
  - the SDK's timeouts: 5 s to connect, up to 10 minutes per read until the response headers
    arrive, then at most 5 minutes between stream events. A failure after the stream started
    is not retried and fails the call;
  - that tests drive the real SDK over a mock transport.
- [ ] **The other credential claims.**
  - `docs/cli.md:809-811` says `tox -e cli` passes no `ANTHROPIC_*` variable. It stays true,
    and gains that `tox -e cli` passes `HOME`, so an `ant auth login` profile works through it.
  - `tox.ini:217`, `bin/generate:126-127` and `README.MD:246` say "Anthropic credentials", not
    an API key.
- [ ] **`README.MD:417-430`** qualifies the "~16.1k input" figure as input outside the cache,
  counted before cache tokens were recorded. It gives the credential line `ant auth login` or
  `ANTHROPIC_API_KEY`.
- [ ] **A doc guard rejects the retired claims.** `test_docs_claims_consistency.py` rejects
  "pay only for the delta" and "caching the summary-and-outline context" in `README.MD`,
  `docs/cli.md` and `docs/design.md`.
- [ ] **`.specs/ROADMAP.md`** gains a `050` entry, as specs 043-049 did.
- [ ] **`.claude/CLAUDE.md:448` is reworded, with the owner's approval** (Decision 17). Today
  it says the only secret is `ANTHROPIC_API_KEY`, loadable from "a git-ignored `.env`". Nothing
  loads `.env` into the environment: `ApplicationSettings` reads only `APP_`-prefixed fields
  (`shared/configuration.py:36-41`).
- [ ] **`bin/generate`'s book stage stops skipping profile-only setups** (Decision 16). Today
  it skips unless `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` is set (`:598-601`), so a user
  signed in with `ant auth login` cannot run it. The CLI's check is the single gate. The stage
  description says "Anthropic credentials", not "a live API key".

### Gate

- [ ] `tox` passes with 100% coverage on every commit, with the CI toolchain (tox 4.71.1,
  tox-uv 1.40.1, uv 0.14.0, Python 3.11), in a clean worktree. `shellcheck -x ./*.sh bin/*`
  also passes.
- [ ] The final tree passes `mypy src` against anthropic 2.19.0 and 2.25.0 (V3).
- [ ] No committed report changes. Generated books are git-ignored, and no other report reads
  the generator.

## Hexagonal Layer Impact

### Domain Layer (`src/colors_of_meaning/domain/`)

- `model/generated_book.py`:
  - `TokenUsage` gains the two cache fields, `total_input_tokens`, a new `total_tokens`, `+`
    and `-`.
  - New frozen `GenerationFailure`: `beat_index: int`, `reason: str`,
    `stop_reason: Optional[str]`, `request_id: Optional[str]`.
  - `GenerationMetadata` gains `failure: Optional[GenerationFailure] = None`.
  - `GeneratedBook` gains `is_complete`.
- `service/text_generator.py`:
  - `GenerationError.__init__(message, *, stop_reason=None, request_id=None)`, which
    collapses whitespace in the message.
  - `generate_beat_prose` takes `preceding_chapters: Sequence[GeneratedChapter]`.

No I/O, and no new imports beyond `generated_book`, which the port already imports.

### Application Layer (`src/colors_of_meaning/application/`)

`use_case/generate_book_use_case.py` gains:
- the outline-contract check, with its two messages;
- chapters passed as a tuple;
- a `GenerationError` catch per beat, returning a partial book when at least one chapter was
  accepted;
- a failed retry that keeps the best finished draft and continues;
- the ERROR and WARNING events;
- the cache split in the per-beat and summary logs.

`_extend_context` and `_ChapterAccumulator.preceding_context` are removed.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

`generation/anthropic_text_generator_adapter.py`:
- Both calls stream through one private helper. Each request is typed as
  `anthropic.types.message_create_params.MessageCreateParamsBase`, which has no `stream` key
  and is accepted by `Messages.stream()`. The helper:
  - captures `stream.request_id`;
  - counts usage;
  - logs one INFO event per finished call, with its duration;
  - applies the stop-reason and blank-text guards;
  - wraps `anthropic.APIStatusError` with its request id, then every other
    `anthropic.AnthropicError` with the stream's request id when it has one.
- The outline uses `output_config={"effort", "format": {"type": "json_schema", "schema":
  anthropic.transform_schema(_OutlineSchema)}}`, then validates the last text block with
  `_OutlineSchema.model_validate_json`. `messages.parse` is no longer used.
- The schema drops `index` and gains the bounds. Titles and synopses are normalised.
- The prose request takes its new block layout.
- `__init__` takes a required client.
- New module-level `create_anthropic_text_generator(config)` builds the client and checks that
  credentials are present.

No new files.

### Interface Layer (`src/colors_of_meaning/interface/`)

`cli/generate.py`:
- builds the generator through the factory, before the analyzer;
- catches `GenerationError` and exits through `SystemExit(<one line>)`;
- writes a partial book;
- replaces its own earlier files;
- bounds `_slugify` and escapes `|`;
- adds `arc.md`'s status, correlation id and token split.

The CLI no longer imports the adapter class, only the factory.

### Shared Layer (`src/colors_of_meaning/shared/`)

`synesthetic_config.py`: the `generation.outline_max_tokens` default rises from 4,096 to 16,000
(Decision 6).

### Outside `src/`

- `pyproject.toml` (the `anthropic` floor, `httpx2` in `testing`) and `uv.lock`.
- `bin/generate`: the book stage's skip, its description and its help text.
- `tox.ini:217-228`: the `generate` environment's description, and `ANTHROPIC_CUSTOM_HEADERS`
  in its `passenv`.
- `docs/cli.md`, `README.MD`, `.specs/ROADMAP.md`.
- `infrastructure/ansible/roles/anthropic-cli/` and `infrastructure/ansible/playbook-development.yml`
  (Decision 18).
- Tests:
  - `tests/colors_of_meaning/infrastructure/generation/test_anthropic_text_generator_adapter.py`
    (rewritten onto the transport);
  - the use-case, CLI, domain-model, config, doc-guard and `bin/generate` tests;
  - `test_synesthetic_architecture.py`.
- `.claude/CLAUDE.md:448`, with the owner's approval.

## API Contracts

No API route changes. The HTTP API never calls the generator. The OpenAPI snapshot is untouched.

The outbound contract with the Anthropic API is checked two ways. mypy checks every request
against the SDK's published types. The tests check the recorded request bodies.

## CLI Impact

`generate` keeps every flag. Its behaviour changes in five ways:
- it exits 1 with one line, not a traceback, on any `GenerationError`;
- on a mid-book failure it writes the chapters it has;
- a failed drift retry keeps the best draft and the book goes on;
- it replaces its own earlier chapter files;
- it fails before loading the projector when no credentials are present.

`arc.md` gains a status line, the correlation id and the token split.

## Dependency Injection

The Anthropic client moves to the composition root. The CLI asks an infrastructure factory for
the generator, and the factory builds the client and checks it. No interface module imports
`anthropic`. The use case still receives a `TextGenerator`.

## Observability

- **Adapter:** one INFO event per finished call, "Anthropic call finished", with:
  - `correlation_id`, `call` (`outline` or `prose`) and `beat_index` (prose only);
  - `request_id`, `model` (the model the response names) and `stop_reason`;
  - `input_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens` and
    `output_tokens`;
  - `duration_seconds`, timed around the stream. With the log timestamps, it tells a lapsed
    5-minute cache lifetime apart from an invalidator.

  It is logged before the guard, so a truncated call is visible too. An HTTP error has no
  message, so it carries its request id in the `GenerationError` instead.
- **Use case:**
  - "Generated book beat" gains `cache_write_tokens` and `cache_read_tokens` differences.
  - "Completed book generation" gains the four token fields and `is_complete`.
  - WARNING "Drift retry failed" and ERROR "Book generation failed" (fields above).
- **Factory:** ERROR "Anthropic credentials unavailable".
- **CLI:** INFO "Removed earlier book files" with the count.

Every event carries the correlation id (spec 046's JSON lines). No event this spec adds holds a
credential, a prompt or prose. The adapter logs nothing at WARNING or above, and `generate`
logs no failure of its own; tests check both. `cli_started`, from spec 046, logs every argument,
`--summary` among them, and this spec leaves it as it is (a recorded follow-up).

## Evidence from the investigation

A five-agent workflow (failure modes, SDK surface and docs, prompt caching, flows and claims,
and a critic) ran each case against a local fake server on anthropic 2.19.0 and 2.25.0, with
identical results. A four-lens review of these drafts (SDK, caching, flow, evidence), each
checked by an adversarial verifier, re-ran the cases it questioned. The scripts are in the
session scratchpad, not committed. The official pages cited were fetched during the
investigation.

**Failure paths** (VERIFIED on both SDKs unless a row says otherwise). "Checked by" names the
step that reproduces the row at 46ee4df and shows it fixed.

| Case | Today | Checked by |
|---|---|---|
| Outline JSON cut at `max_tokens` | `pydantic_core.ValidationError`, tokens counted `[0, 0]` | V4 |
| Outline `schema_enforcement_failed` with invalid JSON | same | V4 |
| Outline refused after partial JSON | same; the refusal is hidden | V4 |
| Outline with valid JSON under `max_tokens` | accepted | V4 |
| Outline beat with `index: -1` | builtin `ValueError` from `BeatBrief` | V4 |
| Outline 1-based, 1 beat for `num_beats=3` | accepted as `[(1, 'x')]` | V4; the use case's contract test (commit 3) |
| `outline_max_tokens = 21334` | client-side `ValueError` ("Streaming is required") | V4 |
| Prose cut at `max_tokens` | returned as the chapter ("Cut off mid") | V4 |
| Prose stream ends cleanly before `message_delta` | returned as the chapter ("Half a chap"), stop reason `None` | V4 |
| Prose refused mid-stream after text | `GenerationError` "... before content was produced" | V4 |
| Prose `end_turn` with only whitespace text | returned; the use case then raises builtin `ValueError` | V4, V5 |
| Prose SSE error after `message_start` | `GenerationError`; the 900 input tokens at `message_start` are not counted | unchanged (Out of Scope) |
| No credentials (`env -i`, empty `HOME`) | client builds; first request raises builtin `TypeError` | V6 |
| `ANTHROPIC_PROFILE=missing`, or `ANTHROPIC_CONFIG_DIR` empty | `anthropic.CredentialsError` at construction | V6; the factory tests (commit 5) |
| Profile whose credentials file is missing, or whose refresh is refused | first request raises `CredentialsError` or `WorkloadIdentityError`, not an `APIError` (review, VERIFIED) | V4 |
| `_write_chapter` with a 300-character title (no SDK involved) | `OSError` 36; in the CLI it runs after every chapter (READ `generate.py:188-189`) | unit test |
| Third beat fails with HTTP 400 through the CLI | traceback, exit 1, chapters 1-2 lost, no ERROR event | V5 |

**Planned call shape** (VERIFIED):
- **Type-checking.** `messages.stream(..., output_config={"effort": ..., "format": {"type":
  "json_schema", "schema": anthropic.transform_schema(_OutlineSchema)}})` passes `mypy --strict
  --warn-unreachable` with the project config on 2.19.0 (mypy 2.4.1) and 2.25.0 (mypy 2.5.0).
  - A request typed `MessageCreateParamsBase` and passed as `**request` also passes.
  - One typed `MessageCreateParamsStreaming` fails ("Extra argument "stream""), because
    `Messages.stream()` has no `stream` parameter.
- **At runtime.** Over `httpx2.MockTransport`, under `-W error`, the same call returns:
  - the request id from `stream.request_id`;
  - all four usage fields;
  - an outline that `model_validate_json` accepts;
  - a `ValidationError` for a 121-character title.
- **Schema bounds.** The schema sends `maxLength`/`minLength` inside each field's description.
- **The outline's transport.** `messages.parse` is not streamed: it needs a JSON reply, and an
  SSE reply raises `AttributeError` inside the SDK. That is why the harness answers in the
  request's mode.
- **Credentials at construction.**
  - With no credentials, `client.api_key`, `client.auth_token` and `client.credentials` are
    all `None`. With `ANTHROPIC_API_KEY=''` they are also all `None`, because the SDK reads an
    empty variable as unset.
  - A gateway key in `ANTHROPIC_CUSTOM_HEADERS` also leaves them `None`, yet requests succeed,
    because `_validate_headers` accepts any `Authorization` or `X-Api-Key` header. That is why
    the factory reads the default headers.
- **Credentials at request time.** `CredentialsError` and `WorkloadIdentityError` subclass
  `AnthropicError`, not `APIError`, and `_base_client` re-raises them unwrapped.
- **Request ids.**
  - `anthropic.APIStatusError.request_id` is typed `str | None`.
  - `get_final_message()` carries no request id on either version, so the stream's id is read
    inside the `with` block.
  - A drop or idle timeout after `message_start` raises `APIConnectionError` or
    `APITimeoutError`, neither of which has a request id. The stream's id is already known by
    then.
- **Error text.** `str(APIStatusError)` includes the raw body, so an HTML 502 spans several
  lines. `str(ValidationError)` always does. That is why messages are built from facts.
- **Retries and timeouts.** `_constants.py` sets `DEFAULT_TIMEOUT = Timeout(600, connect=5)`,
  `DEFAULT_MAX_RETRIES = 2` and `DEFAULT_STREAM_IDLE_TIMEOUT = 300`.
  - A streamed call's read timeout becomes 300 s once the headers arrive.
  - Retries happen only before the response starts, and `x-should-retry` overrides the status
    rules.
  - A mid-stream error event, drop or idle timeout is not retried.

**mypy and the literal** (VERIFIED by the critic): on 2.19, `if stop_reason ==
"schema_enforcement_failed":` is "unreachable" under `warn_unreachable` unless its body is a
bare `raise`. `!= "end_turn"` passes on both versions. The SDK's `Literal`, not the mypy
version, decides it.

**Caching** (READ, the official prompt-caching page fetched during the investigation):
- **Minimum.** The minimum cacheable prompt is 1,024 tokens on Claude Opus 4.8 and 512 on the
  Opus 5 line. A prompt below the minimum is processed without caching, even when marked. An
  older bundled skill copy gives Opus 4.8 4,096; it is stale and not cited.
- **Breakpoints.** At most 4 breakpoints are allowed. A breakpoint looks back up to 20 blocks
  for an earlier entry. The documented growing-conversation pattern moves the marker to the
  newest block on every turn.
- **Lifetime.** The default lifetime is 5 minutes, measured from the start of the request that
  writes or reads the entry, so generation time counts against it.
- **Accounting.** `usage.input_tokens` is input neither read from nor written to the cache. It
  equals the tokens after the last breakpoint when the last marked prefix reaches the minimum,
  since that prefix contains every earlier one.
- **What the new layout saves.** Earlier chapters are about 75% of a default book's input
  (INFERRED from the captured request sizes). With the new layout, about 78-80% of input
  becomes cache reads, saving roughly $0.06-0.12 per default book at Opus 4.8 prices. That
  assumes each beat starts within 5 minutes of the previous one, which holds at the default
  `high` effort (INFERRED: the README run averaged about 1k output tokens per call). A chapter
  slower than 5 minutes makes the next beat write its prefix again at 1.25× and read nothing.
  Hits can only be confirmed from a live run's usage (V9).

**Mutants** (VERIFIED by the critic in a scratch copy): with `max_tokens=1`, or with "Write
chapter `{index}`", all 497 generation tests still pass. The bible-numbering and tone-position
mutants also survive.

**On disk** (READ): `reports/book/` (git-ignored) holds files from two runs. Jul 17's are
numbered `02`-`07` for a six-beat book (INFERRED: a 1-based outline). Aug 5's are numbered
`01`-`06`. They sit side by side because nothing clears the directory.

**Model** (READ, the models overview and deprecations pages): `claude-opus-4-8` is active, with
retirement no sooner than 2027-05-28. The pages name Claude Opus 5.6 as the current Opus.

## Superseded spec 024 claims

Spec 024 is not edited. These claims stop holding, or never held:

| Spec 024 | Claim | Now |
|---|---|---|
| SPEC:80-82 | "a validated outline of the requested number of `BeatBrief`s" | The count was never checked. It is checked from this spec on. |
| SPEC:137-138, PLAN:17-18 | the bible "is sent once with `cache_control` prompt caching so per-beat calls only pay for the delta" | Earlier chapters were never cached, and the bible cached only above 1,024 tokens. Earlier chapters are cached from this spec on. |
| SPEC:139-141, PLAN:133-135 | refusals and the SDK's typed exceptions surface as a generation error | Other exceptions crossed the port. All do from this spec on. |
| SPEC:141, PLAN:23-25, :151-153 | "This is the only layer that imports `anthropic`", pinned by architecture tests | The domain and application allowlists already forbade it. Interface and the rest of infrastructure were unconfined. The confinement rule is added here. |
| PLAN:157-159 | "check `stop_reason` before reading `content`" | Only `refusal` was checked. All stop reasons are checked from this spec on. |
| PLAN:163-165 | cost is bounded by prompt-caching the bible | See the caching row. |

## Out of Scope (recorded follow-ups)

- **Retries and timeouts.** They stay at the SDK's defaults, documented as in the docs
  criterion. The use case's retry budget covers colour drift only, and a failed call is never
  re-sent by the adapter.
- **A one-hour cache lifetime.** `ttl: "1h"` at `xhigh` or `max` effort would keep the prefix
  through slow chapters.
- **A spend ceiling.** There is no total-token ceiling or dollar line. The worst case is
  `1 + num_beats × (1 + retry_budget)` paid calls, 25 at the defaults.
- **Resuming a failed book.**
- **Usage from a stream that fails after `message_start`.** Its input tokens may be billed but
  are not counted. Reading them needs `current_message_snapshot`, which asserts when no
  `message_start` arrived. This is documented as a known undercount.
- **An `AssertionError` from a malformed stream** (no `message_start`). It is a protocol
  violation that only a fake server produced. It stays unwrapped.
- **Output caps derived from effort or beat count, and checking effort against the model.** At
  `xhigh` or `max` the effort docs advise far larger caps. The caps stay config-only, and a
  truncation now fails with the field to raise (Decision 6). An effort the model does not
  support fails as the API's HTTP 400, wrapped.
- **More provenance in `arc.md`:** the served model, the date and the SDK version. The
  per-call INFO events carry the served model, keyed by the correlation id `arc.md` now
  records.
- **Adapter state.** One adapter still serves one book: `generate_outline` sets the bible, and
  the counters never reset.
- **Moving to a newer Opus** (Open Question 2).
- **`cli_started` logs `generate`'s `--summary`.** Spec 046's start event records every
  argument. A summary is the user's own text, not a credential, but it is book material in the
  logs.
- **Keeping `ant` current.** The role pins 2.24.0 and Dependabot cannot see the pin. A bump
  changes the version and both checksums, which the release's checksums file gives.
- **`arc.md`'s coherence column.** It shows each chapter's coherence within the finished book,
  while flagging used the coherence when the chapter was written. In V9 chapter 1 reads 8.2320
  in the table and was 0.0 when written. This predates the spec: main builds the table the same
  way.
- **The roughly 200 fictional "Coconut" examples in `.claude/skills`** (a separate rewrite).

## Decisions

### Decision 1: a failure exits cleanly and saves what it has (owner)

The owner chose "Exit cleanly, save chapters" over two alternatives: a general error exit in
`run_cli` for all 23 CLIs, and keeping the traceback.

`generate` catches `GenerationError` only, prints one line, exits 1, and writes the chapters
accepted before the failure with `arc.md` marked incomplete. With no chapter accepted, there is
nothing to mark, so the earlier book is left as it was and the line says so (Open Question 3).
A resume path is out of scope.

### Decision 2: anything but `end_turn` fails the call (owner)

The owner chose "Fail the chapter" over three alternatives: retrying with a larger cap, sending
a "continue" turn, and keeping the chapter flagged. One rule covers prose and outline, and the
call's tokens are counted first.

What a failed call does to the book depends on which call it was:
- a failed first draft ends the book as Decision 1 describes;
- a failed drift retry ends only that beat's retries (Decision 11).

### Decision 3: restructure the prose request for the cache, then check it live once (owner)

The owner chose "Restructure + one live check" over "correct the docs only". The layout is in
the criteria. It uses 2 of the 4 breakpoints. Each chapter is its own block, so the previous
request's entry is one block back, well inside the 20-block lookback. A drift retry sends the
identical prefix and reads all of it.

The owner approved one short live run of 3 chapters with their credentials, under $1. At the
default 400 words, chapter 2's prefix (bible plus chapter 1) can fall under 1,024 tokens. Then
nothing is cached for chapter 3 to read, and the run proves nothing. So V9 uses 3 chapters of
800 words with retry budget 0: 4 paid calls.

- **Estimate.** About $0.35 (INFERRED from the README run's 16.1k in / 7.2k out at Opus 4.8's
  $5/$25 per million tokens). That basis gives $0.26 for the README run itself, so the estimate
  was high. V9 measured about $0.18 at list prices ("Verification of the implementation").
- **Worst case.** About $0.85 as approved, but the input term was undercounted. A scratchpad
  config caps each call at 8,000 output tokens, so 4 × 8,000 × $25/M = $0.80. If chapters 1 and
  2 end just under the cap as text, writing them to the cache at $6.25/M and reading chapter 1
  back at $0.50/M adds about $0.12 of input, so the true worst case was about $0.92, still under
  the $1 the owner approved.

V9 was planned for commit 6's tree, before commit 8's docs. It ran after them instead, on a tree
whose `src` and `tox.ini` equal commit 8's, which are also commit 6's. The docs' cache paragraph
was then checked against V9's usage and corrected. Open Question 1 asks the owner to confirm the
size.

### Decision 4: number beats by position and check the outline before any prose (owner)

The owner chose "Fail before any prose" over two alternatives: retrying the outline once, and
accepting it with requested and returned counts recorded.

The schema drops `index`, so the model cannot number beats. The use case checks the outline
contract, which is provider-agnostic and protects file numbering from any adapter. The adapter
checks strings, which depend on the schema.

### Decision 5: stream both calls; validate the outline after the guard

`messages.parse` validates the text before the caller can see usage or the stop reason. That
is why a truncated outline raises `ValidationError` with its tokens lost.

Streaming the outline with a raw `output_config.format` from `anthropic.transform_schema` sends
the same request body. It lets one helper serve both calls: request id, usage, log, guards and
error wrapping. It also removes the client-side "Streaming is required" ceiling above about
21,333 `max_tokens`.

`stream(output_format=...)` is not used: it parses during iteration, so it raises before usage
is available. The adapter validates the last text block itself, because a structured response
puts its JSON in one text block after any thinking.

### Decision 6: raise the outline cap, keep the caps in config

Adaptive thinking shares `max_tokens` with the outline JSON, and the JSON grows with
`num_beats`. 4,096 leaves little room at high effort. Output is billed by use, not by cap, so
`outline_max_tokens` rises to 16,000, matching prose. Streaming makes larger values safe.

The caps are not derived from effort or `num_beats`, and no flags are added. A truncation now
fails with a message naming the field to raise, and the docs say to raise both caps for `xhigh`
and `max`.

### Decision 7: the cache split is counted, and `input_tokens` keeps the API's meaning

The fields mirror the API's names, so an "Anthropic call finished" line, which also holds the
request id, can be matched to a Console usage record. The per-beat log uses shorter names:
`tokens_in`, `tokens_out`, `cache_write_tokens` and `cache_read_tokens`.
Folding cache tokens into `input_tokens` would hide whether caching works.

`total_tokens` must include cache tokens. Otherwise restructuring for the cache would make the
reported totals fall several-fold for the same work. That is why this change lands in the same
commit as the guard, before the caching commit.

### Decision 8: a structured error, and a failure value on the book

`GenerationError` gains `stop_reason` and `request_id`, so the ERROR event can log them as
fields rather than parse a message.

`GenerationFailure` is a plain value in the domain model (`generated_book.py`), because
`generated_book` cannot import the port's exception without an import cycle. The use case
converts one into the other.

### Decision 9: each failure is logged once, where its facts are

- The use case knows the beat, the correlation id and the tokens so far. It logs every failure
  that ends the run, its own outline-contract failure included.
- The factory logs a missing credential, which happens before the use case exists.
- The CLI only prints the one line.
- The adapter logs every finished call at INFO with its request id and duration, so a live run
  can be traced in the Console call by call.

### Decision 10: an infrastructure factory builds the client and checks it for credentials

`CLAUDE.md` requires dependency injection, and the adapter built its own client. The factory
lives in the adapter's module, because only that module may import `anthropic` (the new
architecture rule).

The factory checks presence only: a credentials provider, or an `Authorization` or `X-Api-Key`
default header. That matches the SDK's own request-time test, `_validate_headers`, and is the
state in which the first request raises `TypeError`. Catching `TypeError` at request time
instead would also swallow real bugs.

A present credential can still fail at request time: a missing credentials file, a revoked
refresh, or a workload-identity token file that is absent. Those raise `AnthropicError`
subclasses, which the adapter wraps like any other SDK error.

### Decision 11: a failed drift retry keeps the beat's best draft and the book goes on

A drift retry runs only after a finished draft exists, and that draft was paid for. The retry
is optional: when the budget runs out, the beat keeps its best draft and is flagged. A failed
retry is treated the same way:
- the beat keeps its best draft, flagged if it still drifts;
- a WARNING records the failure;
- the book goes on.

A persistent failure, such as a revoked sign-in, then fails the next beat's first draft, which
ends the book with every earlier chapter saved. A transient one, such as an overloaded server,
costs only the rewrite.

This extends the owner's Decision 1, which spoke of chapters accepted before a failure, so
Open Question 4 asks the owner to confirm it.

### Decision 12: `generate` replaces only its own earlier files

The options were:
- remove the command's own earlier files at write time;
- refuse to start when the directory holds chapters, which would make every second run of
  `bin/generate --with-book` fail;
- write to a per-run subdirectory, which moves the documented paths.

Removing at write time keeps the paths and leaves a failed run's earlier book in place. It
matches only names `generate` itself writes, in the directory it was told to use. Open
Question 3 asks the owner to confirm.

### Decision 13: bounds on what the model writes

The bounds are:
- a title, 120 characters;
- a synopsis, 1,500 characters;
- the slug, 60 characters.

They are generous for a chapter title and keep file names far below the 255-byte limit. They
also stop a runaway synopsis from inflating the bible that every later request carries.
Whitespace is normalised before the empty check, so a title of only newlines fails.

### Decision 14: test through the real SDK

`SimpleNamespace` doubles cannot see a request field the SDK would send, or a stop reason the
adapter forgot. The recorded-transport tests check:
- the request bodies;
- every stop reason and usage shape;
- how each transport and credential failure surfaces.

The architecture test that forbids `cast` in the adapter stays. The floor `anthropic>=2.19`
records the oldest version those tests and mypy have passed against.

### Decision 15: keep `claude-opus-4-8`

This spec makes the adapter honest about the model it already uses. The fetched pages name
Claude Opus 5.6 (`claude-opus-5-6`) as the current Opus. Moving to it changes:
- the cost ($4/$20);
- the cache minimum (512);
- effort's default;
- the refusal surface.

That is a separate decision (Open Question 2).

### Decision 16: `bin/generate` stops second-guessing credentials

Its environment check predates `ant auth login` profiles, and it skips users who are signed in.
`--with-book` is already an explicit opt-in, and the CLI now fails fast and cleanly without
credentials. So the stage runs, and a missing credential fails it with the CLI's one-line hint.
The `bin/generate` test stops injecting a placeholder key, so it proves the stage no longer
depends on one.

### Decision 17: the `CLAUDE.md` secrets line (approved by the owner)

The owner approved this wording for `.claude/CLAUDE.md:448`:

> - Load secrets from the environment. Today the only one is the Anthropic credential that book
>   generation uses, which the SDK resolves from `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` or
>   an `ant auth login` profile. Nothing reads `.env` into the environment.

The second review found it incomplete. The factory and `tox -e generate` also accept a gateway
key in `ANTHROPIC_CUSTOM_HEADERS` and workload identity federation, and tox passes two other
secrets. The owner approved the line as it now stands:

> - Load secrets from the environment: the Anthropic credential that book generation uses
>   (`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, a gateway key in `ANTHROPIC_CUSTOM_HEADERS`,
>   workload identity federation variables, or an `ant auth login` profile),
>   `HUGGING_FACE_HUB_TOKEN` for downloads, and `TWINE_PASSWORD` for `tox -e publish`. Nothing
>   reads `.env` into the environment.

### Decision 18: install `ant` in the development environment with a pinned, checked role (the owner's request)

The owner asked for `ant` to be installed through the project's Ansible in the environments that
need it. Only the development environment runs `generate` against the live API; CI's builder
image and the service image never do. So the role joins `playbook-development.yml` alone, which
reaches the development image (`development.pkr.hcl`) and `vagrant provision`.

The official Linux installer (`curl -fsSL https://platform.claude.com/install/ant.sh | sh`)
downloads `ant_<version>_linux_<arch>.tar.gz` from the GitHub release, checks it against the
release's checksums file, runs the unpacked `ant --version`, and installs into `/usr/local/bin`
when run as root. It refuses to overwrite another program named `ant`. The role does the same in
Ansible tasks, with three differences:
- It pins the version, as the other roles pin Packer and semgrep, so a rebuilt image does not
  change under the project.
- It pins each architecture's SHA-256 in the role, instead of trusting a checksums file
  fetched beside the archive, so a replaced release asset fails the download.
- It pins x86_64 and aarch64 only, the machines the development environment runs on. The
  release also ships 32-bit x86 and ARM archives, which the role refuses with a message that
  names the two it pins.

The installer recognises another program by its file type (a directory, a link or a `#!`
script). The role asks it for its version instead: anything that does not answer
`ant version <n>` is another program, and the role stops without installing.

The release also ships a `.deb`. Debian already has an unrelated package named `ant` (Apache
Ant), so the role uses the archive, as the installer does.

The development VM has no browser, so the sign-in there is `ant auth login --no-browser`. It
prints a URL to open on the host, then takes the code back.

## Open Questions

1. **The live check's size.** Decision 3 changes the approved "3 chapters" to 3 chapters of 800
   words, retry budget 0 and 8,000-token caps, so that a cache read is certain to be
   observable. The estimate is about $0.35 and the worst case about $0.85. Confirm, or name
   another size.
2. **The model.** Should a later spec move `generate` to `claude-opus-5-6`? This spec keeps
   `claude-opus-4-8` (Decision 15).
3. **The output directory.** Is removing the command's own earlier files at write time
   (Decision 12) acceptable, or would you rather it refuse a directory that holds chapters? And
   should a run that saves no chapter leave the earlier book untouched, as planned, rather than
   mark it?
4. **A failed drift retry.** Decision 11 keeps the best draft and goes on. The alternative is
   to end the book there, keeping that draft.

## Verification plan

V2-V8 run on commit 6's tree, where the code is complete, and V9 runs on it after they pass.
Commit 7 adds the `ant` role, which V1, V2 and V10 check. Commit 8 changes only docs and the
doc-guard test, so V1 gates it and V2 is run again on it. The results are recorded by task 8
under a new heading, "Verification of the implementation".
- **V1.** Each commit's tree passes the CI-toolchain gate in a clean worktree, and shellcheck.
- **V2.** The tree passes `bin/test` in the arm64 builder image (`--pull never`).
- **V3.** `mypy src` passes with anthropic 2.19.0 and with 2.25.0.
- **V4.** The adapter transport tests for each V4 row of the failure table fail against
  46ee4df's adapter and pass after the change. Each failure's exception type and message are
  recorded and compared with the table. An error raised by the harness itself is a harness
  defect, not evidence.
- **V5.** Through the CLI against a local fake server, on both SDKs:
  - a third-beat HTTP 400 writes chapters 1-2 and `arc.md` marked incomplete, prints one line
    and exits 1, with one ERROR event;
  - a truncated outline writes nothing and exits 1;
  - a whitespace-only chapter 2 ends the same way as the HTTP 400.
- **V6.** Under `env -i`, with `--model-path /nonexistent`, in two runs: one with no
  credentials, and one with `ANTHROPIC_PROFILE=missing`. The first fails with "no Anthropic
  credentials" and the hint; the second with "Anthropic credentials could not be loaded:
  Config file not found ..." and the hint. At 46ee4df the first fails with `FileNotFoundError`
  from loading the projector, which shows the check now runs first. The second already failed
  before the projector there, with a `CredentialsError` traceback from building the client, so
  what changes for it is the one-line message and the hint.
- **V7.** The four mutants each fail at least one test.
- **V8.** With `cache_control` removed, beat 3's system block, header and chapter 1 block
  equal beat 2's. Beat 3's drift retry is byte-identical to its first attempt up to the
  instruction block. Each prose request with an earlier chapter carries exactly one
  message-level marker, on its last chapter block; the first prose request and the outline
  carry none.
- **V9** (live, on commit 6's tree, with the owner's approval at the time): one run as in
  Decision 3, passing on the criteria in "One live run confirms the hits". Record each call's
  request id, stop reason, duration and four usage fields.

  If a criterion fails, diagnose it in this order before writing the docs:
  1. Chapter 2's `cache_creation_input_tokens`: was the prefix under the minimum?
  2. The gap between chapter 2's and chapter 3's starts, from the log timestamps and durations:
     did the 5-minute lifetime lapse?
  3. V8's recorded bodies: is the structure right?

  A second live call, for example one passing `diagnostics={"previous_message_id": ...}` to get
  the server's `cache_miss_reason`, needs its own approval.
- **V10** (commit 7). `ansible-lint` passes on every playbook. The role is run in containers of
  the development base image (`dockette/vagrant:debian-12`, `--pull never`) as the `vagrant`
  user with sudo, under ansible-core 2.14 (the builder image's), 2.18 (the Vagrant host's) and
  2.19. In each it:
  - reports the install under `--check` without downloading, and changes nothing there once
    installed;
  - installs `ant` 2.24.0, root-owned and mode 0755, leaving no download directory;
  - changes nothing when run again;
  - replaces an older `ant`;
  - refuses another program at the install path, a launcher script or a directory;
  - fails on a wrong checksum, and on an architecture it pins no release for, installing
    nothing;
  - installs the amd64 release, checked against its pin and run under emulation.

## Verification of the implementation

The implementation was verified on the development VM (aarch64) on 2027-01-01, with the tox
environments from `uv.lock` and the CI toolchain (tox 4.71.1, tox-uv 1.40.1, uv 0.14.0, Python
3.11). Each commit was written test first on its parent's tree and snapshotted from the working
tree. Commits 1 to 6 were then reviewed adversarially from three angles (the adapter and the SDK,
the use case and the CLI, the tests), and each finding went to a separate refuter, who confirmed
it. Each fix went into the commit that introduced the problem, commits 2 to 8 were rebuilt, and
every step below was run again on the rebuilt trees. A second review then covered the fixes, the
`ant` role and the docs.

- **What the first review found.**
  - A regression against `main`: the SDK passes an error body's `error.type` and
    `error.message` through unchecked, so a gateway that sends a number, a list or an object
    there made the adapter raise `TypeError`, over HTTP and mid-stream, instead of a
    `GenerationError`. The adapter now uses each only when it is a string (commit 2).
  - Gaps that let a broken implementation pass, each shown by a mutant that survived:
    - the factory could drop its config or build the adapter on a client it never checked
      (commit 5);
    - the outline's stop reason could be checked after its JSON was parsed (commit 2);
    - the two `max_tokens` messages were tested with equal caps (commit 2);
    - a failed drift retry could keep the first draft instead of the best one, and a book with
      one accepted chapter could be discarded (commit 6);
    - the adapter or `generate` could log a failure that only the use case should (commits 2,
      5 and 6).

    Each now has a test, and each of those tests fails against its mutant.
  - `generate`'s cleanup matched names it never writes, such as `00_readme.md`, `007_x.md`,
    `01_Notes.md` and `01_notes.v2.md`. It now matches only its own (commit 6).
  - The arc table and the printed summary numbered chapters from 0, beside a status line and
    file names that number them from 1. Both now number from 1 (commit 6).
  - `tox -e generate` did not pass the workload identity federation variables, which the
    factory counts as a credential (commit 5).
  - Smaller test fixes: exact messages for the 429, 500 and 529 tests, a served model distinct
    from the requested one, a duration test that a constant cannot pass, a fresh credential
    error per test, a test name that claimed more than it checked, and a test of the word
    target (commits 2 and 4).
  - The SPEC itself: V6's claim about the baseline and the Observability section's "no event
    holds a prompt" were wrong. Both are corrected above.
- **Gate after every commit (V1).** Each commit, and `main` for comparison, was read into a
  clean worktree without `artifacts/` and `documents/`, as in CI. Each passed
  `shellcheck -x ./*.sh bin/*` and the full `tox` gate, with every static gate green, coverage at
  100.00% and 4 skipped:

  | Commit | Passed | | Commit | Passed |
  |---|---|---|---|---|
  | `main` | 4,064 | | 5 | 4,203 |
  | 1 | 4,073 | | 6 | 4,260 |
  | 2 | 4,152 | | 7 | 4,260 |
  | 3 | 4,169 | | 8 | 4,269 |
  | 4 | 4,178 | | | |

  Commit 1 needed no fix, so its tree and its gate are those of the first build.

- **CI's own script (V2).** Commit 6's tree, before the second review's two test changes, and
  commit 8's ran `./bin/test` (ansible-lint, shellcheck, `tox`) in the arm64 builder image from a
  clean clone, with `--pull never`. ansible-lint passed with 0 failures on 20 and 23 files, and
  `tox` passed 4,260 and 4,269 tests, with 4 skipped, at 100%. Commit 8's run came before this
  record was added, and no test reads it.
- **Both SDK versions (V3).** `mypy src` found no issues on the rebuilt code against anthropic
  2.25.0 and 2.19.0.
- **The failure table (V4).** On 46ee4df's adapter (the `src` of 174fca3 is identical), each of
  the twelve rows behaves as its "Today" column says. On commit 6's, ten end in a
  `GenerationError` with the recorded message, and the two that the SPEC accepts (a beat index
  of -1 from the model, which position numbering ignores, and an `outline_max_tokens` of
  21,334, which streaming allows) are accepted. This ran before the rebuild, which changed the
  adapter only where it reads an error field that is not a string. After it, three new tests
  fail against an adapter that parses the outline before checking its stop reason, and no
  other test does.
- **Through the CLI (V5).** Against a local fake server, on both SDKs, the rebuilt commit 6
  passes all three scenarios:
  - a third-chapter HTTP 400 saves chapters 1 and 2 and `arc.md` marked incomplete;
  - a truncated outline writes nothing;
  - a whitespace-only chapter 2 ends like the HTTP 400.

  Each exits 1 with no traceback and logs one ERROR event. The CLI writes one line to stderr.
  Hugging Face's own progress lines reach stderr too. The stop line names the failing chapter
  twice ("stopped at chapter 3 of 3: chapter 3 failed: HTTP 400 …"), as the SPEC's two formats
  combine. 174fca3 fails every scenario with a traceback.
- **Credentials (V6).** On both SDKs, the rebuilt code stops with the one-line "no Anthropic
  credentials" and "Anthropic credentials could not be loaded: Config file not found …"
  messages and the hint, before the codebook or the projector is opened. At 174fca3, the run
  without credentials fails with `FileNotFoundError` from loading the projector. The run with
  the missing profile fails with a `CredentialsError` traceback when the client is built.
- **Mutants (V7).** The four mutants, with the cap mutant in two forms, each fail 1 to 3 of the
  rebuilt adapter tests on both SDKs, and the unmutated tests pass (130).
- **Cache layout (V8).** V5's recorded request bodies, identical byte for byte between the two
  SDKs, have the layout the criteria describe. V5 runs with a retry budget of 0, so it sends
  no drift retry. The retry clause is held by
  `test_should_repeat_the_first_attempt_up_to_the_instruction_when_a_chapter_is_rewritten`,
  which compares the two requests as the real SDK serialises them.
- **The live check (V9).** Run once on 2027-01-01 with the owner's approval and their
  `ant auth login` profile, through `tox -e generate` (SDK 2.25.0), on a tree whose `src` and
  `tox.ini` equal commits 6, 7 and 8: 3 chapters of 800 words, retry budget 0, both caps 8,000,
  `claude-opus-4-8` at `high`. It exited 0 after 122 s with 0 retries, 0 flags and no WARNING or
  ERROR event. Every call stopped with `end_turn`:

  | call | request id | seconds | uncached | cache writes | cache reads | output |
  |---|---|---|---|---|---|---|
  | outline | `req_011Cib2V2VMSXD5r4MTu6a92` | 22.4 | 586 | 0 | 0 | 1,090 |
  | chapter 1 | `req_011Cib2WgHiua9iCfu5e6XH7` | 27.8 | 403 | 1,121 | 0 | 1,400 |
  | chapter 2 | `req_011Cib2YwM9ME1G1LCDhdSug` | 30.0 | 380 | 1,431 | 1,121 | 1,488 |
  | chapter 3 | `req_011Cib2bBRnUUfuJdCpYMUeL` | 34.6 | 391 | 1,497 | 2,552 | 1,672 |

  It passes every criterion in "One live run confirms the hits":
  - chapter 2's call wrote 1,431 tokens to the cache;
  - chapter 3's call read 2,552 = 1,121 + 1,431, the whole prefix through chapter 1;
  - chapter 3's call sent 391 tokens uncached;
  - `arc.md`'s line, "Tokens: 1760 uncached input + 4049 cache writes + 3673 cache reads =
    9482 input / 5650 output.", equals the sums of the four events.

  Each write is the block after the last hit: chapter 2's 1,431 is 31 more than chapter 1's
  1,400 output tokens, and chapter 3's 1,497 is 9 more than chapter 2's 1,488 (INFERRED: the
  title line and the header, with almost no thinking in the output).
  The bible, 1,121 tokens, cleared the 1,024 minimum by 97, so a terser outline would leave the
  first chapter's call uncached and move the bible's write to chapter 2's call. Chapter calls
  started 30.7 s and 30.4 s apart, far inside the 5-minute lifetime. At list prices the run cost
  about $0.18; output was 80% of it. A workflow's measurement agent reproduced every figure from
  the log, and a docs audit against the run, with a refuter, corrected "What is cached", "What is
  counted", the README's token note, the ROADMAP entry and this spec's accounting lines. The
  run's output stays in the scratchpad; nothing from it is committed.
- **The `ant` role (V10).** `ansible-lint` passed on every playbook (production profile, 23
  files). In `dockette/vagrant:debian-12` containers, as `vagrant` with sudo, under
  ansible-core 2.14.18, 2.18.20 and 2.19.15, the role:
  - under `--check`, reported "A real run would install ant 2.24.0 as /usr/local/bin/ant" as a
    change and downloaded nothing, and reported no change once `ant` was installed;
  - installed `ant` 2.24.0 as root, mode 0755, with no download directory left behind;
  - changed nothing when run again;
  - replaced an `ant` that reported 2.23.0;
  - stopped at an Apache Ant launcher script and at a directory in its place ("… is another
    program, not the Anthropic CLI, so nothing was installed"), leaving each as it was;
  - stopped on a wrong checksum with the SHA-256 it found, and on an architecture it pins no
    release for, installing nothing;
  - installed the amd64 release when the architecture map was overridden, an x86-64 program
    that reported the pinned version under emulation.
- **The second review** covered the fixes, the role and the docs, with a refuter for each
  finding. It confirmed all twelve, and each was fixed in the commit it belongs to:
  - The role aborted under `ansible-playbook --check`, because `tempfile` does nothing in check
    mode and the download then had no directory. It now reports the install instead (commit 7).
  - Decision 18 said the role differs from the official installer in two ways. It also
    overwrote another program named `ant`, which the installer refuses to do, and its message
    said the release has no build for 32-bit machines, which it has. The role now refuses
    another program, and the message and Decision 18 say what the role pins (commit 7).
  - The README said only `tox -e generate` passes the Anthropic credentials, though an
    `ant auth login` profile reaches `generate` through `tox -e cli`. The docs and the roadmap
    said every call is logged and counted, though a call that raises is neither. The retry
    paragraph left out the SDK's one 401 retry with a fresh token. The roadmap said a chapter
    reads the book so far from the cache, though the latest chapter is a cache write. The beat
    count check's failure has no request id. The doc guard missed spec 024's own word order,
    "only pay for the delta". All are corrected (commit 8).
  - The best-draft test could not tell the least drifting draft from the latest, and the
    removal fixture held no slug with `__` or of 60 characters. Both now fail against the
    mutants that survived them (commit 6).
  - The PLAN named the removal event's field `removed`. It is `removed_files` (commit 8).
  - `CLAUDE.md`'s secrets line left out workload identity federation, a gateway key in
    `ANTHROPIC_CUSTOM_HEADERS`, and the other secrets tox passes. The owner approved a fuller
    line (Decision 17, commit 8).
- **Departures from the PLAN.**
  - The PLAN's `_prose_messages` is `_prose_blocks`, because it returns the user message's
    content blocks.
  - A drift retry that fails counts in `total_retries`. It was sent and billed.
  - Commit 7 installs `ant` in the development environment (Decision 18, the owner's request),
    and the docs moved to commit 8.
