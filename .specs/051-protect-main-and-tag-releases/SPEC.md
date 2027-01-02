# Feature: Protect main with the PR gate, and tag releases

## Overview

Every pull request to `main` runs the PR Gate (spec 031): ansible-lint, shellcheck and the full
`tox` gate at 100% coverage. Nothing makes a merge wait for it, and nothing stops a commit from
reaching `main` without a pull request. The project has never had a release: there are no git
tags and no GitHub releases, so every build carries a placeholder version such as
`0.0.post1.dev1+g64ab3544e`. This is review fix #9, "protect main with the PR gate, and tag
releases", the last of the nine.

A four-agent investigation and a critic read the repository and its GitHub settings (read-only)
and the platform documentation, and ran setuptools_scm against scratch clones. Nothing on GitHub
was changed. They found the following; the details are under "Evidence from the investigation":

- **Main is open.** `main` has no branch protection, no ruleset and no active rule. Since
  2026-10-01, 9 commits reached `main` without a pull request. 4 pull requests were merged
  without a green gate: #9 with its only gate run failed, and #19, #23 and #38 while the gate was
  still running.
- **The documented protection names a check that does not exist.** `CONTRIBUTING.rst:144-146`
  tells maintainers to require a check named `pr-gate`. The gate's check is `gate`, from the
  GitHub Actions app (id 15368). It also says the setting "cannot be committed as a file", but a
  ruleset is a JSON document that the REST API accepts.
- **A tag publishes nothing.** No workflow runs on a tag push. Every checkout is shallow and
  fetches no tags, so a tag would not even change the version of `main`'s builds.
- **`latest` and version tags move.** Every push to `main` moves the service image's `latest`.
  The weekly scheduled build re-pushes the same version tags with new digests (shown for
  c05b7b6). A release's images would therefore be silently replaced.
- **Only one architecture's image is tested before it is pushed.** The test step runs in the
  amd64 build leg only. The arm64 leg pushes its image without waiting for that step, or even if
  it fails, because `fail-fast` is off.
- **The release process is fiction.** `CONTRIBUTING.rst:148-169` says to push a tag to an
  `upstream` remote that does not exist, and to publish to PyPI, which the project does not do
  (`docs/security/audit-suppressions.md:54-55`).
- **Tokens are broader than needed.** The repository gives `GITHUB_TOKEN` write access by
  default and lets Actions approve pull requests. The service, builder and development workflows
  declare no permissions. Only one step in any workflow has a time limit.

The owner decided the four behavioural questions on 2027-01-01 (Decisions 1-4):

- `main` changes only through a pull request whose `gate` passed on the branch brought up to
  date, with no bypass.
- The first release is `v0.1.0`.
- A release tag publishes versioned service images and a GitHub release, not PyPI.
- `latest` means the newest release. `main`'s builds publish their development version and a
  moving `main` tag. Scheduled runs and manual runs never publish, and re-runs never push an
  image.

The rest of this spec follows from those decisions:

- the GitHub settings, kept as code, with a script that applies and checks them;
- a tag ruleset;
- a test job that every image push waits for;
- one tested script that decides what a run publishes;
- least-privilege workflows with time limits;
- a version that the API and source archives can report;
- corrected docs.

## Prerequisite

PR #46 (spec 050) merged on 2027-01-01 as 64ab354. This branch starts from it. No pull request is
open. Applying the settings and pushing the first tags are outward actions on GitHub; each needs
the owner's approval at the time (Decision 18).

## User Stories

- As the maintainer, I want GitHub to refuse a merge whose gate is red, stale or still running,
  and to refuse a direct push to `main`. Then `main`'s head only ever moves to a tree that the
  gate passed on a branch up to date with `main`.
- As the maintainer, I want the protection kept in the repository and tested against the gate's
  real check name. Then the committed ruleset cannot drift from the gate workflow, and a rename
  has a written procedure.
- As a user of the service image, I want:
  - `latest` to be the newest release;
  - CI never to push a release's version tags twice;
  - every image, of both architectures, to be pushed only after the tests passed.
- As the maintainer, I want an annotated tag on a `main` commit to produce the versioned images
  and a GitHub release with its wheel and sdist. Releasing is then one step, and it refuses a
  commit that is not on `main`'s first-parent line. I also want a tag run that fails for any
  reason to publish nothing more on a re-run, so each version is published by exactly one run.
- As a reader of the API, the wheel or a source archive, I want them to report the release
  version, so what I run can be traced to a tag.

## Acceptance Criteria

### Main changes only through a green gate (Decisions 1 and 7)

- [ ] **A ruleset protects the default branch.** `.github/settings/ruleset-main.json` holds a
  repository ruleset named `main: PR gate`, with `target: branch`, `enforcement: active`,
  `bypass_actors: []`, and `conditions.ref_name` set to `include: ["~DEFAULT_BRANCH"]` and
  `exclude: []`. Its rules:
  - `deletion` and `non_fast_forward`;
  - `pull_request`, with all five parameters the REST schema requires:
    - `required_approving_review_count: 0`;
    - `dismiss_stale_reviews_on_push: false`;
    - `require_code_owner_review: false`;
    - `require_last_push_approval: false`;
    - `required_review_thread_resolution: false`.

    It also sets `allowed_merge_methods: ["merge", "squash"]` (Decision 7).
    Zero approvals is deliberate: the sole maintainer cannot approve their own pull request;
  - `required_status_checks`, with `strict_required_status_checks_policy: true`,
    `do_not_enforce_on_create: false`, and exactly one check,
    `{"context": "gate", "integration_id": 15368}`.
- [ ] **Nobody bypasses it.** The break-glass path is written in `CONTRIBUTING.rst`: an
  organization admin sets the ruleset's enforcement to `disabled`, makes the fix, sets it back to
  `active`, and runs `bin/github-settings check`.
- [ ] **No rule the project cannot meet.** The ruleset has none of these rules:
  - linear history, because merge commits stay allowed;
  - signed commits, because commits are unsigned;
  - merge queue, because the gate has no `merge_group` trigger.
- [ ] **The required check matches the gate.** A test reads `.github/workflows/pr-gate.yml` and
  the ruleset, and fails unless all of these hold:
  - the ruleset's required contexts equal the gate workflow's job ids, which are `["gate"]`;
  - the `gate` job has no `name:` and no `strategy` (either would change the reported check
    name);
  - the `gate` job has no `if:` and no `continue-on-error`, and neither have its ansible-lint,
    shellcheck and tox steps. A skipped job reports success and would satisfy the check
    without running;
  - the `pull_request` trigger targets `main`, has no `paths`, `paths-ignore` or
    `branches-ignore` filter, and has either no `types` or types that include `opened`,
    `synchronize` and `reopened`;
  - the ruleset pins `integration_id` 15368.
- [ ] **Every rule carries its required parameters.** A test checks that each rule in both
  ruleset files carries the parameters the REST schema requires for its type. The test keeps
  the list of required parameters per rule type in a table of its own, so a dropped key fails
  the test instead of reaching the API.
- [ ] **A rename has a procedure.** `CONTRIBUTING.rst` gives the order for renaming the gate:
  disable the ruleset, merge the rename, run `bin/github-settings apply` (which re-activates it
  with the new context), then update the other open pull requests.

### The settings live in the repository (Decision 5)

- [ ] **Three settings files.** `.github/settings/` holds:
  - `ruleset-main.json`;
  - `ruleset-tags.json`;
  - `actions-workflow-permissions.json`, containing
    `{"default_workflow_permissions": "read", "can_approve_pull_request_reviews": false}`.

  A test pins the workflow permissions file's values, so an edit to `write` fails the gate
  instead of widening the token on the next `apply`.
- [ ] **`bin/github-settings apply [--repo OWNER/NAME]`** applies them with `gh api`, where
  `$repo` is `OWNER/NAME`:
  - for each `ruleset-*.json`, it lists `repos/$repo/rulesets`, then updates the ruleset with the
    same `name` (`PUT repos/$repo/rulesets/<id>`) or creates it (`POST repos/$repo/rulesets`);
  - `PUT repos/$repo/actions/permissions/workflow` with the permissions file.

  Without `--repo`, it takes the repository from `gh repo view --json nameWithOwner`. Running it
  twice changes nothing the second time. It stops at the first failed call and exits non-zero.
- [ ] **`bin/github-settings check [--repo OWNER/NAME]`** makes only `GET` calls, and exits 0
  when the repository matches. It reports drift, printing one line per difference and exiting 1,
  when:
  - a committed ruleset is missing;
  - a committed ruleset's `name`, `target`, `enforcement`, `conditions`, `bypass_actors` or
    rules differ from the file;
  - an active ruleset that is not committed targets branches or tags, whether it belongs to
    the repository or to the organization;
  - the workflow permissions differ from the file.

  The comparison works as follows:
  - it is a recursive subset: keys the API adds, at any depth, are ignored;
  - rules are matched by `type`, required checks by `context`, and other lists of scalars as
    sets;
  - `actor_id` is ignored for `OrganizationAdmin`, as the API ignores it.

  JSON is parsed with `python3 -I`, as in `bin/smoke-service`, because the builder image has no
  `jq`.
- [ ] **Tests drive the script through a recording `gh`, isolated from the real one.** Every
  such test runs isolated from the real `gh`:
  - `GH_CONFIG_DIR` points at an empty directory;
  - the `GH_TOKEN`, `GITHUB_TOKEN`, `GH_ENTERPRISE_TOKEN`, `GH_HOST` and `GH_REPO` variables are
    removed;
  - it runs in `tmp_path`, always with `--repo example/settings-under-test`, except for one test
    that answers `repo view` from the stub.

  A real `gh` reached by mistake therefore fails with "not logged in" before any network call,
  and every test that reaches a `gh` call also checks that the stub recorded it. The tests
  pin:
  - create when the name is absent, and update by id when it is present;
  - the permissions call;
  - the stop on the first failure;
  - `check`'s read-only calls;
  - its exit status for a match and for each kind of drift, including nested keys the API adds
    and an extra active ruleset.
- [ ] **Applying is the owner's step.** The script needs an admin's `gh` login. The owner runs
  it after the merge and after any merged change under `.github/settings/`, never CI
  (Decision 18). `CONTRIBUTING.rst` says so.

### Release tags are protected (Decision 6)

- [ ] **A tag ruleset.** `.github/settings/ruleset-tags.json` holds a ruleset named
  `tags: admins only`, with `target: tag`, `enforcement: active`, and `conditions.ref_name` set to
  `include: ["~ALL"]` and `exclude: []`. Its rules are:
  - `creation`;
  - `update`, with no parameters. GitHub stores a tag ruleset's `update` rule without
    `update_allows_fetch_and_merge`, which only branch syncs use, so a committed value would
    only make `check` report a difference (found at rollout step 3);
  - `deletion`;
  - `non_fast_forward`.

  It has one bypass actor, `{"actor_id": 1, "actor_type": "OrganizationAdmin", "bypass_mode":
  "always"}`, as GitHub's own recipes write it. Only an organization admin can create, move or
  delete a tag; `GITHUB_TOKEN` and other integrations cannot.
- [ ] **No required check on tags.** `main`'s merge commits never carry `gate` (it runs on
  `pull_request` only), so requiring it would refuse every release tag. The release build runs
  the tests itself, before any image is built.
- [ ] **A pushed release tag is never moved, deleted or re-pushed.** `CONTRIBUTING.rst` says so.
  - A tag whose run failed is abandoned, unless only its `release` job failed: a re-run pushes
    no image (row 2 below), even when it turns green.
  - The next number (`v0.1.0-rc.2`, or `v0.1.1`) is tagged instead: on the same commit when the
    cause was transient, such as a flaky test or a registry limit, and after a fixing pull
    request otherwise.
  - Each tag's run must finish before the next tag is pushed, and a `main` commit's run must
    finish before that commit is tagged, because each build leg reads the tag list when it checks
    out. A failed `release` job is re-run before the next tag is pushed, because the re-run keeps
    its first attempt's `--latest` choice.
  - Any tag that is not an annotated `vX.Y.Z` or `vX.Y.Z-rc.N` is deleted at once, because
    setuptools_scm would otherwise take its digits as the version of every later `main` build.

  The ruleset cannot enforce these rules against the admin; the docs and the channel rules
  below make them the only path.

### Every image push waits for the tests (Decision 8)

- [ ] **A `test` job.** `service.yml` gains a `test` job on `ubuntu-latest` with these steps:
  1. checkout;
  2. for tags, the first-parent check below;
  3. the same disk clean-up the build job runs;
  4. Docker login;
  5. `./test.sh`;
  6. the pytest report upload.

  The `build` matrix `needs: test`, so neither architecture builds or pushes until the tests
  pass. The `Test` step and its amd64-only condition leave the `build` job. The OpenAPI
  stage and upload steps, which copy a file that only the tests write, are removed along with
  the disabled jobs that were their only readers (Decision 13).
- [ ] **A tag build checks its commit is on `main`'s first-parent line.** On a tag ref, straight
  after checkout and before any secret is used, the `test` job fails unless the tagged commit
  (`git rev-parse "$GITHUB_SHA^{commit}"`) is in `git rev-list --first-parent origin/main`. The
  check is written `| grep -Fx "$commit" >/dev/null`, not `grep -q`: under the `pipefail` that
  GitHub sets for `shell: bash`, an early exit from `grep -q` kills `rev-list` with SIGPIPE, and
  that failed 100 of 100 times for a commit near `main`'s head.
  - Together with Decision 7, every first-parent commit of `main` since the ruleset is a tree
    the gate passed, except a break-glass commit.
  - Commits from before this spec cannot publish, because their workflow has no tag trigger.
  - The tag ruleset stops anyone but the owner from tagging. This check stops the owner from
    tagging an unmerged commit, or a commit inside a merged branch, by mistake.

### A tag publishes a release (Decisions 3, 9 and 10)

- [ ] **The service workflow runs on release tags.** `.github/workflows/service.yml` adds
  `push: tags: ["v*"]` beside `branches: [main]`. Tags are pushed one at a time: GitHub creates
  no events when more than three tags are pushed at once.
- [ ] **Release tags have one format.** A release tag is an annotated `vMAJOR.MINOR.PATCH`, and
  a pre-release is an annotated `vMAJOR.MINOR.PATCH-rc.N`, with no leading zeros and `N >= 1`.
  setuptools_scm turns them into `MAJOR.MINOR.PATCH` and `MAJOR.MINOR.PATCHrcN`. VERIFIED:
  `v0.1.0` gives `0.1.0` and `v0.1.0-rc.1` gives `0.1.0rc1`.
- [ ] **One script decides what a run publishes.** The build job runs
  `git for-each-ref --format='%(refname:short) %(objecttype)' 'refs/tags/v*' | bin/release-channel
  EVENT REF ATTEMPT VERSION`.
  - **Input.** The script reads all of stdin, the repository's `v*` tags and their object
    types, before it decides anything. A producer in a `pipefail` pipe therefore never meets a
    closed pipe.
  - **Existing tags.** They are only the stdin lines that match the release format and have
    the object type `tag`. A stray malformed or lightweight tag therefore never counts as an
    existing release.
  - **Output.** It prints `CHANNEL=<main|release|prerelease|none>` and
    `MOVING_TAG=<main|latest|>` on stdout, for `$GITHUB_OUTPUT`, and its reason on stderr.

  It decides in this order:

  | # | Condition | Result |
  |---|---|---|
  | 1 | the event is not `push` (`schedule`, `workflow_dispatch`) | `none` |
  | 2 | `ATTEMPT` is not `1` (any re-run) | `none` |
  | 3 | `refs/heads/main`, and `VERSION` contains `.dev` | `main`, moving `main` |
  | 4 | `refs/heads/main`, and `VERSION` is exact (the tag build owns it) | `none` |
  | 5 | any other branch | `none` |
  | 6 | a tag that does not match the format | exit 1 |
  | 7 | a `VERSION` that is not the tag's (`vX.Y.Z-rc.N` gives `X.Y.ZrcN`) | exit 1 |
  | 8 | the pushed tag is not on stdin with object type `tag` (lightweight, or absent) | exit 1 |
  | 9 | `vX.Y.Z-rc.N` when `vX.Y.Z` already exists | exit 1 |
  | 10 | `vX.Y.Z-rc.N` | `prerelease`, no moving tag |
  | 11 | `vX.Y.Z`, not below any existing `vA.B.C` | `release`, moving `latest` |
  | 12 | `vX.Y.Z`, below an existing `vA.B.C` | `release`, no moving tag |

  Tests cover:
  - every row, driven from a test table;
  - a stray malformed or lightweight tag that is higher than the pushed one;
  - rows 1-5 with a very large stdin under `bash -o pipefail`;
  - a Hypothesis property that every valid tag's own version is accepted and no other version
    is.
- [ ] **What each channel publishes.** Every image push waits for the `test` job.

  | Channel | Images pushed | Manifest lists | GitHub release | `latest` moves? |
  |---|---|---|---|---|
  | `release` | `X.Y.Z-amd64` and `X.Y.Z-arm64` | `X.Y.Z`, then `latest` if it is the moving tag | a release | when it is the moving tag |
  | `prerelease` | `X.Y.ZrcN-amd64` and `-arm64` | `X.Y.ZrcN` | a pre-release | no |
  | `main` | the development version's `-amd64` and `-arm64` | that version, then a moving `main` list | none | no |
  | `none` | none | none | none | no |

  A `none` run still tests, builds and smoke-tests both images. Every condition that publishes
  names the channels it publishes for, so a missing or empty output publishes nothing. In the
  build job, the channel decision, the smoke test and the `dist` upload all come before
  `image-push`, so a failure after an image push is as unlikely as the job order can make it.
- [ ] **Image and manifest jobs never run on a re-run.** Re-runs never push an image or a
  manifest list. `image-push` uses the channel its own attempt computed. The manifest job runs
  only when `github.run_attempt == 1`, because a re-run of a single job would otherwise reuse
  attempt 1's outputs. Only a failed `release` job is re-run, with "Re-run failed jobs".
- [ ] **The GitHub release.** After the manifest lists, the `release` job runs:

  ```
  gh release create "$GITHUB_REF_NAME" --repo "$GITHUB_REPOSITORY" --verify-tag \
    --generate-notes --title "$GITHUB_REF_NAME"
  ```

  It adds `--prerelease` for a pre-release, and otherwise `--latest=true` or `--latest=false`,
  so that GitHub's "Latest" matches the Docker `latest`. The assets are:
  - the wheel and the sdist that the amd64 build leg produced;
  - uploaded as the `dist` artifact with `if-no-files-found: error`;
  - downloaded with `path: dist`;
  - attached as `dist/*.whl dist/*.tar.gz`.

  `--verify-tag` refuses to create a tag. `GH_TOKEN` comes from `github.token`. It is the only
  job with `contents: write`. Its condition reads the build job's channel, so a failed `release`
  job can be recovered with "Re-run failed jobs", which pushes no image.
- [ ] **The service image is the release artifact.** The wheel and sdist are attached for
  provenance. Their metadata carries the project's unpinned requirements, not the locked closure,
  so a reproducible install is the source plus `uv sync --locked`. The README says so.
- [ ] **`create-latest.sh` takes the moving tag.** `./create-latest.sh IMAGE` keeps building
  `latest` from `:amd64` and `:arm64`, for the builder and development images.
  `./create-latest.sh IMAGE VERSION [MOVING_TAG]` publishes the `VERSION` manifest list, and
  then, if given, `MOVING_TAG` over the same two architecture tags. If the `VERSION` push fails,
  the moving tag is left untouched, as today for `latest`.
- [ ] **The manifest job is renamed.** `service-latest` becomes `service-manifests`, since it no
  longer always moves `latest`.

### Main builds publish development versions (Decision 4)

- [ ] **Full history.** The `test` and `build` jobs' checkouts set `fetch-depth: 0`. A `main`
  build after `v0.1.0` is then `0.1.0.post1.devN+g<sha>` (image tag `0.1.0.post1.devN.g<sha>`),
  which sorts after the release, instead of `0.0.post1.dev1+g<sha>`.
- [ ] **Scheduled runs, manual runs and re-runs cannot replace a pending push run.** The
  concurrency group becomes
  `build-service-${{ github.ref }}-${{ github.event_name }}-${{ github.run_attempt }}`. Runs that
  publish nothing then queue apart from first-attempt push runs. A pending `main` push run is
  still replaced by a newer push to `main`, whose newer commit is then the one published.
- [ ] **Consequences, stated in the README and `CONTRIBUTING.rst`.**
  - CI never pushes a release's version tags twice: re-runs push no image, and a failed tag is
    abandoned for the next number, not re-pushed. A re-run of a failed tag run can turn green
    and still publish nothing.
  - Docker Hub tags stay mutable to anyone holding the Docker token (Out of Scope).
  - A base-image or dependency fix reaches users in a new patch release.
  - A `main` build whose publishing failed is not repaired by a re-run. `main` stays on the
    previous build until the next merge.

### Every workflow has least privilege and a time limit (Decision 11)

- [ ] **Explicit permissions.** `service.yml`, `builder.yml` and `development.yml` declare
  `permissions: contents: read` at the top, as `pr-gate.yml` does. Only the service workflow's
  `release` job raises it, to `contents: write`.
- [ ] **Time limits.** Every job in every workflow has `timeout-minutes`, at least three times
  its longest recent run:

  | Workflow | Job | Minutes |
  |---|---|---|
  | PR gate | `gate` | 20 |
  | service | `test` | 30 |
  | service | `build` | 45 |
  | service | `service-manifests` | 10 |
  | service | `release` | 10 |
  | builder and development | `matrix` | 30 |
  | builder and development | `latest` | 10 |
- [ ] **A test enforces both.** It fails for:
  - a workflow without top-level permissions;
  - a job without `timeout-minutes`;
  - any job other than the service `release` job that asks for a write permission.
- [ ] **The repository defaults follow.** `bin/github-settings apply` sets the default
  `GITHUB_TOKEN` to read, and stops Actions from approving pull requests.

### Builder and development images publish only from main (Decision 12)

- [ ] **A ref guard.** In `builder.yml` and `development.yml`, the `docker-push` step and the
  `latest` job run only when `github.ref == 'refs/heads/main'`. A manual run from another ref
  builds without publishing. Their weekly schedule keeps publishing: they are rolling toolchain
  images, and the service build runs in `builder:latest`.
- [ ] **The guard binds only refs that carry it.** Four merged branches on `origin` predate it
  today:
  - `050-harden-anthropic-adapter`;
  - `enable-remote-control-by-default`;
  - `write-docker-apt-source-on-one-line`;
  - `dependabot/uv/python-dependencies-08d0cc05f6`.

  If dispatched, their workflows would still publish builder and development `:latest`. The
  rollout deletes every remote branch other than `main` that exists when the settings are
  applied, listed with `GET branches` at that time (Decision 18).

### The disabled image jobs go (Decision 13)

- [ ] **Nothing dead to police.** Today the disabled jobs would either fail the time-limit policy
  or need an exemption, and actionlint flags their constant `if: false`. This removes:
  - `service.yml`'s four `if: false` jobs (`mock-matrix`, `mock`, `documentation-matrix`,
    `documentation`);
  - `build-using-version.sh`;
  - `bin/create-image-using-version`;
  - `infrastructure/packer/mock.pkr.hcl` and `documentation.pkr.hcl`;
  - the build job's OpenAPI stage and upload steps, whose `openapi` artifact only those jobs
    downloaded.

  Nothing else references them. The same commit quotes `"$GITHUB_OUTPUT"` in the build step,
  which leaves actionlint with no error from that commit on.

### The gate cannot cancel itself across forks (Decision 14)

- [ ] **Concurrency per pull request.** `pr-gate.yml`'s concurrency group becomes
  `pr-gate-${{ github.event.pull_request.number }}`. All five fork pull requests so far came from
  a branch named `main`. Keying on `head_ref` let two forks cancel each other's required check.

### Versions reach the API and source archives (Decisions 15 and 16)

- [ ] **The API reports the package version.** `APPLICATION_VERSION` in
  `interface/api/main.py` is `colors_of_meaning.__version__`, not the hard-coded `"1.0.0"`.
  - The test at `test_main_app.py:335` compares `app.version` with
    `importlib.metadata.version("colors-of-meaning")`. It therefore catches both a hard-coded
    version and a fallback to `"unknown"`.
  - The OpenAPI snapshot holds only paths and schemas, so it does not change.
- [ ] **Every image proves its version before it is pushed.** `bin/smoke-service IMAGE
  [VERSION]` also reads `/openapi.json` inside the container. It fails unless `info.version`,
  with `+` written as `.` as in the image tag, equals `VERSION`. The build job passes its
  version, so a release image that reports anything but `0.1.0` is never pushed.
- [ ] **Source archives carry the version.**
  - `.git_archival.txt` holds setuptools_scm's documented stable template:
    - `node: $Format:%H$`;
    - `node-date: $Format:%cI$`;
    - `describe-name: $Format:%(describe:tags=true,match=*[0-9]*)$`.

    It has no `ref-names` line, which the docs warn makes archives unstable.
  - `.gitattributes` marks the file `export-subst`.
  - `MANIFEST.in` excludes both files from the sdist, as setuptools_scm's docs advise, so a
    normal build neither ships nor warns about an unexpanded template.
  - A `git archive` of a tagged commit then builds with the version of the newest annotated tag
    on that commit. Once `v0.1.0` shares the rc's commit, the rc's archive also builds as
    `0.1.0`, the same as a checkout would. A test checks all three files.

### Docs tell the truth

- [ ] **`CONTRIBUTING.rst`:**
  - names the required check `gate`;
  - says the rulesets are in `.github/settings/`, applied with `bin/github-settings apply` and
    checked with `bin/github-settings check`;
  - gives the break-glass path and the gate-rename order.
- [ ] **`CONTRIBUTING.rst`'s release process becomes:**
  1. `git fetch origin`;
  2. `git tag -a vX.Y.Z -m vX.Y.Z origin/main` (or `vX.Y.Z-rc.N`);
  3. `git push origin vX.Y.Z`, one tag at a time;
  4. let the service workflow publish.

  It also says:
  - a pushed release tag is never moved, deleted or re-pushed; a tag whose run failed is
    abandoned for the next number; each tag's run finishes before the next tag is pushed; a
    tag that is not a release tag is deleted at once;
  - "Re-run failed jobs" is for the `release` job only;
  - delete a leftover draft release after a cancelled `release` job;
  - if a release's generated notes miss its pull requests, replace them with
    `gh release edit --notes-file`;
  - the project is not published to PyPI.

  It drops `upstream`, `tox -e clean`, `tox -e build` and `tox -e publish -- --repository pypi`.
  Guard tests check both sides:
  - it must contain ``` ``gate`` ```, `bin/github-settings apply`, `bin/github-settings check`
    and `disabled`;
  - it must not contain the literal ``` ``pr-gate`` ```, `git push upstream` or
    `--repository pypi`.
- [ ] **`CHANGELOG.rst`** says release notes are the GitHub releases, generated from the merged
  pull requests. It drops the stub "Version 0.1 / Initial project structure" entry, and a guard
  test keeps that phrase out.
- [ ] **`README.MD`'s image paragraph** says what each channel publishes and the consequences
  above, and that the image is the release artifact. It keeps `/health/live` and
  `./bin/smoke-service`. It changes in the same commit as the workflow, so no gated commit
  describes the old behaviour. A guard test pins "`latest`" to releases.
- [ ] **The guard tests follow.** `test_docs_claims_consistency.py`:
  - stops pinning "`latest` from every `main` build" and pins the channel rules instead;
  - indexes workflow jobs strictly, so a renamed job fails a test instead of passing it
    vacuously.
- [ ] **`.specs/ROADMAP.md`** gains the `051` entry. Spec 031's text stays as the historical
  record (spec 040's convention).

### Gate

- [ ] `tox` passes with 100% coverage, and `./bin/test` (ansible-lint, shellcheck over
  `./*.sh bin/*`, `tox`) passes in the builder image.
- [ ] `actionlint` reports no error on the four workflows, from commit 2 on; commit 1 changes
  no workflow, and 64ab354 already has the errors that commit 2 removes. It runs as a
  verification step and is not added to the gate.

## Hexagonal Layer Impact

### Domain Layer (`src/colors_of_meaning/domain/`)

None.

### Application Layer (`src/colors_of_meaning/application/`)

None.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

None.

### Interface Layer (`src/colors_of_meaning/interface/`)

- `api/main.py`: `APPLICATION_VERSION` comes from `colors_of_meaning.__version__`.

### Shared Layer (`src/colors_of_meaning/shared/`)

None.

### Outside `src/`

- **New:** `.github/settings/` (three JSON files), `bin/github-settings`, `bin/release-channel`,
  `.git_archival.txt`, `.gitattributes`, `tests/colors_of_meaning/test_release_pipeline.py`.
- **Changed:** the four workflows, `create-latest.sh`, `bin/smoke-service`, `MANIFEST.in`,
  `pyproject.toml` (mutmut's
  `also_copy`), `CONTRIBUTING.rst`, `CHANGELOG.rst`, `README.MD`, `.specs/ROADMAP.md`,
  `test_docs_claims_consistency.py`, `test_main_app.py`.
- **Removed:** `build-using-version.sh`, `bin/create-image-using-version`,
  `infrastructure/packer/mock.pkr.hcl`, `infrastructure/packer/documentation.pkr.hcl`.

## API Contracts

The OpenAPI document's `info.version` becomes the package version: for example `0.1.0` in the
`v0.1.0` image, and `0.1.0.post1.dev3+g<sha>` in a development build. No path, schema or status
code changes. The committed snapshot holds paths and schemas only, so it is unchanged.

## CLI Impact

None. `tox -e build` and `tox -e publish` stay, but the release process no longer uses
`publish`.

## Dependency Injection

None.

## Observability

No application logging changes.
- `bin/release-channel` writes its decision and its reason to the run's log, for example
  "none: scheduled runs build and smoke-test only".
- `bin/github-settings check` prints each difference it finds.

## Evidence from the investigation

This was gathered on 2027-01-01 with read-only `gh api` calls, the workflow logs and scratch
clones, and then reviewed by four adversarial reviewers, each with a verifier.

- **Protection.** `GET branches/main/protection` answers 404 "Branch not protected", and
  `GET rulesets` and `GET rules/branches/main` answer `[]`, so no rule applies to `main`.
- **Who has access.** The authenticated account is the organization's only admin and the
  repository's only collaborator. The organization's default repository permission is `none`.
- **Merge history.** The owner merged all 33 merged pull requests: 30 by merge commit, 3 by
  rebase (#34, #36, #38), and none squashed. 11 were Dependabot's. A rebase merge puts every
  commit of the branch on `main`'s first-parent line; #38 added 15 that way, of which only the
  last was gated.
- **Merges without a green gate.**
  - #9 merged on 2026-12-13 with its only gate run (2026-08-13) failed;
  - #19, #23 and #38 merged while their gate was running.
- **Direct pushes.** 9 commits reached `main`'s first-parent history without a pull request
  since 2026-10-01, the latest 8e20cff on 2026-12-13, which edited `pr-gate.yml`.
  - At least 4 of them fixed drift that had turned the gate red: 709bb49, b37e223, 37298ad and
    59b5f19.
  - A pull request carrying such a fix turns itself green, because the gate runs the pull
    request's own lock and workflow. Protection therefore needs no bypass for drift.
- **The check.** PR #46's head and Dependabot PR #40's head each carry one check run, `gate`,
  from `github-actions` (app id 15368). No commit statuses are posted.
- **Tags.** No workflow has a `tags`, `release` or `create` trigger. The three build workflows
  filter `push` to `branches: [main]`, which GitHub documents as "won't run for events affecting
  the undefined Git ref".
- **Shallow checkouts.** No workflow sets `fetch-depth` or `fetch-tags`.
  - A depth-1 checkout of `main` gives `0.0.post1.dev1+g<sha>`, even with `v0.1.0` on its parent
    or on itself.
  - A full-history checkout gives `0.1.0.post1.devN+g<sha>` after the tag, and exactly `0.1.0`
    on it.
  - With `fetch-depth: 0`, the pinned `actions/checkout` fetches all branches (so `origin/main`
    exists) and all tags, and keeps annotated tags annotated.
- **setuptools_scm (10.3.4, measured):**

  | Tags | Version |
  |---|---|
  | `v0.1.0` | `0.1.0` |
  | one commit after `v0.1.0` | `0.1.0.post1.dev1+g<sha>` |
  | `v0.1.0-rc.1` | `0.1.0rc1` |
  | one commit after `v0.1.0-rc.1` | `0.1.0rc1.post1.dev1+g<sha>` |
  | annotated `v0.1.0-rc.1`, then annotated `v0.1.0`, on one commit | `0.1.0` |
  | annotated rc with a lightweight final | `0.1.0rc1` (the tag check fails, publishing nothing) |

  A modified tracked file adds `.d<date>`. A `git archive` extract without `.git_archival.txt`
  fails with "no version found".
- **Both build legs compute one version.** The last `main` run built `0.0.post1.dev1.g64ab3544e`
  on amd64 and on arm64, with no dirty-tree suffix. The test step does not modify tracked files.
- **Untested pushes.** `service.yml`'s `Test` step runs only in the amd64 leg (`:65-70`). The
  matrix has `fail-fast: false` (`:17-18`), and each leg pushes its own tag (`:112-117`).
- **Re-pushed versions.** For c05b7b6, the push run pushed `amd64` `sha256:84d889d3e9b7` and
  `arm64` `dba8e44842f0`. The scheduled run then re-pushed the same version tags as
  `6be84368fd5c` and `023e0991ee9b`, and re-created the version and `latest` manifest lists.
- **The OpenAPI artifact.** The build job's `stage-openapi` step copies `build/openapi.json`,
  which only a test writes (`test_main_app.py:319-327`). Its `openapi` artifact is downloaded
  only by the disabled jobs.
- **`pipefail` and early exits.** GitHub runs `shell: bash` as `bash --noprofile --norc -eo
  pipefail {0}`. In a clone of 64ab354, `git rev-list --first-parent origin/main | grep -Fxq
  <head>` exited 141 in 100 of 100 runs, and `grep -Fx <head> >/dev/null` passed 100 of 100.
  A reader that exits without draining a `for-each-ref` pipe failed 40 of 200 runs, and one that
  read stdin first passed 200 of 200.
- **Re-runs reuse outputs.** GitHub documents that jobs a re-run does not include "keep their
  outputs from the previous attempt". A re-run of the manifest job alone would therefore publish
  on attempt 1's channel unless it checks `run_attempt` itself. `github.run_attempt` is 2 in a
  re-run (run 49047099162).
- **Artifacts.** `actions/upload-artifact` roots an artifact at the search paths' common
  ancestor. A single artifact downloaded by name without `path` lands in `$GITHUB_WORKSPACE`.
  Downloading within the same run needs no extra permission.
- **Any ref publishes toolchain images.** `builder.yml` and `development.yml` push `:amd64`,
  `:arm64` and `:latest` with no ref guard, so a manual run from any branch or tag publishes
  `:latest`.
- **Tokens.** `GET actions/permissions/workflow` answers `default_workflow_permissions: write`
  and `can_approve_pull_request_reviews: true`. The only secrets are `DOCKER_USERNAME` and
  `DOCKER_TOKEN`. There is no PyPI secret and no environment.
- **Time limits.** The only `timeout-minutes` in any workflow is on the service smoke step (10).
  Recent runs, in minutes:

  | Workflow | Job | Minutes |
  |---|---|---|
  | PR gate | `gate` | 3.6-5.5 |
  | service | `build` amd64 | 8.3-12.0 |
  | service | `build` arm64 | 4.5-4.9 |
  | service | `service-latest` | under 0.3 |
  | builder | `matrix` | 3.3-4.3 |
  | development | `matrix` | 5.0-7.0 |
- **Fork concurrency.** All five fork pull requests (#1, #2, #3, #19, #23) used the head branch
  `main`, and the gate's concurrency group is keyed on `head_ref`.
- **The API version.** `main.py:51` hard-codes `"1.0.0"`, pinned by `test_main_app.py:335`.
  Nothing in `src` reads the package's own `__version__`.
- **Dead jobs.** `service.yml`'s `mock-matrix`, `mock`, `documentation-matrix` and
  `documentation` jobs are `if: false`. Only they use `build-using-version.sh`, which alone uses
  `bin/create-image-using-version`. actionlint reports their constant conditions, and an
  unquoted `>> $GITHUB_OUTPUT` in the build step (SC2086).
- **Docs.**
  - `CHANGELOG.rst` holds one stub entry ("Version 0.1 / Initial project structure") for a
    version that never existed.
  - `README.MD`'s image paragraph says `main` publishes `<version>` and `latest`.
  - The guard tests in `test_docs_claims_consistency.py` pin that behaviour.
- **Platform.**
  - Rulesets are available to public repositories of Free organizations, can target tags, and
    bind admins unless listed as bypass actors.
  - The REST schema requires all five `pull_request` parameters.
  - Strict mode offers "Update branch" on a pull request that is behind.
  - Dependabot "will stop rebasing a pull request once extra commits have been pushed to it",
    so `@dependabot rebase` is the way to update its pull requests.
  - A tag push runs the workflow file in the tagged commit, so the first release tag must sit on
    a commit that contains this spec's workflow.
  - `gh release create --verify-tag` aborts, instead of creating a tag, when the tag does not
    exist.
  - The generated notes' start tag is not documented. GitHub staff describe pre-releases as
    skipped when tags are semantic versions, but that is unverified here.

## Out of Scope (recorded follow-ups)

- **PyPI.** The owner chose images and a GitHub release. `tox -e publish` stays as a manual
  tool.
- **Immutable releases.** Worth enabling after the first release has worked, because a failed
  immutable release uses up its tag name for good.
- **Docker Hub immutable tags, and Docker credentials scoped to a GitHub environment** with
  deployment rules for `main` and `v*`. Both would bind the registry side. Whether the plan
  offers the first is unchecked, and the second would not stop manual or scheduled runs on
  `main` from holding the token.
- **Signing, attestations and an SBOM** for the images and the wheel, and a hash-pinned
  requirements file attached to the release.
- **Narrowing setuptools_scm's tag matching** (`tag.prefix = "v"`, `tag.strict`). Only the
  admin can create tags, `CONTRIBUTING.rst` gives the only two forms, and the feature's
  behaviour at the declared `setuptools_scm>=10.2.1` floor is unverified.
- **Backport releases.** Releases are cut only from `main`'s first-parent line, in increasing
  order. A lower version tagged later is published without moving `latest`.
- **A start tag for generated notes.** It will be added only if `v0.1.0`'s notes show that
  GitHub starts from the rc.
- **A merge queue.** It would need a `merge_group` trigger on the gate.
- **Required reviews and CODEOWNERS.** With one maintainer, they would block every merge.
- **The gate certifies itself.** A pull request runs its own `pr-gate.yml`, so a pull request
  that weakens the workflow produces its own green `gate`. No ruleset can tell; a human must
  read workflow changes in external pull requests.
- **Other small items:** `delete_branch_on_merge`, the unused `fastapi-health` and
  `torchmetrics` dependencies, and pinning the build backend (`setuptools_scm` resolves fresh on
  every build).

## Decisions

### Decision 1: a ruleset, a green gate on an up-to-date branch, and no bypass (owner)

The owner chose "PR + green gate, no bypass" over three alternatives: a loose status check, a
pull-request-only admin bypass, and a full admin bypass.

- **A ruleset, not classic branch protection.** Rulesets bind admins unless listed, can be kept
  as JSON, and cover tags too.
- **Strict mode** makes the merged tree the tested tree. The cost is a re-run of about 4 minutes
  after each merge while several pull requests are open. GitHub offers "Update branch" on a pull
  request that is behind, and `@dependabot rebase` keeps a Dependabot branch under Dependabot's
  control.

### Decision 2: the first release is `v0.1.0` (owner)

Semantic versioning's `0.y.z` says the interfaces may still change, which matches the project's
"Development Status :: 4 - Beta". Tags are annotated and sit on `main`'s first-parent line.

### Decision 3: a tag publishes versioned images and a GitHub release, not PyPI (owner)

No PyPI secret exists, and the docs say the project is not published there. The release job sits
in the service workflow, because a release or tag created with `GITHUB_TOKEN` triggers no other
workflow.

### Decision 4: `latest` is the newest release; `main` publishes development versions (owner)

The owner chose "latest = newest release" over keeping `latest` on every `main` build.
- A moving `main` tag gives the newest `main` build a stable name.
- Scheduled, manual and re-run builds publish nothing, so no version tag is ever pushed twice.
- The stated consequence: a failed `main` publish waits for the next merge.

### Decision 5: the settings are JSON in `.github/settings/`, applied by a script

GitHub does not read settings from a repository. Keeping the JSON beside a script that applies
and checks it does two things:
- it makes the protection reviewable in a pull request;
- it makes the protection testable against the gate's real check name, which is the failure
  that left `CONTRIBUTING.rst` naming `pr-gate`.

`allow_update_branch` is not set, because strict mode already offers the button. Terraform stays
aspirational, as `CLAUDE.md` records.

### Decision 6: only an organization admin can create, move or delete any tag

A tag ruleset over `~ALL`, with the admin bypass. It stops integrations and `GITHUB_TOKEN` from
creating or moving tags, which matters because a tag becomes the version. It cannot stop the
owner: `CONTRIBUTING.rst`'s rule and the first-parent check do that.

### Decision 7: merges are merge commits or squashes, not rebases (owner)

With strict mode, a merge commit's tree and a squash commit's tree both equal the pull request's
gated head. A rebase merge instead puts every intermediate commit on `main`'s first-parent line,
and the gate never saw those trees. Dropping rebase makes "every first-parent commit of `main`
since the ruleset is a gated tree" true, and the first-parent check then means "the release is a
gated tree". 3 of 33 merges used rebase.

### Decision 8: a test job gates every image push

Only the amd64 leg tested, and the arm64 leg pushed regardless. Moving the test into a job that
the matrix needs costs about 4 minutes of wall time, because the arm64 build no longer overlaps
the test. The cheaper alternative, testing in both legs, would double the test cost and still
let one leg push when the other's test failed.

### Decision 9: one tested script decides what a run publishes

Workflow `if:` expressions cannot be unit-tested, so `bin/release-channel` holds the whole rule,
and the workflow only compares its output.
- The script reads the tags from git on stdin instead of calling git or GitHub itself. That
  keeps it a pure function of its inputs.
- It fails a malformed tag, a lightweight tag, a version that does not match the tag, or an rc
  after its release. A mistake therefore stops the run instead of publishing a wrong version.

### Decision 10: re-runs never push an image; a failed release takes the next number

A re-run cannot know whether a newer build has moved `main` or `latest` since. The images it
would rebuild are new digests under an existing name, and whether an earlier attempt pushed
anything can be read only from the registry. Refusing every re-run keeps the rule simple and
makes "never pushed twice" true, at the price of abandoning a tag whose run failed for a
transient cause. Version numbers are cheap; a replaced image is not. "Re-run failed jobs" stays
available for the `release` job, which pushes no image.

### Decision 11: least privilege and time limits everywhere

The review's finding on permissions and timeouts still holds. `pr-gate.yml` already uploads
artifacts under `contents: read`, so read access is enough for every job but the release.

### Decision 12: builder and development images publish only from `main`

A release is built in `builder:latest`, and a manual run from an unmerged branch could otherwise
replace it.

### Decision 13: remove the disabled mock and documentation jobs (owner)

They are `if: false`, publish images nothing uses, and fail both the new time-limit policy and
actionlint. Keeping them would need an exemption that a later edit could slip through.

### Decision 14: the gate's concurrency is per pull request

When a sibling fork cancels a required check, the merge is blocked until someone re-runs it.

### Decision 15: the API reports the package version

A hard-coded `1.0.0` would contradict `v0.1.0`.

### Decision 16: source archives carry the version

GitHub attaches "Source code" archives to every release, and without `.git_archival.txt` they
do not build.

### Decision 17: small defaults

- `create-latest.sh` keeps its name and gains the moving tag.
- The moving tag for `main` builds is named `main`.
- `CHANGELOG.rst` points to the GitHub releases.
- One new test module, `test_release_pipeline.py`, holds:
  - the settings tests;
  - `bin/github-settings`;
  - `bin/release-channel`;
  - the workflow policy.

  The service workflow and `create-latest.sh` tests stay in `test_docs_claims_consistency.py`,
  edited in place.

### Decision 18: the rollout, each step approved by the owner at the time (rc rehearsal: owner)

1. **Before the merge:** record the service image's `latest` digest, so later steps can show it
   did not move.
2. **Merge** this spec's pull request with a merge commit. Its own gate must pass.
3. **Apply the settings:**
   - run `bin/github-settings apply`, then `bin/github-settings check`;
   - read `GET rules/branches/main` back;
   - list the remote branches with `GET branches`, and delete every one other than `main`,
     since they predate the ref guards.
4. **Check the merge's runs:**
   - Build Builder and Build Development succeeded;
   - the Build Service push run published the development version and `main`;
   - `latest`'s digest did not change.
5. **Prove the new builder:** run Build Service manually on `main` after Build Builder has
   finished. It tests and builds in the rebuilt `builder:latest`, and publishes nothing.
6. **Rehearse** (the owner chose to):
   - tag `origin/main`'s head with an annotated `v0.1.0-rc.1` and push that one tag;
   - wait for its run to finish, then check: the pre-release and its assets, the `0.1.0rc1`
     manifest list, the smoke step's version check in the run log, and that neither `latest`
     nor `main` moved.
7. **Release:** create an annotated `v0.1.0` after the rc, on the same commit, and push it. Do
   not do this across a Monday 10:00 UTC builder rebuild. Then check:
   - the release, its assets, and that its notes list the merged pull requests (otherwise use
     `gh release edit --notes-file`);
   - the `0.1.0` and `latest` manifest lists;
   - that the smoke step's log shows both images reporting `0.1.0`, so no image has to be
     pulled;
   - that the release's "Source code" archive builds as `0.1.0`.
8. **Afterwards:** check that the next "Dependabot Updates" run still opens or updates its pull
   requests under the read-only default token.

If step 6 or 7 fails, stop, and do not move, delete or re-push the tag.
- If only the `release` job failed, use "Re-run failed jobs".
- Otherwise the tag is abandoned: tag the next number on the same commit if the cause was
  transient, or after a fixing pull request if it was not.
- Do not use "Re-run all jobs" on a tag run. It publishes nothing.

Between the merge and `v0.1.0`, `latest` still points at the last `main` build from before this
spec. Steps 6 and 7 are meant to follow the merge in one session, to keep
that window short.

## Open Questions

None. The owner answered the three open questions on 2027-01-01, each with the recommended
option. The answers are recorded in Decisions 7, 13 and 18:

1. Rehearse with `v0.1.0-rc.1` on the same commit before `v0.1.0`: yes (Decision 18, step 6).
2. Allow merge commits and squash merges only: yes (Decision 7).
3. Remove the disabled mock and documentation jobs and their scripts and templates: yes
   (Decision 13).

## Verification plan

- **V1. Gate after every commit.** Each commit, in a clean worktree without `artifacts/` and
  `documents/`, passes shellcheck and the full `tox` gate with the CI toolchain (tox 4.71.1,
  tox-uv 1.40.1, uv 0.14.0), with coverage at 100%.
- **V2. CI's own script.** The final tree passes `./bin/test` in the arm64 builder image.
- **V3. The channel against real versions.** In a scratch clone, tag commits with annotated
  `v0.1.0-rc.1`, then `v0.1.0` on the same commit, then add one commit. Also create a
  lightweight tag and a malformed `v0.1`. At each step:
  - compute the version with setuptools_scm;
  - feed `git for-each-ref` and the version to `bin/release-channel` for a push on the tag, a
    push on `main`, a re-run and a schedule, through the same `pipefail` pipe the workflow uses.

  Run the first-parent command, as written in the workflow, under `bash -eo pipefail` for the
  head commit, for an old first-parent commit and for a second-parent commit.

  Every decision must match the table.
- **V4. Source archives.** `git archive` a tagged scratch commit, and extract it without `.git`.
  It must build a wheel and sdist versioned as the tag. A normal `tox -e build` must print no
  archival warning, and its sdist must contain neither `.git_archival.txt` nor `.gitattributes`.
- **V5. Workflows.** `actionlint`, through `uvx`, reports no error on the four workflows, on
  every commit tree.
- **V6. The settings script.** Against the recording `gh`:
  - running `apply` twice produces one create, then one update, per ruleset;
  - `check` makes no call but `GET`;
  - with `PATH` holding no stub, the isolated environment makes a real `gh` fail before any
    request.
- **V7. A dry run of the workflows.** With the owner's approval, run manually on this branch:
  - Build Service: it tests, then builds and smoke-tests both images with full history, and
    publishes nothing (channel `none`);
  - Build Builder: it builds and does not publish.
- **V8. After the merge:** the steps of Decision 18, each approved at the time.

## Verification of the implementation

V1 to V6 ran on 2027-01-01 against the six commit trees, locally and in scratch repositories
only. V7 ran on this branch the same day. V8's steps 1 to 7 ran on 2027-01-01 and 2027-01-02,
step 5 through a substitute, and step 8 waits for the next Dependabot run. Each step that ran
was approved by the owner at the time. Times are UTC, and digests are shortened to their first
12 hex digits.

- **V1.** Every commit passed shellcheck, actionlint and the full `tox` gate in a clean worktree
  without `artifacts/` and `documents/`, with the CI toolchain and coverage at 100%. The final
  tree runs 4422 tests, with 4 skipped.
- **V2.** `./bin/test` passed in the arm64 builder image on the final tree: ansible-lint with no
  failure, and 4422 tests with coverage at 100%.
- **V3.** In a scratch clone whose `origin/main` was a local merge of the final tree, every
  decision matched the table:
  - annotated `v0.1.0-rc.1` on the merge: version `0.1.0rc1`; the tag push is `prerelease`, and
    a `main` push, a re-run and a schedule are `none`;
  - annotated `v0.1.0` on the same commit: version `0.1.0`; the tag push is `release` and moves
    `latest`, the rc's push is now refused, and a `main` push, a re-run and a manual run are
    `none`;
  - one more first-parent commit: version `0.1.0.post1.dev1.g<sha>`; a `main` push is `main`,
    and a re-run and a schedule are `none`;
  - a lightweight `v0.2.0` alone is refused as not annotated. With a malformed annotated `v0.1`
    on `main`'s head, `main`'s version becomes `0.1` and its push publishes nothing until the tag
    is deleted, as `CONTRIBUTING.rst` tells an admin to do.

  The first-parent check passed `main`'s head, `v0.1.0` and an old first-parent commit, and
  refused a commit reachable only through a merge's second parent.
- **V4.** `git archive v0.1.0`, extracted without `.git`, built `0.1.0` wheel and sdist. The
  rc's archive also built `0.1.0`, because `git describe` names `v0.1.0` once both tags are on
  the same commit; the rc's release assets were built before that and stay `0.1.0rc1`. `tox -e
  build` printed no setuptools_scm warning, and its sdist holds neither `.git_archival.txt` nor
  `.gitattributes`. When it builds the wheel from that sdist, setuptools notes that no file
  matches the two excludes. Without the excludes, setuptools_scm warns instead that the archival
  file was not expanded, which is the warning the excludes are for.
- **V5.** actionlint reports nothing on commits 2 to 6. On commit 1 it reports only the five
  errors already on `main`, in the disabled jobs and an unquoted `$GITHUB_OUTPUT`, which commit
  2 removes.
- **V6.** Against the recording `gh`, the first `apply` created both rulesets and the second
  updated each by id, and `check` made four `GET` calls. The real `gh`, with the credential
  variables removed and an empty `GH_CONFIG_DIR`, exited 4, asking for `gh auth login`, and made
  no request.
- **V7.** On this branch at `d6cd533`:
  - Build Service run 53121145299 passed 4422 tests in its `test` job before either build
    started. Both legs decided "a workflow_dispatch run publishes nothing", and both images
    reported `0.0.post1.dev266.gd6cd533c9` in the smoke step. The upload, the push,
    `service-manifests` and `release` were skipped, and so was the first-parent check, which
    runs only for a tag.
  - Build Builder run 53121148643 built both images and skipped the push and the `latest` job.
- **V8.** The steps of Decision 18:
  1. `latest`'s digest was not recorded before the merge. It was read afterwards from the last
     `main` run before the merge, Build Service run 53092040326, which pushed `latest` as
     `sha256:f2b667059c22`. No step queried the registry: steps 4 to 7 show from each run's log
     which service manifest lists it created.
  2. PR #47 merged as the merge commit `512322b`, after its `gate` passed with 4422 tests (run
     53117409882).
  3. `apply` created both rulesets and made the default token read-only, without the right to
     approve pull requests. `check` then reported one difference: GitHub had stored the tag
     ruleset's `update` rule without its `update_allows_fetch_and_merge: false`. Tags were
     protected as committed. PR #48 removed the parameter from the committed rule. GitHub
     already stored that form, so `apply` was not run again, and after PR #48's merge `check`
     reports that GitHub matches. `GET rules/branches/main` returns `deletion`,
     `non_fast_forward`, `pull_request` (no approval, merge and squash) and
     `required_status_checks` (strict, `gate` from app 15368). GitHub also stores
     `require_extra_approval_for_unattributed_changes: true` on the `pull_request` rule, a
     default that adds an approval only to Copilot's own pull requests and has no effect at
     zero required approvals. The five branches other than `main` at the time, each merged,
     were deleted after checking that each head was on `main`. PR #48's branch was deleted the
     same way after its merge.
  4. The merge's Build Builder, Build Development and Build Service runs succeeded. Build
     Service run 53208807968 published `0.0.post1.dev267.g512322b9b` and `main`, both
     `sha256:1bbc963a0ce1`, and both images reported that version. Its moving tag was `main`,
     and `colors-of-meaning-service:latest` appears nowhere in its log. Its `test` job pulled
     the previous `builder:latest`, `sha256:1831b8bd06de`, at 22:25, before Build Builder
     pushed the rebuilt one at 22:27, so this run could not prove the new builder.
  5. Not run manually: PR #48's merge run, Build Service run 53239045951, proved the builder
     instead. Its `test` job and both builds pulled the rebuilt `builder:latest`,
     `sha256:caa8bf4ca2c1`, pushed by Build Builder run 53208807906, and it passed 4423 tests.
     Unlike a manual run, it published its development version and `main`, as every `main`
     push does, and `colors-of-meaning-service:latest` appears nowhere in its log.
  6. Annotated `v0.1.0-rc.1` was pushed on `5993075` after that commit's `main` run finished.
     Build Service run 53246143704 passed the first-parent check and 4423 tests. Both legs
     decided "v0.1.0-rc.1 publishes the pre-release 0.1.0rc1", and both images reported
     `0.1.0rc1`. It created the `0.1.0rc1` manifest list, `sha256:8428ba7d6015`, and a
     pre-release with the `0.1.0rc1` wheel and sdist. Its moving tag was empty, and neither
     `colors-of-meaning-service:latest` nor `colors-of-meaning-service:main` appears in its log.
  7. Annotated `v0.1.0` was pushed on the same commit on a Saturday, away from the Monday
     builder rebuild. Build Service run 53264387787 passed the first-parent check and 4423
     tests. Both legs decided "v0.1.0 publishes 0.1.0 and moves latest", and both images
     reported `0.1.0`. It pointed the `0.1.0` and `latest` manifest lists at
     `sha256:2e041a29bd69`, and `colors-of-meaning-service:main` appears nowhere in its log.
     GitHub marks `v0.1.0` as the latest release, with the `0.1.0` wheel and sdist, and its
     generated notes list all 35 merged pull requests, from #1 to #48. The release's "Source
     code" archive has the content of `git archive` of the commit, with
     `describe-name: v0.1.0`; `uv build` made `0.1.0` from it, and its wheel's `RECORD` equals
     the released wheel's.
  8. Waiting for the next weekly "Dependabot Updates" run, the first since the default token
     became read-only.
- **Review.** Four reviewers, each checked by a second agent that tried to refute them, read the
  implementation. They confirmed thirteen findings and left two plausible, none against the
  design. Each is fixed in the commit it belongs to:
  - `check` passed over an organization ruleset, or any ruleset, that shared a committed name. It
    now compares by id, and names the owner of a ruleset that is not committed.
  - The tests missed five breakages, each now caught by a test that fails against the reviewer's
    mutation: a version with the tag's numbers but another rc number; a ruleset left `disabled`,
    retargeted or with narrowed conditions; a renamed or removed gate step; a write that `check`
    sends with `--method` or `-f`; and swapped `--latest` flags.
  - `bin/smoke-service` accepted the build version only with `+` written as `.`; it now compares
    both in that form.
  - The docs said a re-run publishes nothing on GitHub, but a re-run of a failed `release` job
    creates the release. They now say a re-run pushes no image. `CONTRIBUTING.rst` now says to
    wait for a commit's `main` run before tagging it, because a tag pushed while that run tests
    changes what it publishes; to re-run a failed `release` job before the next tag, because the
    re-run keeps its first attempt's `--latest`; when the settings are applied; which settings
    `check` compares; and the release consequences the README states. `CHANGELOG.rst` no longer
    promises a release for every tag, since an abandoned tag has none.
