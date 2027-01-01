============
Contributing
============

Welcome to ``colors-of-meaning`` contributor's guide. This project embraces clean architecture, Hexagonal Architecture, and Domain-Driven Design principles, so contributions should align with its modular, testable, and secure structure.

If you're new to Git or contributing to open source projects, check out the `FreeCodeCamp contribution guide`_ and `contribution-guide.org`_.

All contributors are expected to act in accordance with the `Python Software Foundation's Code of Conduct`_.

Issue Reports
=============

Found a bug or have an idea? Please search the `issue tracker`_ first, including closed issues. If none match, feel free to open a new one.

Be sure to include:

- OS and Python version
- Steps to reproduce
- A minimal working example, if possible

Documentation Improvements
==========================

The primary project documentation is ``README.MD``; the architecture rationale and design notes live in ``docs/design.md``. Improve either via a pull request.

Code Contributions
==================

Our architecture separates the system into domain, application, infrastructure, and interface layers. Follow this structure when contributing.

Setup
-----

Dependencies are managed with `uv`_. ``pyproject.toml`` holds the abstract requirements and
``uv.lock`` holds the exact, cross-platform resolved closure; both are committed.

1. Fork the `repository`_ and clone it locally.

.. code:: bash

    git clone git@github.com:Qualis/colors-of-meaning.git
    cd colors-of-meaning

2. Install ``uv`` (once):

.. code:: bash

    curl -LsSf https://astral.sh/uv/install.sh | sh

3. Create the development environment from the lock. This writes ``.venv`` with exactly the
   versions in ``uv.lock`` — no resolution, no drift:

.. code:: bash

    uv sync --locked --extra testing

4. Install the quality gate runner. ``tox-uv`` makes ``tox`` build its environments with
   ``uv`` from ``uv.lock``, so a gate run takes seconds rather than rebuilding the ML stack:

.. code:: bash

    uv tool install --python 3.11 --with tox-uv tox

The ``--python 3.11`` matters: the gate environment is named ``default``, so ``tox`` runs it on
whatever interpreter ``tox`` itself was installed with. Pinning 3.11 here is what makes a local
run match the PR gate.

Changing dependencies
---------------------

Edit the abstract requirement in ``pyproject.toml``, then regenerate and commit the lock:

.. code:: bash

    uv lock

``tox`` runs ``uv sync --locked``, which fails if ``uv.lock`` is out of date with respect to
``pyproject.toml`` — so a forgotten ``uv lock`` is caught by the gate, not discovered later.

``torch`` resolves from an explicit PyTorch CPU index (``[tool.uv.sources]``) so the lock never
carries a CUDA stack the CPU-only gate cannot use, and is held at a fixed version for
reproducibility of the committed evaluation results; see ``docs/security/audit-suppressions.md``.

Because that index redirects to PyTorch's CDN, ``uv.lock`` records the resolved wheel URLs on
``download-r2.pytorch.org`` rather than the ``download.pytorch.org`` URL configured above. If
those URLs ever stop resolving, the fix is ``uv lock`` to re-resolve them — not a change to
``[[tool.uv.index]]``.

.. note::

   The lock is **CPU-only on every platform** — that is deliberate, since the gate and CI have no
   GPU. If you have a CUDA machine and want to train on it, install a CUDA build over the synced
   environment (``uv pip install torch --index-url https://download.pytorch.org/whl/cu128``).
   That deviates from ``uv.lock`` on purpose, so do not commit a lock regenerated that way.

Start Coding
------------

1. Create a new branch:

.. code:: bash

    git checkout -b my-feature

2. Implement changes. Structure your code within the appropriate layer (e.g., ``domain/model``, ``application/use_case``).

3. Add docstrings and meaningful tests.

4. Add yourself to ``AUTHORS.rst``.

Testing
-------

Run all checks via:

.. code:: bash

    tox

We require 100% test coverage and use:

- ruff (lint + format)
- bandit
- semgrep
- pip-audit
- radon
- xenon (grade A)
- mypy

Push and PR
-----------

1. Push your branch:

.. code:: bash

    git push -u origin my-feature

2. Open a Pull Request via GitHub.

Every pull request targeting ``main`` runs the **PR Gate** workflow, which executes the full ``tox`` quality gate (all static checks plus the test suite at 100% coverage) as well as ``shellcheck`` and ``ansible-lint``. Its check is named ``gate``.

``main`` is protected by a repository ruleset. A change reaches ``main`` only through a pull request whose ``gate`` check passed on a branch that is up to date with ``main``, merged as a merge commit or a squash. Nobody can bypass it, and no approval is required. GitHub's *Update branch* button brings a pull request up to date. Force-pushes to ``main`` and its deletion are blocked, and a second ruleset lets only an organization admin create, move or delete a tag.

The rulesets and the default ``GITHUB_TOKEN`` permissions are kept in ``.github/settings/``. Merging a change to them changes nothing on GitHub, and CI never applies them: an organization admin applies them with ``bin/github-settings apply`` after the pull request that changes them is merged. ``bin/github-settings check`` compares GitHub with every key the files set, prints each difference and exits 1 on any. It also reports an active branch or tag ruleset that is not committed, whether the repository or the organization owns it. A setting the files leave out, such as a required reviewer, is not compared. Both take ``--repo OWNER/NAME``, and default to the repository of the current directory.

.. note::

   Break glass: if ``main`` needs a change that cannot pass the gate, an organization admin sets the ``main: PR gate`` ruleset's enforcement to ``disabled``, makes the change, sets it back to ``active`` and runs ``bin/github-settings check``.

   Renaming the ``gate`` job: disable the ruleset, merge the rename together with the new check name in ``.github/settings/ruleset-main.json``, run ``bin/github-settings apply`` (which re-activates the ruleset with the new check), then update the other open pull requests.

Release Process (Maintainers Only)
==================================

A release is an annotated tag on ``main``, and pushing it is the whole release. The **Build Service** workflow tests the tagged commit and checks that it is on ``main``'s first-parent line. It then pushes the ``X.Y.Z-amd64`` and ``X.Y.Z-arm64`` images and the ``X.Y.Z`` manifest list, moves ``latest`` unless a higher release exists, and creates a GitHub release with the wheel and the sdist. The project is not published to PyPI.

1. Wait until the **Build Service** run of the ``main`` commit you will tag has finished: a tag pushed while that run is still testing changes what it publishes. Then fetch, and check the existing tags to pick the next version:

.. code:: bash

    git fetch origin
    git tag --list 'v*'

2. Tag ``origin/main``. A release is ``vX.Y.Z`` and a pre-release ``vX.Y.Z-rc.N``, with no leading zeros and ``N`` from 1:

.. code:: bash

    git tag -a vX.Y.Z -m vX.Y.Z origin/main

3. Push that one tag, and wait for its run to finish before pushing another, re-running its ``release`` job first if that job alone failed:

.. code:: bash

    git push origin vX.Y.Z

Release tags follow these rules:

- A pushed release tag is never moved, deleted or re-pushed.
- A tag whose run failed is abandoned for the next number, because a re-run pushes no image, even when it turns green. Tag the next number on the same commit if the cause was transient, such as a flaky test or a registry limit, and after a pull request that fixes it otherwise.
- Use *Re-run failed jobs* only when the ``release`` job alone failed, and before the next tag is pushed: it creates the GitHub release for the images the first attempt pushed, and marks it *Latest* as that attempt decided. *Re-run all jobs* on a tag run publishes nothing.
- If a cancelled ``release`` job leaves a draft release, delete the draft before re-running the job.
- Delete at once any tag that is not an annotated ``vX.Y.Z`` or ``vX.Y.Z-rc.N``: setuptools_scm would read its digits as the version of every later ``main`` build.
- If a release's generated notes miss its pull requests, replace them with ``gh release edit vX.Y.Z --notes-file NOTES.md``.

CI pushes a version's image tags once, but Docker Hub tags stay writable to anyone who holds the Docker token. A base-image or dependency fix reaches users in a new patch release. A ``main`` build whose publishing failed is not repaired by a re-run: the ``main`` image tag stays on the previous build until the next merge.

Resources
==================================

.. _FreeCodeCamp contribution guide: https://github.com/FreeCodeCamp/how-to-contribute-to-open-source
.. _contribution-guide.org: https://www.contribution-guide.org/
.. _Python Software Foundation's Code of Conduct: https://www.python.org/psf/conduct/
.. _issue tracker: https://github.com/Qualis/colors-of-meaning/issues
.. _repository: https://github.com/Qualis/colors-of-meaning
.. _uv: https://docs.astral.sh/uv/
.. _reStructuredText: https://www.sphinx-doc.org/en/master/usage/restructuredtext/
.. _Sphinx: https://www.sphinx-doc.org/en/master/

