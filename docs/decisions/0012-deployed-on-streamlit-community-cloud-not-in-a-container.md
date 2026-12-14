# 0012 — Deployed on Streamlit Community Cloud, not in a container

Status: accepted
Date: 2026-12-15
Phase: 8 of 8

The brief's Phase 8 was "containerise the service and document the deployment". This
phase deploys the dashboard to Streamlit Community Cloud and writes no Dockerfile.
It is the same reasoning that removed FastAPI in
[ADR 0011](0011-a-dashboard-instead-of-an-api.md), applied one phase later.

## Decision 1 — Community Cloud is the host, so the deployment unit is a repository

Community Cloud builds an app from a GitHub repository: it clones the default branch,
installs the first dependency file it finds, and runs the entry script. It does not
take an image, and there is nowhere to hand one to it. A Dockerfile in this repository
would be built by nothing and run by nobody.

The alternative was a container on a host that accepts one, which means a host that
costs money and an account somebody maintains. This project is a portfolio piece: the
value of the deployment is that a reader can click a link and see the result, and
Community Cloud delivers that for the price of pointing it at the repository. A
container would add a build step, a registry and a bill in exchange for a page that
looks identical.

What the container was going to provide — a reproducible environment — is provided
instead by `requirements.txt` with exact pins and by naming the Python version. That
is weaker than an image: the base operating system is Community Cloud's Debian and can
change under the app. It is honest about being weaker, and it is the strongest
reproducibility this host offers.

So the brief's containerisation is not deferred or partially done. It is dropped, and
this file is the record of dropping it.

## Decision 2 — `requirements.txt` holds the app's dependencies, not the project's

`pyproject.toml` describes a project that pulls a dataset, recovers demand, fits
LightGBM quantile models, sweeps a simulator and logs runs to MLflow.
`requirements.txt` describes the seven packages the page needs to draw itself:
streamlit, altair, polars, pyyaml, pydantic, pydantic-settings and matplotlib.

The two lists differ because the deployed app never trains. It reads the committed
tables under `reports/tables/` — ADR 0011, Decision 2 — so LightGBM, statsforecast,
Optuna and MLflow are never imported on the page's path. Installing them anyway would
add minutes to every deploy and several hundred megabytes to the environment to make
no difference to anything on screen.

Community Cloud prefers `requirements.txt` over `pyproject.toml` when both are
present, which is what makes this split work: the deployed environment is the short
list and the development environment is still `pip install -e ".[dev]"`. The risk the
split carries is that the two can drift apart — a new import in `fresh/dashboard.py`
would work locally and fail on the host. The check against that is the one this phase
ran: build a virtual environment from `requirements.txt` alone and run the page end to
end through Streamlit's `AppTest` in it. That is a command, not a habit, and it is
written down in the README's "Run it" section so the next person has it.

The macOS Intel pins in `pyproject.toml` — `llvmlite`, `cryptography` — are not
carried over. They exist because those projects stopped shipping wheels for a platform
Community Cloud is not, and both packages belong to the training stack in any case.

## Decision 3 — the Python version is named in two places because the host reads neither

Community Cloud takes the Python version from a dropdown in the app's advanced
settings. It does not read `runtime.txt` or `.python-version`, so there is no file this
repository can commit that sets it. `pyproject.toml` already requires 3.11 or newer;
the app was developed and checked on 3.12, and 3.12 is what the deployment uses.

Because the repository cannot enforce it, the version is stated where a human will be
looking when it matters: in a comment at the top of `requirements.txt`, and in the
README beside the deployment instructions. A setting that only exists in somebody's
browser is worth writing down twice.

## Decision 4 — the README's screenshots come from the deployed app

CLAUDE.md requires the README's images to be taken from the live app rather than from
a local run, at a fixed width, in the committed light theme, and stored in the
repository. They are, under `docs/images/`, after the last frontend change.

This ordering is why the screenshots are Phase 8's work and not Phase 7's: a shot of
`localhost:8501` can differ from the deployed page — a dependency resolving to another
version, a theme file not being read, a table missing from the clone — and a README
that shows a local run is a README that has not checked the thing a reader will
actually open. Taking them from the live URL makes the images double as the
verification that the deploy worked.

## What this does not establish

- **Community Cloud is not a production deployment.** It sleeps an app that nobody
  visits, wakes it on the next request, and gives no uptime undertaking. For a
  portfolio link that is the right trade; for a shelf-replenishment system that
  somebody orders against, it is not.
- **Pinning is not an image.** The pins fix the Python packages. The operating system,
  the system libraries and the Python patch release are the host's, and the app will be
  upgraded off a Python version that stops receiving security updates whether or not
  anybody is watching.
- **Nothing here tests the deployment automatically.** The clean-environment check is
  run by hand before a push. There is no CI step that would catch a new import in the
  dashboard breaking the host, and adding one would mean a CI configuration this
  project does not otherwise have.
