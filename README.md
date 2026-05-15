# frameflow

Composable **frame reconstruction** pipelines in Python: analysis / synthesis operators, optional nonlinearities on coefficients (inner products), a full **trace** of step-level intermediates, an automatic **mutation log** for tracked arrays (assignments and in-place NumPy writes when enabled), and a small **MATLAB-style** façade for quick experiments. **Consumers install with `pip`** (see **Install**). The repo uses a **`src/` layout**; **uv** is supported for fast local development and lockfiles (see **Local development with uv**).

**More detail:** step semantics, `extras`, tracing, and mutation logging are covered in the **[`docs/`](docs/README.md)** markdown guides (linked from sections below).

## Project layout

```text
src/frameflow/     # importable package `frameflow` (library code)
docs/                # extra markdown guides (trace, mutation log, context)
tests/
examples/
pyproject.toml
scripts/verify.sh
```

## Install

**Normal use is `pip`.** After the project is published to PyPI, install the runtime with (use your actual **distribution name** on PyPI if it differs):

```bash
pip install frameflow
```

With optional dev / test tools (same extras as in `pyproject.toml`):

```bash
pip install "frameflow[dev]"
```

**From a git checkout** (editable install for development):

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

**uv** is not required for end users who only **`pip install`**. For **local development**, many contributors use **uv** (see below); **`uv.lock`** is for that workflow and is not needed for a plain pip install from PyPI.

### Local development with uv

From the repository root (uses the default **`.venv/`**):

```bash
uv lock                    # refresh lockfile when dependencies change
uv sync --group dev        # install project + dev tools (see dependency-groups in pyproject.toml)
```

Equivalent dependency set via **pip extras** (no uv):

```bash
uv sync --extra dev        # uses [project.optional-dependencies] dev
```

After `uv sync`, run tests and checks with **`./scripts/verify.sh`**, or e.g. **`uv run pytest`**, **`uv run ruff check src`**.

## Quick start (minimal Python)

```python
import numpy as np
from frameflow import RandomFrame, simple

np.random.seed(0)
frame = RandomFrame(dimension=8, num_frame_vecs=20, is_unit=True)
x = np.random.randn(8, 1)
x = x / np.linalg.norm(x)

out = simple.standard_frame(frame, x, num_iters=20)
err = np.linalg.norm(x - out["estimate"])
print("final error", float(err))
```

- Use **column vectors** with shape `(n, 1)` (like MATLAB `n×1`).
- `out` is a plain **`dict`**: `estimate`, `target`, `trace`, `extras`, and **`mutation_log`** (field-level history: whole-field assigns and, when enabled, in-place array writes — see **[`docs/tracing-and-mutation-log.md`](docs/tracing-and-mutation-log.md)**).
- `out["trace"]["standard_frame"]` is a list of per-iteration payloads (each a `dict`, with rich keys such as `error`, `estimate_before`, `Sy`, `residual`, … — see **[`docs/pipeline-and-context.md`](docs/pipeline-and-context.md)**). The same iteration is often called **Landweber** in the inverse-problems literature; we use the standard-frame name in code and traces.

### MATLAB ↔ Python cheat sheet (short)

| MATLAB | Python (NumPy) |
|--------|----------------|
| `zeros(n,1)` | `np.zeros((n, 1))` |
| `A * x` matrix-vector | `A @ x` |
| `A'` | `A.T` |
| `a & b` on arrays | `(a > 0) & (b > 0)` (elementwise boolean) |
| `norm(x)` | `np.linalg.norm(x)` |

### Mixing steps

Build a list of steps (see `frameflow.pipelines`), splice in your own step, then run:

```python
from frameflow import RandomFrame, simple
from frameflow.pipelines import standard_frame_steps

frame = RandomFrame(6, 14, is_unit=True)
x = np.random.randn(6, 1)
steps = standard_frame_steps(8)
# steps.insert(1, simple.function_step("my_step", my_fn))
out = simple.run(frame, x, steps)
```

### Saving a run

```python
from frameflow import save_run, simple

out = simple.standard_frame(frame, x, num_iters=10)
save_run("outputs/run1", out)   # writes run1.npz + run1.trace.json
```

Load with `frameflow.load_run("outputs/run1")`. The JSON sidecar stores **`trace`** and **`mutation_log`** (older files without `mutation_log` load it as an empty list). Arrays are NumPy-only; for `.mat` export you can use `scipy.io.savemat` in your own script if you have SciPy installed.

## Advanced (full Python API)

You are **not** stuck with `simple`: the expressive API lives in **`frameflow.reconstruction_pipeline`** (also re-exported as **`frameflow.pipeline`** for one-stop imports).

- **`ReconstructionContext`** — mutable `target`, `estimate`, `coefficients`, `extras`, append-only **`trace`**, and chronological **`mutation_log`** (optional automatic auditing of tracked fields).
- **`autotrace_enabled` / `autotrace_inplace`** — control assign-level and in-place mutation logging; see **[`docs/tracing-and-mutation-log.md`](docs/tracing-and-mutation-log.md)**.
- **`Step`** — anything with a `name` and `__call__(ctx) -> ctx`; use **`@dataclass`** for parameterized stages.
- **`run_pipeline(ctx, steps)`** — run an ordered list of steps.
- **Type aliases** — `CoefficientTransform`, `VectorTransform` for annotations.

See **`examples/advanced/custom_step_class.py`** for a small custom `Step` class. Deeper discussion: **[`docs/pipeline-and-context.md`](docs/pipeline-and-context.md)**.

### `extras` keys (conventions)

| Key | Meaning |
|-----|--------|
| `rhs` | Fixed RHS in signal space (from `PrecomputeRhsFromTargetStep`) |
| `rhs_coefficients` | Coefficients used to build `rhs` |
| `last_synthesis` | Optional cache from `SynthesisStep` |

## Documentation

Two flavours of the same content:

- **Rendered Sphinx site** — `./scripts/build-docs.sh` produces a searchable
  HTML site at `docs/_build/html/index.html` with the prose guides, an
  executed walkthrough notebook, and an autogenerated API reference.
  Install with `pip install ".[docs]"` (or `uv sync --extra docs`) first.
- **Markdown sources** — readable directly on GitHub:

  | Doc | Topics |
  |-----|--------|
  | **[`docs/README.md`](docs/README.md)** | Index of all guides + how to build the site |
  | **[`docs/getting-started.md`](docs/getting-started.md)** | Install, first run, MATLAB cheat sheet, troubleshooting |
  | **[`docs/walkthrough.ipynb`](docs/walkthrough.ipynb)** | End-to-end notebook tour |
  | **[`docs/frames.md`](docs/frames.md)** | Math primer: frames, frame bounds, standard-frame algorithm |
  | **[`docs/pipeline-and-context.md`](docs/pipeline-and-context.md)** | `ReconstructionContext`, `Step`, every built-in step |
  | **[`docs/activation-functions.md`](docs/activation-functions.md)** | Saturation, ReLU, gate, band-removal, and writing custom activations |
  | **[`docs/tracing-and-mutation-log.md`](docs/tracing-and-mutation-log.md)** | `trace` + automatic field-level `mutation_log` |
  | **[`docs/saving-and-loading.md`](docs/saving-and-loading.md)** | `.npz` + `.trace.json` schema, MATLAB export hint |
  | **[`docs/visualization.md`](docs/visualization.md)** | `frameflow.viz` — `FigureSpec`, glyphs, panel composers, matplotlib / bokeh |
  | **[`docs/cookbook.md`](docs/cookbook.md)** | Self-contained recipes |

## Examples and tutorial

Runnable scripts live under **`examples/`** (numbered quick starts + **`examples/advanced/`**), e.g. **[`examples/05_saturated_measurements_standard_frame.py`](examples/05_saturated_measurements_standard_frame.py)** (saturated analysis coefficients, then standard-frame iterations, plus a stem-plot GIF rendered through **`frameflow.viz`**). A narrative notebook is **`examples/tutorial.ipynb`**.

## Visualization (`frameflow.viz`)

`frameflow.viz` is a small **backend-agnostic** plotting library plus prebuilt **applications** (currently `recovery_stem`). A `FigureSpec` description renders to **matplotlib** (PNG / GIF / MP4) or **bokeh** (interactive HTML with a snapshot slider) and the rendered handle stays live so you can decorate it before or after saving. The fast path:

```python
from frameflow import RandomFrame, simple, viz
from frameflow.pipelines import standard_frame_steps

out = simple.run(frame, x, standard_frame_steps(20, alpha=None))
spec = viz.build_recovery_stem_figure_spec(
    out,
    viz.RecoveryStemFigureConfig(stem_quantity="signal", show_rhs_stems=True),
    animation=viz.AnimationTiming(fps=8.0, body_animation_seconds=4.0),
)
rendered = viz.MatplotlibBackend().render(spec)
rendered.save("recovery.gif")           # figure stays open after saving
rendered.axes_by_name["stem"].set_facecolor("#fafafa")
```

Switch to bokeh by swapping the backend: `viz.BokehBackend().render(spec).save("recovery.html")` (needs the optional `viz` extra). Full surface and extension guide: **[`docs/visualization.md`](docs/visualization.md)**.

## Contributing: lint, types, tests

Use a virtual environment and **`pip install -e ".[dev]"`** so Ruff, Mypy, and Pytest are available (see **Install** above). The verify script looks for **`$VENV_PATH`**, then **`.venv`**, then **`venv`**, and sources `bin/activate` when present so **ruff / mypy / pytest** run inside that env without activating your shell first.

```bash
chmod +x scripts/verify.sh   # once
./scripts/verify.sh
```

This runs **Ruff** (lint + format check), **mypy** on the **`frameflow`** package (`MYPYPATH=src mypy -p frameflow`) and on **`tests/`**, then **pytest**. Override the venv location with `VENV_PATH=/path/to/env ./scripts/verify.sh`.

If you prefer a directory named **`venv/`** instead of **`.venv`**, create it with `python3 -m venv venv`; **`verify.sh`** will use it when `.venv` is absent.

For **interactive** work, activate your venv in each new shell (e.g. `source .venv/bin/activate`).

**uv:** For day-to-day work in this repo, **`uv sync --group dev`** (or **`uv sync --extra dev`**) plus **`uv lock`** when dependencies change is the usual workflow; **`pip install -e ".[dev]"`** stays the canonical story for anyone who does not use uv.

### Dev container (VS Code / Cursor)

The **`.devcontainer/`** image includes **uv**, **`python3-tk`** (Tk/matplotlib when a display exists), and **`xvfb`** (virtual framebuffer for scripts that insist on an X server). **`postCreateCommand`** is **`/usr/local/bin/frameflow-post-create`**, installed from [`.devcontainer/postCreateCommand.sh`](.devcontainer/postCreateCommand.sh) at **Docker build** (`cd /workspace` then **`uv sync --group dev`**). Rebuild the container if you change that script or the Dockerfile. Default interpreter: **`/workspace/.venv/bin/python`**. Port **8888** is forwarded for Jupyter. From a terminal: **`./scripts/verify.sh`**.

**Interactive plots:** the dev image pulls **`ipympl`** + **`ipywidgets`** with the dev group; **`devcontainer.json`** recommends the **Jupyter** extensions and runs **`%matplotlib widget`** at kernel startup. Use notebooks or the Interactive Window for zoomable matplotlib; for headless scripts use **`Agg`** + **`savefig`** (see **`examples/05_saturated_measurements_standard_frame.py`**). Full matrix: **[`docs/devcontainer-plotting.md`](docs/devcontainer-plotting.md)**. Optional **Bokeh:** **`uv sync --group dev --extra viz`** (see **`pyproject.toml`** `[project.optional-dependencies].viz`).

**Mounts vs ownership:** **`/workspace`** is the same directory as **`${localWorkspaceFolder}`** (bind mount in **`runArgs`**: **`--volume=…:/workspace:z`**, optional **`--security-opt label=disable`** for SELinux). Those flags affect SELinux labeling, not Unix UID/GID.

On **Linux hosts**, **`remoteUser`** / **`containerUser`** **`vscode`** plus **`updateRemoteUserUID`: true** (see **`devcontainer.json`**) tells Dev Containers to **remap the `vscode` user inside the image to your host UID/GID** when the container is created, so **`uv sync`** and editors can write **`.venv`** without a mass **`chown`** on your repo. Rebuild the container after cloning on a machine with a different UID. **Docker Desktop (Mac/Windows)** uses different bind-mount semantics; remapping may not apply the same way, but you typically still do not need a workspace **`chown`**.

The post-create helper is **`COPY`’d as root** with mode **`755`** so it stays runnable after UID remap.

If **`label=disable`** is rejected by your engine, remove that pair from **`runArgs`** and keep the **`:z`** volume only.

Docker may warn about **`InvalidDefaultArgInFrom` / `BASE_IMAGE`** on the upstream **`mcr.microsoft.com/devcontainers/python`** image; that is usually harmless.

The package ships a **`py.typed`** marker so type checkers treat `frameflow` as typed.
