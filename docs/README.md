# `frameflow` documentation source

This directory holds the source for the **rendered documentation site**. The
nicest way to read the docs is on the rendered site (HTML with search, a
sidebar, and cross-references into the API reference).

## Build it locally

```bash
./scripts/build-docs.sh           # writes docs/_build/html
./scripts/build-docs.sh --serve   # also starts http://localhost:8765/
```

Then open `docs/_build/html/index.html` in your browser, or visit the local
preview URL.

## Browsing the markdown on GitHub

GitHub renders the `.md` files in this directory natively, so if you're
reading this on the GitHub UI you can click straight through to each guide:

| Guide | What it covers |
|-------|----------------|
| [Getting started](getting-started.md) | Install paths, first run, MATLAB cheat sheet, troubleshooting |
| [Walkthrough notebook](walkthrough.ipynb) | End-to-end notebook tour |
| [Frames, analysis, synthesis](frames.md) | Math primer, frame bounds, the standard frame algorithm |
| [Pipeline and context](pipeline-and-context.md) | `Step`, `ReconstructionContext`, every built-in step |
| [Activation functions](activation-functions.md) | Saturation / ReLU / gate / band removal and how to write custom ones |
| [Tracing and mutation log](tracing-and-mutation-log.md) | `trace`, automatic `mutation_log`, `TracingNDArray` |
| [Saving and loading](saving-and-loading.md) | `.npz` + `.trace.json` schema, MATLAB export hint |
| [Visualization (`frameflow.viz`)](visualization.md) | `FigureSpec`, glyphs, panel composers, matplotlib / bokeh backends |
| [Cookbook](cookbook.md) | Self-contained recipes |
| [Plotting in the dev container](devcontainer-plotting.md) | Matplotlib (ipympl, Agg, Xvfb), optional Bokeh |

## Authoring conventions

- Prose lives in Markdown (`.md`), parsed by
  [MyST](https://myst-parser.readthedocs.io/).
- The narrative tutorial is a Jupyter notebook
  ([`walkthrough.ipynb`](walkthrough.ipynb)) executed on every doc build via
  `myst-nb`.
- API reference pages under `api/` are **generated** from docstrings on
  every build (`autosummary` + `autodoc`). Don't edit `docs/api/generated/`
  by hand — it's regenerated.
- Cross-references between guides use MyST roles, e.g. `{doc}\`visualization\``,
  `{class}\`~frameflow.frame.Frame\``, `{func}\`frameflow.reconstruct.frame_algorithm\``.
- Mermaid diagrams use ``` ```{mermaid} ``` ``` blocks.

## Runnable material elsewhere

- [`examples/`](../examples/) — numbered scripts and
  [`examples/tutorial.ipynb`](../examples/tutorial.ipynb).
- [`scripts/verify.sh`](../scripts/verify.sh) — ruff, mypy, pytest from the
  repo root.
- [`scripts/build-docs.sh`](../scripts/build-docs.sh) — this docs build.
