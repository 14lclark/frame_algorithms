# Plotting in the dev container

The default **frameflow** dev image is **headless** (no physical display). Plain
**`python examples/…py`** with **TkAgg** therefore fails unless you add a display.
This page lists practical options.

## 1. Matplotlib — interactive in notebooks (recommended)

The dev image installs **`python3-tk`** (for Tk when a display exists) and includes
**`ipympl`** + **`ipywidgets`** in the **dev** dependency set. The devcontainer
config runs **`%matplotlib widget`** at Jupyter kernel startup so figures are
**zoomable / pannable** inside VS Code / Cursor or the browser.

1. Rebuild the dev container after `Dockerfile` / `pyproject.toml` changes so
   **`uv sync --group dev`** pulls **`ipympl`**.
2. Open **`examples/tutorial.ipynb`** (or any notebook), pick the workspace
   **`.venv`** kernel.
3. Use **`%matplotlib widget`** in the first cell if you disabled startup commands.

Port **8888** is already forwarded for **Jupyter** if you prefer the classic
notebook server in a browser.

## 2. Matplotlib — scripts in the container

- **File output (always works):** keep using **`Agg`** (see
  **`examples/05_saturated_measurements_standard_frame.py`**, which auto-selects
  **`Agg`** on Linux when **`DISPLAY`** / **`WAYLAND_DISPLAY`** are unset) and
  **`savefig`** under **`examples/outputs/`**.
- **Pseudo-display:** the image includes **`xvfb`**. You can run
  **`xvfb-run -a python your_script.py`** to satisfy backends that insist on an X
  server (still not a real interactive window inside the container).
- **Host display (Linux):** forward X11 from the host (e.g. mount **`/tmp/.X11-unix`**
  and set **`DISPLAY`**) — fragile and environment-specific; only if you need true
  Tk windows from the **integrated terminal**.

## 3. Optional Bokeh stack

Optional extra **`viz`** (see **`pyproject.toml`**) adds **Bokeh** for another
interactive web-style stack:

```bash
uv sync --group dev --extra viz
```

After that, the **bokeh backend** in `frameflow.viz` can render any
`FigureSpec` to standalone HTML with a snapshot slider — same spec as the
matplotlib backend, no code changes:

```python
viz.BokehBackend().render(spec).save("recovery.html")
```

See {doc}`visualization` for the full backend matrix
(matplotlib vs bokeh quirks, lazy imports, and how to add your own).

## Summary

| Stack        | Interactive in dev container | Typical use |
|-------------|---------------------------------|-------------|
| Matplotlib  | **`ipympl`** + Jupyter / VS Code | Notebooks, `%matplotlib widget` |
| Matplotlib  | **`Agg` + savefig**             | Scripts, CI, headless |
| Bokeh       | Browser (after `--extra viz`)  | Optional `viz` extra; bokeh backend of `frameflow.viz` |

For a higher-level rendering pipeline (`FigureSpec` + glyph dataclasses + a
choice of backend), see {doc}`visualization`.
