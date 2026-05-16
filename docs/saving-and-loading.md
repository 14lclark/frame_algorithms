# Saving and loading runs

```{contents}
:local:
:depth: 2
```

`frameflow` ships a small persistence layer in {mod}`frameflow.io` that
captures **every** piece of a run — final arrays, the structured trace, the
field-level mutation log, and any non-array extras — in two files that travel
together:

- **`base.npz`** — compressed NumPy archive with all the bulk arrays.
- **`base.trace.json`** — JSON sidecar with the trace, mutation log, and
  metadata.

Round-trip with {func}`~frameflow.io.save_run` and {func}`~frameflow.io.load_run`:

```python
from frameflow import save_run, load_run

save_run("outputs/run1", out)
reloaded = load_run("outputs/run1")
```

## Why two files

NumPy's `.npz` format is excellent for arrays but lacks rich support for
**structured per-step metadata**. We therefore split:

- **`.npz`** holds anything that's natively a single ndarray — `estimate`,
  `target`, and the numeric scratch in `extras` (`rhs`, `rhs_coefficients`,
  `last_synthesis`, …).
- **`.trace.json`** holds the `trace` (a nested dict-of-list-of-dicts), the
  `mutation_log` (a list of dicts), and any non-array entries in `extras`
  (plain scalars, strings, etc.). Arrays embedded in trace rows are
  base-encoded as `{"__ndarray__": True, "dtype": "...", "shape": [...],
  "data": [...]}` so they survive JSON round-tripping intact.

```{mermaid}
flowchart LR
    R[RunResult or ReconstructionContext]
    R -->|save_run| NPZ[(base.npz)]
    R -->|save_run| J[(base.trace.json)]
    NPZ -->|load_run| L[LoadedRun TypedDict]
    J -->|load_run| L
```

`save_run` accepts **either** a {class}`~frameflow.reconstruct.RunResult`
dict (what {mod}`frameflow.reconstruct` returns) **or** a
{class}`~frameflow.pipeline.context.ReconstructionContext` (what the
composable API returns). Both surfaces produce the same on-disk format.

## What gets written

### `.npz` keys

```{list-table}
:header-rows: 1

* - Key
  - Source
  - Notes
* - `estimate`
  - `result["estimate"]` / `ctx.estimate`
  - Always present.
* - `target`
  - `result["target"]` / `ctx.target`
  - **Omitted** when the run came from the real-world / measurement
    path (target was `None`).
* - `rhs`
  - `extras["rhs"]`
  - Optional; written only if it's an ndarray.
* - `rhs_coefficients`
  - `extras["rhs_coefficients"]`
  - Optional; same condition.
* - `last_synthesis`
  - `extras["last_synthesis"]`
  - Optional; same condition.
```

When a run is loaded that was saved without a target, `loaded["target"]`
comes back as `None`. Anything downstream that wants a target should
check for `None` first.

Anything else in `extras` that **is** an ndarray is **not** written by
default — only the three well-known keys above. Custom keys carrying arrays
should be added by hand if needed, e.g.:

```python
import numpy as np
from frameflow import save_run

base, _ = save_run("outputs/run", out)
with np.load(base, allow_pickle=False) as data:
    items = {k: data[k] for k in data.files}
items["my_extra_array"] = out["extras"]["my_extra_array"]
np.savez_compressed(base, **items)
```

(Or, simpler: serialize the array with your own `np.savez` call alongside.)

### `.trace.json` schema

```text
{
  "trace": {
    "<step_name>": [
      {
        "<payload_key>": <encoded_value>,
        ...
      }
    ]
  },
  "mutation_log": [
    {
      "field": "estimate",
      "prev":  <encoded_value>,
      "value": <encoded_value>,
      "kind":  "assign" | "inplace"
    }
  ],
  "extras_non_arrays": {
    "<extras_key>": <encoded_value>,
    ...
  }
}
```

`<encoded_value>` is one of:

- A JSON primitive (`null`, bool, int, float, string).
- A list of encoded values.
- A dict whose keys are strings and values are encoded values.
- An **encoded ndarray**:

  ```text
  {
    "__ndarray__": true,
    "dtype": "float64",
    "shape": [8, 1],
    "data": [[ ...nested lists... ]]
  }
  ```

`load_run` recognises the `__ndarray__` marker and restores arrays of the
original dtype and shape. Scalars (`np.float64`, `np.int64`) are coerced to
Python `float` / `int` so the JSON stays compact.

## Loading

```{eval-rst}
.. autofunction:: frameflow.io.load_run
   :noindex:
```

The returned {class}`~frameflow.io.LoadedRun` is a `TypedDict`:

```python
class LoadedRun(TypedDict):
    estimate: npt.NDArray[np.floating[Any]]
    target:   npt.NDArray[np.floating[Any]]
    trace:    dict[str, list[dict[str, Any]]]
    extras:   dict[str, Any]
    mutation_log: NotRequired[list[dict[str, Any]]]
```

`mutation_log` is `NotRequired` because older sidecars predating it load with
no mutation log (the loader inserts `[]` so consumers can iterate safely).

`load_run` is happy to receive `base`, `base.npz`, or `base.trace.json` — it
strips a trailing `.npz` / `.json` suffix and re-builds both paths from the
common stem.

## Picking a base path

`save_run` follows three rules so it's hard to surprise yourself:

1. If `base_path` has a suffix (`outputs/run.npz`, `run.trace.json`), the
   suffix is stripped before writing.
2. Otherwise `base_path` is used verbatim as the stem.
3. The two output paths are returned for convenience:
   ```python
   npz_path, json_path = save_run("outputs/run", out)
   ```

The parent directory must already exist — `save_run` does not `mkdir -p`
for you (so that a typo doesn't silently scatter files).

## Round-trip example

```python
import numpy as np
from frameflow import RandomFrame, simple, save_run, load_run

np.random.seed(0)
frame = RandomFrame(8, 24, is_unit=True)
x = np.random.randn(8, 1)
x /= np.linalg.norm(x)

out = ff.frame_algorithm(frame, x, num_iters=20)
save_run("outputs/run1", out)

loaded = load_run("outputs/run1")
assert np.allclose(loaded["estimate"], out["estimate"])
assert loaded["trace"]["frame_algorithm"][-1]["error"] == \
       out["trace"]["frame_algorithm"][-1]["error"]
```

The trace, mutation log, and extras all survive verbatim. Any object that
isn't JSON-able falls back to `str(obj)` in the JSON encoder — the only thing
you'd lose by round-tripping is a custom Python class instance buried inside
`extras`, and even that comes back as its string repr.

## Loading into a fresh context

If you want to continue iterating from a saved run:

```python
from frameflow import RandomFrame, load_run
from frameflow.pipeline import ReconstructionContext, run
from frameflow.pipeline import frame_algorithm_steps

loaded = load_run("outputs/run1")
# You'll need the original frame from somewhere — save/load doesn't capture it.
frame = RandomFrame(8, 24, is_unit=True)   # or however you originally built it
ctx = ReconstructionContext(
    frame=frame,
    target=loaded["target"],
    estimate=loaded["estimate"].copy(),
)
ctx.extras.update(loaded["extras"])
run(ctx, frame_algorithm_steps(5, alpha=None))
```

```{warning}
`save_run` deliberately does **not** persist the `Frame` itself. Frames in
production are often parameterised (random seed, redundancy, normalisation)
and the right thing to do is reconstruct the same `Frame` from the original
recipe. For ad-hoc serialisation of a frame, write `frame._frame_vectors` to
a separate `.npy` file.
```

## Exporting to MATLAB

The `.npz` archive is essentially MATLAB-ready. The standard recipe is:

```python
from scipy.io import savemat
from frameflow import load_run

run = load_run("outputs/run1")
savemat("outputs/run1.mat", {
    "estimate": run["estimate"],
    "target":   run["target"],
    "rhs":      run["extras"].get("rhs"),
    # …
})
```

`scipy.io.savemat` is happy to write a flat dict of arrays to a `.mat` v7.3
file readable by both MATLAB and Octave. For the trace, you can flatten any
step's payloads into a record array before saving — `pandas` is a quick way:

```python
import pandas as pd
df = pd.DataFrame(run["trace"]["frame_algorithm"])
savemat("frame_algorithm_trace.mat", {"trace": df.to_records(index=False)})
```

`frameflow.io` deliberately stays MATLAB-agnostic so you can pick the
serialisation that fits your downstream pipeline.

## What's *not* covered

- **Streaming / partial reads.** Both files are loaded fully into memory.
  Large traces (~GB) should be split into multiple runs or summarised.
- **Encryption / signing.** Not built in. Use OS-level tooling.
- **Frame persistence.** Save the frame separately if you need it
  reproducibly (see the warning above).
- **Schema versioning.** The current format has no explicit version field;
  future formats will introduce one.

## See also

- {mod}`frameflow.io` — module reference for {func}`~frameflow.io.save_run`
  and {func}`~frameflow.io.load_run`.
- {doc}`tracing-and-mutation-log` — the format of `trace` and
  `mutation_log` rows.
- {doc}`pipeline-and-context` — the `extras` conventions that drive what gets
  saved.
