# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`rqutils` ("Random quantum utilities") is a small Python (>=3.12) library built with hatchling. Core deps: numpy, scipy, h5py, jax. Optional extras: `mpl`, `qutip`, `qiskit`, `cuda12`, `docs`. Qiskit imports are guarded (`try/except ImportError`), so modules must keep working without it.

## Commands

There is no test suite runner or CI. Tests in `tests/` are Jupyter notebooks (`paulis.ipynb`, `qprint.ipynb`, `sqd.ipynb`) run manually; `examples/*.py` are runnable demos (`svsim.py`, `sqd.py`, `ground_locg_demo.py`).

```bash
pip install -e ".[mpl,qiskit,qutip,docs]"   # dev install
pre-commit run --all-files                   # whitespace/EOF/yaml/large-file hooks + ruff check --fix + ruff format
ruff check . && ruff format --check .        # same lint/format checks without pre-commit
```

Ruff is configured in `pyproject.toml` (line length 100, notebooks excluded) and runs with ruff's default rule set; the source is expected to be clean under both `ruff check` and `ruff format`.

Multi-device code paths can be exercised on CPU by simulating devices, e.g. `XLA_FLAGS=--xla_force_host_platform_device_count=8`, with a mesh made by `jax.make_mesh(..., axis_types=(AxisType.Explicit,))` and activated with `jax.set_mesh`. For an end-to-end check, `examples/sqd.py 14 --tfim 9 --gpus 0,1,2,3` (TFIM mode) should print the same ground energy as the same command without `--gpus`; the example passes a numpy `states_p`, so it does not itself exercise the sharded `uniquify_states`.

Docs (Sphinx, ReadTheDocs): API pages are auto-generated at build time by `sphinx-apidoc` (see `.readthedocs.yaml` `pre_build`), not committed. To build locally, run the same `sphinx-apidoc` command into `docs/source/apidoc`, delete `apidoc/rqutils.rst`, then `make -C docs html`.

## Architecture

Flat collection of mostly independent modules under `rqutils/`; documentation lives in each module's top-level docstring (RST, with `.. autofunction::`/`.. autoclass::` directives), which becomes the API page. New modules need an entry in the toctree in `docs/source/index.rst`.

- `paulis/general.py` — generalized Pauli (Gell-Mann) matrices for arbitrary dimensions. `rqutils.paulis.paulis` is re-exported for backward compatibility. Used by `qprint`.
- `paulis/symplectic.py` — `PauliSumXZ`, a JAX-pytree dataclass representing Pauli sums via X/Z binary signatures; can convert from qiskit `SparsePauliOp`.
- `ground_locg.py` — single-vector matrix-free LOBPCG ground eigenpair solver (adapted from `jax.experimental.sparse.linalg.lobpcg_standard`).
- `sqd.py` — sample-based quantum diagonalization: builds a matrix-free projected Hamiltonian matvec from `PauliSumXZ` + bitstrings, solved with `ground_locg`. Supports JAX sharding; see "SQD and sharded states" below.
- `svsim.py` — JAX state-vector simulator with a deliberately tiny gate set (x, y, z, cz, rx, ry, rz, rzz); multi-device/multi-controller; `CircuitXZ` / `to_circuitxz` convert from qiskit circuits.
- `qprint.py` — pretty-printing/plotting of state vectors and operators (Pauli-basis decomposition via `paulis.general`).
- `math.py`, `_types.py` — misc math helpers and shared type aliases (`MatrixDimension`).

Dependency flow: `sqd` → (`paulis.symplectic`, `ground_locg`); `qprint` → (`paulis.general`, `_types`). Package version is read from installed metadata (`importlib.metadata`), so the package must be installed for `import rqutils` to work.

### SQD and sharded states

States are bit-packed `uint8` rows with an extra leading zero bit; fill-in rows are all 255, so the top bit of the first byte marks a fill-in row. `sqd()` pads `states_size` to a multiple of the mesh size, but it passes a numpy array to `run_sqd`; the sharded paths below are only taken when `run_sqd` is called under an explicit-axis mesh with `states_p` sharded along axis 0.

`uniquify_states` and `get_xsource` / `get_xsources` dispatch on the sharding of their input (`_states_sharding_axes`), so there are two implementations of each:

- Unsharded: a single `lax.sort` over the whole array. GPU `lax.sort` in stable mode cannot handle more than 2^31-1 elements, which is the reason for the sharded versions.
- Sharded (`_uniquify_states_sharded`, `_get_xsources_sharded`): `shard_map` plus a ring of `ppermute`s, with each sort covering only one or a few shards. Both use the same trick: concatenate remote and local rows, stable-sort, and look for equal adjacent keys.

Things that are easy to get wrong:

- Sharded `uniquify_states` output is sharded and **not globally sorted**: each shard is sorted with its own fill-in rows at its end, so valid rows are not a prefix of the array. Select valid rows with a mask on the first byte (as `sqd()` does), not by `[:subspace_dim]`. `states_size` must be divisible by the number of shards, and `return_indices=True` always uses the unsharded path.
- Sharded `get_xsource(s)` only needs the rows to be unique; it does not need them sorted. It returns int32 global indices (`-1` for no source or fill-in), so the number of states must stay below 2^31.
- `SQDOptions.xsource_bundle` (`bundle` in `get_xsource(s)`) is the number `c` of remote shards compared with the local shard per step; it is a compile-time constant and must divide the number of shards. Larger `c` means fewer sorts but proportionally more memory, and a sort of `(c + 1) * m` rows must stay under the backend limit.
- With `cache_strategy[0] > 0`, `get_xsources` runs the ring of transfers once for all X signatures. The non-cached strategies (`cache_strategy[0] == 0`) call `get_xsource` once per signature inside each matvec and are not meant for performance-critical use.
- Inside `shard_map`, loop carries must be device-varying: initialize them from the local shard (e.g. `jnp.full_like(local[:, 0], ...)`), or the `fori_loop` fails with a type mismatch.

## Conventions

- Every source file carries the MIT license header (ICEPP, The University of Tokyo).
