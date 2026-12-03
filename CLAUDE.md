# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`rqutils` ("Random quantum utilities") is a small Python (>=3.12) library built with hatchling. Core deps: numpy, scipy, h5py, jax. Optional extras: `mpl`, `qutip`, `qiskit`, `cuda12`, `docs`. Qiskit imports are guarded (`try/except ImportError`), so modules must keep working without it.

## Commands

There is no test suite runner, linter config, or CI. Tests in `tests/` are Jupyter notebooks (`paulis.ipynb`, `qprint.ipynb`, `sqd.ipynb`) run manually; `examples/*.py` are runnable demos (`svsim.py`, `sqd.py`, `ground_locg_demo.py`).

```bash
pip install -e ".[mpl,qiskit,qutip,docs]"   # dev install
pre-commit run --all-files                   # only whitespace/EOF/yaml/large-file hooks
```

Docs (Sphinx, ReadTheDocs): API pages are auto-generated at build time by `sphinx-apidoc` (see `.readthedocs.yaml` `pre_build`), not committed. To build locally, run the same `sphinx-apidoc` command into `docs/source/apidoc`, delete `apidoc/rqutils.rst`, then `make -C docs html`.

## Architecture

Flat collection of mostly independent modules under `rqutils/`; documentation lives in each module's top-level docstring (RST, with `.. autofunction::`/`.. autoclass::` directives), which becomes the API page. New modules need an entry in the toctree in `docs/source/index.rst`.

- `paulis/general.py` — generalized Pauli (Gell-Mann) matrices for arbitrary dimensions. `rqutils.paulis.paulis` is re-exported for backward compatibility. Used by `qprint`.
- `paulis/symplectic.py` — `PauliSumXZ`, a JAX-pytree dataclass representing Pauli sums via X/Z binary signatures; can convert from qiskit `SparsePauliOp`.
- `ground_locg.py` — single-vector matrix-free LOBPCG ground eigenpair solver (adapted from `jax.experimental.sparse.linalg.lobpcg_standard`).
- `sqd.py` — sample-based quantum diagonalization: builds a matrix-free projected Hamiltonian matvec from `PauliSumXZ` + bitstrings, solved with `ground_locg`. Supports JAX sharding.
- `svsim.py` — JAX state-vector simulator with a deliberately tiny gate set (x, y, z, cz, rx, ry, rz, rzz); multi-device/multi-controller; `CircuitXZ` / `to_circuitxz` convert from qiskit circuits.
- `qprint.py` — pretty-printing/plotting of state vectors and operators (Pauli-basis decomposition via `paulis.general`).
- `math.py`, `_types.py` — misc math helpers and shared type aliases (`MatrixDimension`).

Dependency flow: `sqd` → (`paulis.symplectic`, `ground_locg`); `qprint` → (`paulis.general`, `_types`). Package version is read from installed metadata (`importlib.metadata`), so the package must be installed for `import rqutils` to work.

## Conventions

- Every source file carries the MIT license header (ICEPP, The University of Tokyo).
