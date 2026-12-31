"""Optional identity-supercell FC2 adapter. No force fitting or conductivity calculation."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .common import AnalysisError, _index_column, resolve, sha256


def primitive_inputs(config: dict, model: dict) -> tuple[Path, Path]:
    opts = model.get("primitive_fc2")
    if not isinstance(opts, dict) or opts.get("identity_supercell") is not True:
        raise AnalysisError("primitive_fc2 requires identity_supercell: true. Larger or compact "
                            "supercells require independently matched phonon_hdf5 data.")
    if model.get("phonon_hdf5") is not None:
        raise AnalysisError("Choose exactly one of primitive_fc2 and phonon_hdf5.")
    paths = [resolve(config, opts.get(k), f"primitive_fc2.{k}") for k in ("poscar", "force_constants")]
    for p in paths:
        if not p.is_file():
            raise AnalysisError(f"Missing harmonic input: {p}")
    return paths[0], paths[1]


def fc2_provider(config: dict, model: dict, summary: dict):
    """Return an on-demand (frequency, eigenvectors) function at the requested q.

    Coordinate order must be confirmed independently. A symbol check cannot
    identify a permutation of chemically equivalent elements.
    """
    poscar, fc = primitive_inputs(config, model)
    try:
        import h5py
        import phonopy
        from phonopy.file_IO import parse_FORCE_CONSTANTS
        from phonopy.interface.vasp import read_vasp
    except ImportError as exc:
        raise AnalysisError("The optional primitive_fc2 adapter needs pip install 'kappalens[fc2]'.") from exc
    try:
        unit = read_vasp(str(poscar))
        n = len(unit)
        if h5py.is_hdf5(fc):
            with h5py.File(fc, "r") as f:
                if "force_constants" not in f:
                    raise AnalysisError("FC2 HDF5 requires the force_constants dataset.")
                if "p2s_map" in f and not np.array_equal(f["p2s_map"][:], np.arange(n)):
                    raise AnalysisError("FC2 p2s_map is not the identity.")
                constants = f["force_constants"][:]
        else:
            constants = parse_FORCE_CONSTANTS(filename=str(fc))
        if (constants.shape != (n, n, 3, 3) or not np.isrealobj(constants)
                or not np.isfinite(constants).all()):
            raise AnalysisError("Expected finite, full identity-cell FC2 with shape (N, N, 3, 3).")
        if not np.allclose(constants, constants.transpose(1, 0, 3, 2), rtol=1e-6, atol=1e-7):
            raise AnalysisError("FC2 exchange symmetry is violated. Check units, order and force fitting.")
        atom_map = resolve(config, model.get("atom_map"), "atom_map")
        with atom_map.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            key = _index_column(reader.fieldnames, atom_map)
            rows = sorted(reader, key=lambda r: int(r[key]))
        if len(rows) != n or [r["element"].strip() for r in rows] != list(unit.symbols):
            raise AnalysisError("POSCAR symbols/order differ from the primitive atom map.")
        ph = phonopy.Phonopy(unit, supercell_matrix=np.eye(3, dtype=int),
                             primitive_matrix=np.eye(3), is_symmetry=False)
        delta = ph.primitive.scaled_positions - unit.scaled_positions
        if (not np.allclose(delta, np.rint(delta), rtol=0, atol=1e-9)
                or list(ph.primitive.symbols) != list(unit.symbols)):
            raise AnalysisError("Phonopy changed the supplied primitive order.")
        ph.force_constants = np.ascontiguousarray(constants, dtype=float)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise AnalysisError(f"Cannot reconstruct primitive FC2 eigenvectors: {exc}") from exc

    summary["input_sha256"].update(poscar=sha256(poscar), force_constants=sha256(fc))
    summary["primitive_fc2"] = {
        "poscar": str(poscar), "force_constants": str(fc), "identity_supercell": True,
        "phonopy_version": phonopy.__version__, "nac": False, "units": "eV/angstrom^2",
    }

    def at(q):
        try:
            result = ph.run_qpoints(np.asarray(q, dtype=float)[None, :], with_eigenvectors=True)
            return result.frequencies[0], result.eigenvectors[0]
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            raise AnalysisError(f"Cannot diagonalize FC2 at q={q}: {exc}") from exc

    return at
