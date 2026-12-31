"""Project Phono3py's *intraband mode conductivity* onto chemical atom groups.

This is a mode-character attribution, not a microscopic group heat-current
measurement. In Phono3py's HDF5 layout, mode_kappa is already summed over the
q-star and must be divided by the total number of grid points. Consequently,
group weights from its representative q are valid only when chemical groups
are invariant under the q-star's crystal symmetries. We fail closed otherwise.
"""

from __future__ import annotations

import csv
import json
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from . import __version__
from .bands import characterize
from .primitive import fc2_provider
from .common import (AnalysisError, directions, load_groups, model_output,
                     resolve, sha256, voigt_projection, write_csv, write_json)


def _h5py():
    try:
        import h5py
    except ImportError as exc:
        raise AnalysisError("h5py is required for 'modes'. Install it in an isolated environment.") from exc
    return h5py


@contextmanager
def _open_data(path: Path):
    try:
        with _h5py().File(path, "r") as handle:
            yield handle
    except OSError as exc:
        raise AnalysisError(f"Cannot access HDF5 data: {exc}") from exc


def _int_array(data, name: str) -> np.ndarray:
    values = np.asarray(data)
    if values.dtype.kind not in "fiu" or not np.isfinite(values).all() or not np.all(values == np.rint(values)):
        raise AnalysisError(f"{name} requires finite integer values.")
    return values.astype(np.int64)


def _closes(actual, expected, absolute_mode_sum) -> bool:
    """Retain relative tolerance, with a cancellation allowance in the units of this sum."""
    scale = np.asarray(absolute_mode_sum)
    residual = np.abs(np.asarray(actual) - np.asarray(expected))
    limit = 2e-3 * np.abs(expected) + 1e-10 * scale
    return bool(np.all(np.isfinite(residual) & np.isfinite(limit) & (residual <= limit)))


def _matched_grid_points(kq: np.ndarray, pq: np.ndarray, tolerance: float) -> list[int]:
    """Match reduced q coordinates modulo reciprocal lattice translations."""
    if kq.ndim != 2 or kq.shape[1] != 3 or pq.ndim != 2 or pq.shape[1] != 3:
        raise AnalysisError("qpoint and grid_address must both have three coordinates.")
    used = set()
    indices = []
    for iq, q in enumerate(kq):
        delta = q[None, :] - pq
        delta -= np.rint(delta)
        norms = np.max(np.abs(delta), axis=1)
        candidates = [int(i) for i in np.where(norms < tolerance)[0] if int(i) not in used]
        if len(candidates) != 1:
            raise AnalysisError(f"q-point {iq} maps to {len(candidates)} unused phonon points; "
                                "check mesh, primitive cell and BZ boundary aliases.")
        indices.append(candidates[0])
        used.add(candidates[0])
    return indices


def _group_weights(eigenvectors: np.ndarray, groups: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Eigenvectors are columns; each row triplet is one primitive atom."""
    ev = np.asarray(eigenvectors)
    if not np.iscomplexobj(ev) and ev.ndim == 3 and ev.shape[-1] == 2:
        ev = ev[..., 0] + 1j * ev[..., 1]
    natoms = sum(len(ids) for ids in groups.values())
    if ev.shape != (3 * natoms, 3 * natoms):
        raise AnalysisError(f"Eigenvector shape {ev.shape} does not match {natoms} mapped atoms. "
                            "Check primitive-cell atom order and count.")
    squared = np.abs(ev.reshape(natoms, 3, 3 * natoms)) ** 2
    norm = squared.sum(axis=(0, 1))
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise AnalysisError("An eigenvector has a zero or non-finite norm.")
    result = {name: squared[ids].sum(axis=(0, 1)) / norm for name, ids in groups.items()}
    if not np.allclose(sum(result.values()), 1.0, atol=1e-8):
        raise AnalysisError("Group weights do not sum to 1; check the atom map.")
    return result


def _average_degenerate(weights: dict[str, np.ndarray], frequencies: np.ndarray,
                        tolerance: float) -> None:
    """Remove arbitrary eigenvector mixing inside numerically degenerate bands."""
    first = 0
    for i in range(1, len(frequencies) + 1):
        if i < len(frequencies) and abs(frequencies[i] - frequencies[i-1]) <= tolerance:
            continue
        if i - first > 1:
            for array in weights.values():
                array[first:i] = float(array[first:i].mean())
        first = i


def _phonon_indices(ph, mesh, kq, weights_q, qtol):
    required = ["eigenvector", "ir_grid_points", "grid_address", "mesh", "frequency"]
    missing = [key for key in required if key not in ph]
    if missing:
        raise AnalysisError(f"Missing HDF5 datasets: {', '.join(missing)}")
    if not np.array_equal(_int_array(ph["mesh"][:], "phonon mesh"), mesh):
        raise AnalysisError("Phonon and conductivity meshes differ.")
    ir = _int_array(ph["ir_grid_points"][:], "ir_grid_points")
    address = _int_array(ph["grid_address"][:], "grid_address")
    if (ir.shape != weights_q.shape or np.any(ir < 0) or len(np.unique(ir)) != len(ir)
            or address.ndim != 2 or address.shape[1] != 3
            or np.any(ir >= min(len(address), len(ph["frequency"]), len(ph["eigenvector"])))):
        raise AnalysisError("Invalid phonon grid indices or irreducible q count.")
    # NumPy permits arbitrary row order, unlike h5py fancy indexing.
    matching = _matched_grid_points(kq, address[ir] / mesh, qtol)
    if "ir_grid_weights" in ph:
        pw = _int_array(ph["ir_grid_weights"][:], "ir_grid_weights")
        if pw.shape != weights_q.shape or not np.array_equal(pw[matching], weights_q):
            raise AnalysisError("q-star weights differ between phonon and kappa files.")
    return ir[matching]


def analyze_modes(config: dict, model: dict) -> Path:
    groups = load_groups(config, model)
    axes = directions(model)
    if model.get("primitive_order_matches_atom_map") is not True:
        raise AnalysisError(f"{model['name']}: confirm primitive atom order in config with "
                            "'primitive_order_matches_atom_map': true. Count alone is insufficient.")
    kp = resolve(config, model.get("kappa_hdf5"), f"{model['name']}.kappa_hdf5")
    pp = None
    if "primitive_fc2" not in model:
        pp = resolve(config, model.get("phonon_hdf5"), f"{model['name']}.phonon_hdf5")
    for p in (kp, pp):
        if p is not None and not p.is_file():
            raise AnalysisError(f"Required HDF5 file not found: {p}")
    target_t = float(model.get("temperature_k", config.get("temperature_k", 300.0)))
    qtol = float(config.get("q_tolerance", 1e-6))
    ftol = float(config.get("frequency_tolerance_thz", 2e-6 if pp is None else 0.02))
    dtol = float(config.get("degeneracy_tolerance_thz", 1e-4))
    ttol = float(config.get("temperature_tolerance_k", 0.5))
    itol = float(config.get("imaginary_tolerance_thz", 0.1))
    if (not np.isfinite([target_t, qtol, ftol, dtol, ttol, itol]).all()
            or qtol <= 0 or min(target_t, ftol, dtol, ttol, itol) < 0):
        raise AnalysisError("Invalid target temperature or matching tolerances.")
    out = model_output(config, model, "modes")
    # A large primitive cell can produce millions of rows. Stream to a temporary
    # file, then publish it only after all consistency checks have passed.
    fields = ["model", "temperature_k", "direction", "q_index", "band_index_1based",
              "q_x", "q_y", "q_z", "q_star_weight", "frequency_thz", "gamma_thz",
              "mode_kappa_w_mk"]
    for group in groups:
        fields += [f"weight_{group}", f"projected_{group}_w_mk"]
    summary = {"model": model["name"], "analysis_version": __version__,
               "method": "intraband_mode_character_projection",
               "kappa_hdf5": str(kp),
               "input_sha256": {"kappa_hdf5": sha256(kp),
                                "atom_map": sha256(resolve(config, model["atom_map"], "atom_map")),
                                "groups_csv": sha256(resolve(config, model["groups_csv"], "groups_csv"))},
               "groups": {k: len(v) for k, v in groups.items()}, "directions": {},
               "tolerances": {"q": qtol, "frequency_thz": ftol, "degeneracy_thz": dtol,
                              "temperature_k": ttol, "imaginary_thz": itol}}
    if pp is not None:
        summary["phonon_hdf5"] = str(pp)
        summary["input_sha256"]["phonon_hdf5"] = sha256(pp)
    if "normalization" in model:
        if not isinstance(model["normalization"], str) or not model["normalization"].strip():
            raise AnalysisError("normalization must be a nonempty label.")
        summary["normalization"] = model["normalization"].strip()
    band_options = model.get("mode_bands", config.get("mode_bands"))
    with tempfile.TemporaryDirectory(dir=out, prefix=".projection-") as tmp:
        tmpdir = Path(tmp)
        with ExitStack() as stack:
            stream = stack.enter_context((tmpdir / "mode_projection.csv").open("w", newline="", encoding="utf-8"))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            kh = stack.enter_context(_open_data(kp))
            required = ["mode_kappa", "kappa", "weight", "qpoint", "frequency", "temperature", "mesh"]
            missing = [x for x in required if x not in kh]
            if missing:
                raise AnalysisError(f"Missing HDF5 datasets: {', '.join(missing)}")
            mesh = _int_array(kh["mesh"][:], "mesh")
            if mesh.shape != (3,) or np.any(mesh <= 0):
                raise AnalysisError("Expected a positive diagonal three-number mesh.")
            weights_q = _int_array(kh["weight"][:], "weight")
            if (weights_q.ndim != 1 or np.any(weights_q <= 0)
                    or weights_q.sum() != int(np.prod(mesh))):
                raise AnalysisError("Irreducible q weights do not cover the full mesh.")
            if np.any(weights_q > 1) and model.get("group_star_invariant") is not True:
                raise AnalysisError("mode_kappa contains q-star sums. Confirm all mapped atom groups "
                                    "are symmetry invariant and set 'group_star_invariant': true, "
                                    "or generate a full-grid output.")
            temps = np.asarray(kh["temperature"][:], dtype=float)
            if temps.ndim != 1 or temps.size == 0 or not np.all(np.isfinite(temps)):
                raise AnalysisError("Temperature dataset is empty or invalid.")
            tidx = int(np.argmin(np.abs(temps - target_t)))
            if np.count_nonzero(np.abs(temps - target_t) == abs(temps[tidx] - target_t)) != 1:
                raise AnalysisError("Requested temperature is ambiguous.")
            if abs(temps[tidx] - target_t) > ttol:
                raise AnalysisError(f"Requested {target_t} K not found; available values include "
                                    f"{temps[max(0,tidx-2):tidx+3].tolist()}")
            summary["temperature_k"] = float(temps[tidx])
            for key in ("mode_kappa", "kappa", "gamma"):
                if key in kh and (not kh[key].shape or kh[key].shape[0] != len(temps)):
                    raise AnalysisError(f"Unexpected {key} temperature dimension.")
            mk = np.asarray(kh["mode_kappa"][tidx], dtype=float)
            total_tensor = np.asarray(kh["kappa"][tidx], dtype=float)
            freq = np.asarray(kh["frequency"][:], dtype=float)
            kq = np.asarray(kh["qpoint"][:], dtype=float)
            if freq.ndim != 2 or not np.isfinite(total_tensor).all():
                raise AnalysisError("Invalid frequency shape or non-finite kappa.")
            n_q, n_band = freq.shape
            if weights_q.shape != (n_q,) or kq.shape != (n_q, 3) or not np.isfinite(kq).all():
                raise AnalysisError("Invalid q coordinates or weights.")
            addresses = np.rint(kq * mesh)
            if (np.max(np.abs(kq - addresses / mesh), initial=0.) > qtol
                    or len(np.unique(addresses % mesh, axis=0)) != n_q):
                raise AnalysisError("Expected distinct q points on an unshifted diagonal grid.")
            if n_q == 0 or not np.all(np.isfinite(freq)) or not np.all(np.isfinite(mk)):
                raise AnalysisError("Phonon frequency or mode_kappa data are empty or non-finite.")
            if mk.shape != (n_q, n_band, 6) or total_tensor.shape != (6,):
                raise AnalysisError("Unexpected mode_kappa/kappa shape; check the Phono3py version and calculation type.")
            if n_band != 3 * sum(len(v) for v in groups.values()):
                raise AnalysisError("Band count differs from 3 × mapped primitive atoms. Check primitive mapping.")
            if np.any(np.diff(freq, axis=1) < -dtol):
                raise AnalysisError("Frequency branches must be sorted before degeneracy averaging.")
            if np.min(freq) < -itol and model.get("allow_imaginary_modes") is not True:
                raise AnalysisError("Significant imaginary frequencies found; inspect structural stability first.")
            reconstructed = mk.sum(axis=(0, 1)) / weights_q.sum()
            magnitude = np.abs(mk).sum(axis=(0, 1)) / weights_q.sum()
            if not _closes(reconstructed, total_tensor, magnitude):
                raise AnalysisError("mode_kappa does not reconstruct kappa. This may be a Wigner/interband "
                                    "or incomplete-grid output; do not project it as the full conductivity. "
                                    f"Maximum difference: {np.max(np.abs(reconstructed-total_tensor)):.6g} W/mK")
            summary.update(mesh=mesh.tolist(), minimum_frequency_thz=float(np.min(freq)),
                           negative_below_tolerance_weighted=int(((freq < -itol) * weights_q[:, None]).sum()),
                           imaginary_override=model.get("allow_imaginary_modes") is True,
                           max_tensor_error_w_mk=float(np.max(np.abs(reconstructed - total_tensor))))
            if pp is not None:
                ph = stack.enter_context(_open_data(pp))
                indices = _phonon_indices(ph, mesh, kq, weights_q, qtol)
            else:
                at_q = fc2_provider(config, model, summary)
            group_arrays = {name: np.zeros((n_q, n_band), dtype=float) for name in groups}
            largest_error = 0.0
            for iq in range(n_q):
                if pp is not None:
                    row = indices[iq]
                    eig = np.asarray(ph["eigenvector"][row])
                    pfreq = np.asarray(ph["frequency"][row], dtype=float)
                else:
                    pfreq, eig = at_q(kq[iq])
                if pfreq.shape != (n_band,) or not np.isfinite(pfreq).all():
                    raise AnalysisError(f"Invalid phonon frequencies at q-point {iq}.")
                largest_error = max(largest_error, float(np.max(np.abs(pfreq - freq[iq]))))
                if largest_error > ftol:
                    raise AnalysisError(f"Phonon frequencies/branch order do not match at q-point {iq}.")
                gw = _group_weights(eig, groups)
                _average_degenerate(gw, freq[iq], dtol)
                for group, arr in gw.items():
                    group_arrays[group][iq] = arr
            if not np.allclose(sum(group_arrays.values()), 1.0, atol=1e-8):
                raise AnalysisError("Projected group weights failed the sum check.")

            gamma = np.asarray(kh["gamma"][tidx], dtype=float) if "gamma" in kh else None
            if gamma is not None and (gamma.shape != (n_q, n_band)
                                      or not np.isfinite(gamma).all() or np.any(gamma < 0)):
                raise AnalysisError("Invalid gamma array.")
            summary["max_frequency_error_thz"] = largest_error
            if band_options is not None:
                meta, band_rows = characterize(band_options, axes, kh, tidx, mk, freq, weights_q,
                                               group_arrays, gamma)
                summary["mode_bands"] = meta
                write_csv(tmpdir / "mode_bands.csv", list(band_rows[0]), band_rows)
                meta["csv_sha256"] = sha256(tmpdir / "mode_bands.csv")
            for direction, unit in axes.items():
                mode_values = voigt_projection(mk, unit) / weights_q.sum()
                expected = float(voigt_projection(total_tensor, unit))
                group_totals = {g: float(np.sum(w * mode_values)) for g, w in group_arrays.items()}
                if not _closes(sum(group_totals.values()), expected, np.abs(mode_values).sum()):
                    raise AnalysisError(f"{direction}: group projection does not sum to original kappa.")
                summary["directions"][direction] = {"direction_cart_unit": unit.tolist(),
                                                     "kappa_intraband_w_mk": expected,
                                                     "projected_w_mk": group_totals}
                for iq in range(n_q):
                    for band in range(n_band):
                        row = {"model": model["name"], "temperature_k": float(temps[tidx]),
                               "direction": direction, "q_index": iq, "band_index_1based": band + 1,
                               "q_x": float(kq[iq, 0]), "q_y": float(kq[iq, 1]), "q_z": float(kq[iq, 2]),
                               "q_star_weight": int(weights_q[iq]), "frequency_thz": float(freq[iq, band]),
                               "gamma_thz": float(gamma[iq, band]) if gamma is not None else "",
                               "mode_kappa_w_mk": float(mode_values[iq, band])}
                        for group, w in group_arrays.items():
                            row[f"weight_{group}"] = float(w[iq, band])
                            row[f"projected_{group}_w_mk"] = float(w[iq, band] * mode_values[iq, band])
                        writer.writerow(row)
        write_json(tmpdir / "summary.json", summary)
        (tmpdir / "mode_projection.csv").replace(out / "mode_projection.csv")
        if band_options is not None:
            (tmpdir / "mode_bands.csv").replace(out / "mode_bands.csv")
        elif (out / "mode_bands.csv").is_file() and (out / "summary.json").is_file():
            # Remove a prior generated optional table only when the old summary identifies it.
            try:
                prior = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                prior = None
            if (isinstance(prior, dict) and isinstance(prior.get("mode_bands"), dict)
                    and prior["mode_bands"].get("csv_sha256") == sha256(out / "mode_bands.csv")):
                (out / "mode_bands.csv").unlink()
        (tmpdir / "summary.json").replace(out / "summary.json")
    return out
