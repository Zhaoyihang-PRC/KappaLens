"""Small, deterministic fixtures. No external files or force calculations."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import h5py
except ImportError:
    h5py = None
try:
    import phonopy
except ImportError:
    phonopy = None

from kappalens.bands import characterize
from kappalens.common import AnalysisError, sha256
from kappalens.compare import compare_models
from kappalens.modes import _closes, analyze_modes


class BandsTests(unittest.TestCase):
    def setUp(self):
        self.axes = {"u": np.array([1., 0., 0.]), "v": np.array([0., 1., 0.])}
        self.options = {"directions": ["u", "v"], "edges_thz": [2, 4, 10]}
        self.freq = np.array([[-1., 1., 2.], [1., 2., 3.]])
        self.weights = np.array([1, 2])
        self.groups = {"a": np.array([[0., .5, .9], [.1, .5, .8]])}
        self.groups["b"] = 1 - self.groups["a"]
        self.mk = np.zeros((2, 3, 6))
        self.mk[:, :, 0] = [[0, 1, 2], [4, 2, 6]]
        self.mk[:, :, 1] = self.mk[:, :, 0] * 3
        self.gamma = np.array([[0., 1., .1], [.2, .2, .3]])
        gv = np.zeros_like(self.mk)
        gv[:, :, :2] = self.weights[:, None, None] * 4
        self.kh = {"heat_capacity": np.ones((1, 2, 3)), "gv_by_gv": gv,
                   "kappa_unit_conversion": np.array(1.)}

    def get(self):
        return characterize(self.options, self.axes, self.kh, 0, self.mk, self.freq,
                            self.weights, self.groups, self.gamma)

    def test_star_multiplicity_and_threshold(self):
        info, rows = self.get()
        self.assertAlmostEqual(info["retained_kappa_w_mk"], 10)
        self.assertEqual(info["excluded_weighted_count"], 1)
        row = rows[0]
        self.assertEqual(row["weighted_mode_count"], 8)
        self.assertEqual(row["above_weighted_count"], 3)
        self.assertAlmostEqual(row["above_fraction_kappa"], 8/15)
        self.assertAlmostEqual(row["projected_fraction_kappa"], 8.5/15)
        self.assertAlmostEqual(row["above_fraction_heat_capacity"], 3/8)
        self.assertAlmostEqual(row["above_fraction_fixed_1ps"], 3/8)
        self.assertAlmostEqual(row["fixed_1ps_w_mk"], 2*np.pi*32/3)
        self.assertAlmostEqual(row["above_v_rms_m_s"], 200.)
        self.assertAlmostEqual(row["other_v_rms_m_s"], 200.)
        self.assertAlmostEqual(row["gamma_ge_frequency_fraction_kappa"], 1/15)
        self.assertAlmostEqual(rows[0]["projected_w_mk"] + rows[1]["projected_w_mk"], 10)

    def test_windows_are_disjoint_and_empty_bins_stay_missing(self):
        _, rows = self.get()
        bins = rows[2::2]
        self.assertEqual([r["weighted_mode_count"] for r in bins], [3, 5, 0, 0])
        self.assertAlmostEqual(sum(r["window_fraction_kappa"] for r in bins), 1)
        self.assertIsNone(bins[-1]["above_fraction_kappa"])
        self.assertIsNone(bins[-1]["above_v_rms_m_s"])

    def test_missing_optional_datasets(self):
        self.kh = {}
        self.gamma = None
        info, rows = self.get()
        self.assertFalse(info["velocity_available"])
        for key in ("fixed_1ps_w_mk", "above_v_rms_m_s", "above_fraction_heat_capacity",
                    "gamma_ge_frequency_fraction_kappa"):
            self.assertIsNone(rows[0][key])

    def test_reject_invalid_options(self):
        for opts in ({"edges_thz": [3, 1]}, {"threshold": float("nan")}, {"minimum_thz": -1},
                     {"directions": ["u", "u"]}, {"directions": ["missing"]}):
            with self.subTest(opts=opts), self.assertRaises(AnalysisError):
                self.options = dict({"directions": ["u"]}, **opts)
                self.get()

    def test_reject_nonfinite_optional_arrays(self):
        self.kh["heat_capacity"][0, 0, 0] = np.nan
        with self.assertRaises(AnalysisError):
            self.get()

    def test_cancellation_is_not_an_absolute_tolerance(self):
        self.assertTrue(_closes(1e-17, 0., 1.))
        self.assertFalse(_closes(0., 2e-8, 0.))
        self.assertFalse(_closes(2e-8, 0., 2e-8))


@unittest.skipUnless(h5py, "requires h5py")
class ReaderTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.p = Path(t.name)
        self.cfg = {"_base": self.p, "mode_bands": {"directions": ["x"], "edges_thz": [3]}}
        self.model = {"name": "demo", "atom_map": "atoms.csv", "groups_csv": "atoms.csv",
                      "phonon_hdf5": "vectors.h5", "kappa_hdf5": "k.h5", "directions_cart": {"x": [1, 0, 0]},
                      "primitive_order_matches_atom_map": True}
        (self.p / "atoms.csv").write_text("atom_index_1based,element,group\n1,C,core\n2,H,tip\n")
        self.freq = np.arange(1., 13.).reshape(2, 6)
        with h5py.File(self.p / "k.h5", "w") as f:
            f["mesh"] = [2, 1, 1]
            f["weight"] = [1., 1.]
            f["qpoint"] = [[0., 0., 0.], [.5, 0., 0.]]
            f["temperature"] = [300.]
            f["frequency"] = self.freq
            mk = np.zeros((1, 2, 6, 6))
            mk[:, :, :, 0] = 1e-8
            f["mode_kappa"] = mk
            f["kappa"] = mk.sum(axis=(1, 2)) / 2
        with h5py.File(self.p / "vectors.h5", "w") as f:
            f["mesh"] = [2, 1, 1]
            f["ir_grid_points"] = [1, 0]
            f["grid_address"] = [[0, 0, 0], [-1, 0, 0]]
            f["ir_grid_weights"] = [1, 1]
            f["frequency"] = self.freq
            f["eigenvector"] = np.tile(np.eye(6), (2, 1, 1))

    def analyze(self):
        return analyze_modes(self.cfg, self.model)

    def test_unsorted_ir_indices_and_small_signal(self):
        out = self.analyze()
        summary = json.loads((out / "summary.json").read_text())
        self.assertAlmostEqual(summary["mode_bands"]["retained_kappa_w_mk"], 6e-8, places=18)
        with (out / "mode_bands.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 6)
        self.assertIn("atom_map", summary["input_sha256"])

    def test_optional_table_digest_and_reuse(self):
        folder = self.analyze()
        csv_file = folder / "mode_bands.csv"
        meta = json.loads((folder / "summary.json").read_text())
        self.assertEqual(meta["mode_bands"]["csv_sha256"], sha256(csv_file))
        self.cfg.pop("mode_bands")
        self.analyze()
        self.assertFalse(csv_file.exists())

    def test_compare_fails_on_different_explicit_normalizations(self):
        self.model["normalization"] = "cell"
        self.analyze()
        other = dict(self.model, name="other", normalization="slab")
        analyze_modes(self.cfg, other)
        self.cfg["models"] = [self.model, other]
        with self.assertRaisesRegex(AnalysisError, "normalization"):
            compare_models(self.cfg, "modes")

    def test_zero_projection_of_a_small_signal_is_an_error(self):
        out = self.analyze()
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        with h5py.File(self.p / "k.h5", "r+") as f:
            f["mode_kappa"][...] = 0.
        with self.assertRaisesRegex(AnalysisError, "reconstruct"):
            self.analyze()
        self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_fails_on_invalid_ir_weight_length_and_missing_index(self):
        with h5py.File(self.p / "vectors.h5", "r+") as f:
            del f["ir_grid_weights"]
            f["ir_grid_weights"] = [2]
        with self.assertRaisesRegex(AnalysisError, "weights differ"):
            self.analyze()
        with h5py.File(self.p / "vectors.h5", "r+") as f:
            f["ir_grid_points"][1] = -1
        with self.assertRaisesRegex(AnalysisError, "grid indices"):
            self.analyze()

    def test_fail_closed_for_invalid_frequency_and_weight(self):
        with h5py.File(self.p / "vectors.h5", "r+") as f:
            f["frequency"][1, 1] = np.nan
        with self.assertRaisesRegex(AnalysisError, "frequencies"):
            self.analyze()
        with h5py.File(self.p / "k.h5", "r+") as f:
            f["weight"][:] = [1.1, 1.]
        with self.assertRaisesRegex(AnalysisError, "integer"):
            self.analyze()

    def test_ambiguous_input(self):
        self.model["primitive_fc2"] = {"identity_supercell": True}
        with self.assertRaisesRegex(AnalysisError, "exactly one"):
            self.analyze()

    @unittest.skipUnless(phonopy, "requires the optional fc2 dependencies")
    def test_identity_cell_adapter_both_formats(self):
        from phonopy.file_IO import write_FORCE_CONSTANTS
        from phonopy.interface.vasp import read_vasp
        structure = "cell\n1\n8 0 0\n0 8 0\n0 0 8\nC H\n1 1\nDirect\n0 0 0\n0.2 0 0\n"
        (self.p / "POSCAR").write_text(structure)
        cell = read_vasp(str(self.p / "POSCAR"))
        fc = np.zeros((2, 2, 3, 3))
        fc[0, 0] = fc[1, 1] = np.diag([1., 2., 3.])
        fc[0, 1] = fc[1, 0] = -fc[0, 0]
        ph = phonopy.Phonopy(cell, supercell_matrix=np.eye(3, dtype=int),
                             primitive_matrix=np.eye(3), is_symmetry=False)
        ph.force_constants = fc
        with h5py.File(self.p / "k.h5", "r+") as f:
            f["frequency"][:] = ph.run_qpoints(f["qpoint"][:]).frequencies
            f["mode_kappa"][0, :, :3, 0] = 0
            f["kappa"][0, 0] = 3e-8
        with h5py.File(self.p / "fc.h5", "w") as f:
            f["force_constants"] = fc
        write_FORCE_CONSTANTS(fc, filename=str(self.p / "FORCE_CONSTANTS"))
        self.model.pop("phonon_hdf5")
        opt = {"poscar": "POSCAR", "identity_supercell": True}
        self.model["primitive_fc2"] = opt
        for filename in ("fc.h5", "FORCE_CONSTANTS"):
            opt["force_constants"] = filename
            result = self.analyze()
            data = json.loads((result / "summary.json").read_text())
            self.assertLess(data["max_frequency_error_thz"], 2e-6)
            self.assertTrue(data["primitive_fc2"]["identity_supercell"])
        opt["identity_supercell"] = False
        with self.assertRaisesRegex(AnalysisError, "identity_supercell"):
            self.analyze()


if __name__ == "__main__":
    unittest.main()
