from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from pathlib import Path

from ase import Atoms
from ase.io import write

from gsfe_agent.cluster import render_lsf_script
from gsfe_agent.contacts import inspect_close_contacts
from gsfe_agent.convergence import compare_convergence, write_convergence_report
from gsfe_agent.mace_eval import has_usable_existing_result
from gsfe_agent.parser import read_energy_from_mace_json
from gsfe_agent.quality import inspect_mace_results, write_quality_report
from gsfe_agent.sizing import recommend_slab_size


class AutomaticSizingTest(unittest.TestCase):
    def test_recommends_repeats_and_auxiliary_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            infile = Path(tmp) / "POSCAR"
            atoms = Atoms(
                "Si2",
                scaled_positions=[(0, 0, 0), (0.25, 0.25, 0.25)],
                cell=[4.0, 4.0, 4.0],
                pbc=True,
            )
            write(infile, atoms, format="vasp", direct=True, vasp5=True)

            result = recommend_slab_size(
                infile,
                hkl=[0, 0, 1],
                uvw=[1, 0, 0],
                target_inplane_A=9.0,
                target_slab_A=9.0,
            )

            self.assertEqual(result.slab_repeat, [3, 3])
            self.assertEqual(result.slab_normal_repeat, 3)
            self.assertEqual(result.slab_normal_uvw, [0, 0, 1])
            self.assertEqual(result.estimated_atoms, 54)
            self.assertAlmostEqual(result.final_d1_length_A, 12.0)
            self.assertAlmostEqual(result.final_d2_length_A, 12.0)

    def test_accepts_cif_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            infile = Path(tmp) / "structure.cif"
            atoms = Atoms("Cu", positions=[(0, 0, 0)], cell=[3.6, 3.6, 3.6], pbc=True)
            write(infile, atoms)
            result = recommend_slab_size(
                infile,
                hkl=[0, 0, 1],
                uvw=[1, 0, 0],
                uvw2=[0, 1, 0],
                target_inplane_A=7.0,
                target_slab_A=7.0,
            )
            self.assertEqual(result.slab_repeat, [2, 2])


class ContactQualityTest(unittest.TestCase):
    def test_radius_normalized_contact_grades_and_interface(self):
        pass_atoms = Atoms("H2", positions=[(0, 0, 0), (0.60, 0, 0)], cell=[10, 10, 10])
        warning_atoms = Atoms("H2", positions=[(0, 0, 0), (0.40, 0, 0)], cell=[10, 10, 10])
        fail_atoms = Atoms("H2", positions=[(0, 0, 0), (0.20, 0, 0)], cell=[10, 10, 10])

        self.assertEqual(inspect_close_contacts(pass_atoms)["severity"], "PASS")
        warning = inspect_close_contacts(
            warning_atoms, top_mask=[False, True]
        )
        self.assertEqual(warning["severity"], "WARNING")
        self.assertTrue(warning["pairs"][0]["interface_pair"])
        extreme = inspect_close_contacts(fail_atoms)
        self.assertEqual(extreme["severity"], "WARNING")
        self.assertGreater(extreme["n_extreme_pairs"], 0)


class QualityReportTest(unittest.TestCase):
    def _write_result(self, directory: Path, *, energy: float, converged: bool) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "ok": converged,
            "status": "relaxed" if converged else "not_converged",
            "energy_eV": energy,
            "relax": True,
            "converged": converged,
            "natoms": 8,
            "formula": "Si8",
            "constraint_interpretation": "cartesian",
            "constraint_mode": "forced_cartesian",
            "nsteps": 12,
            "max_force_eV_A": 0.04,
        }
        (directory / "mace_energy.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_complete_path_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "path_points.dat").write_text(
                "# idx u dx dy dz\n0 0.0 0 0 0\n1 1.0 1 0 0\n",
                encoding="utf-8",
            )
            (root / "meta.txt").write_text(
                "# fault_area_A2=20.0\n# n_fault=1\n", encoding="utf-8"
            )
            self._write_result(root / "000", energy=-10.0, converged=True)
            self._write_result(root / "001", energy=-9.99, converged=True)

            report = inspect_mace_results(root)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["valid_points"], 2)
            json_path, markdown_path = write_quality_report(report, root)
            self.assertTrue(json_path.exists())
            self.assertTrue(markdown_path.exists())

    def test_nonconverged_result_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "path_points.dat").write_text(
                "# idx u dx dy dz\n0 0.0 0 0 0\n1 1.0 1 0 0\n",
                encoding="utf-8",
            )
            (root / "meta.txt").write_text(
                "# fault_area_A2=20.0\n# n_fault=1\n", encoding="utf-8"
            )
            self._write_result(root / "000", energy=-10.0, converged=True)
            self._write_result(root / "001", energy=-9.0, converged=False)

            report = inspect_mace_results(root)
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(report["valid_points"], 1)
            self.assertIsNone(read_energy_from_mace_json(root / "001" / "mace_energy.json"))

    def test_legacy_contact_failure_is_reclassified_as_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "path_points.dat").write_text(
                "# idx u dx dy dz\n0 0.0 0 0 0\n1 1.0 1 0 0\n",
                encoding="utf-8",
            )
            (root / "meta.txt").write_text(
                "# fault_area_A2=20.0\n# n_fault=1\n# interface_clearance_A=0.2\n",
                encoding="utf-8",
            )
            (root / "contact_report.json").write_text(
                json.dumps(
                    {
                        "grade": "FAIL",
                        "n_warning_points": 0,
                        "n_fail_points": 1,
                        "points": [],
                    }
                ),
                encoding="utf-8",
            )
            self._write_result(root / "000", energy=-10.0, converged=True)
            self._write_result(root / "001", energy=-10.0, converged=True)

            report = inspect_mace_results(root)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["grade"], "WARNING")
            self.assertFalse(report["physical_failures"])


class ConvergenceReportTest(unittest.TestCase):
    def _write_case(self, root: Path, gamma_values: list[float]) -> None:
        root.mkdir(parents=True)
        (root / "path_points.dat").write_text(
            "# idx u dx dy dz\n"
            "0 0.0 0 0 0\n"
            "1 0.5 0.5 0 0\n"
            "2 1.0 1 0 0\n",
            encoding="utf-8",
        )
        (root / "meta.txt").write_text(
            "# fault_area_A2=20.0\n# n_fault=1\n"
            "# hkl=[1, 1, 1]\n# uvw=[1, 1, -2]\n",
            encoding="utf-8",
        )
        for index, gamma in enumerate(gamma_values):
            energy = -10.0 + gamma * 20.0 / 16.02176634
            directory = root / f"{index:03d}"
            directory.mkdir()
            payload = {
                "ok": True,
                "status": "relaxed",
                "energy_eV": energy,
                "relax": True,
                "converged": True,
                "natoms": 8,
                "formula": "Al8",
                "constraint_interpretation": "cartesian",
                "constraint_mode": "forced_cartesian",
            }
            (directory / "mace_energy.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )

    def test_compares_usf_and_isf_against_last_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            small = root / "small"
            reference = root / "reference"
            self._write_case(small, [0.0, 0.205, 0.052])
            self._write_case(reference, [0.0, 0.200, 0.050])

            report = compare_convergence([small, reference])
            self.assertEqual(report["status"], "PASS")
            self.assertTrue(report["cases"][0]["converged_to_reference"])
            paths = write_convergence_report(report, root / "report")
            self.assertTrue(paths["markdown"].exists())


class ResumeSafetyTest(unittest.TestCase):
    def test_changed_input_invalidates_existing_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model.pt"
            model.write_bytes(b"model")
            poscar = root / "POSCAR"
            poscar.write_text("first structure\n", encoding="utf-8")
            (root / "CONTCAR.mace").write_text("relaxed\n", encoding="utf-8")
            stat = model.stat()
            payload = {
                "ok": True,
                "energy_eV": -1.0,
                "relax": True,
                "converged": True,
                "constraint_interpretation": "cartesian",
                "model_path": str(model.resolve()),
                "model_size_bytes": stat.st_size,
                "model_mtime_ns": stat.st_mtime_ns,
                "default_dtype": "float32",
                "input_sha256": hashlib.sha256(poscar.read_bytes()).hexdigest(),
            }
            (root / "mace_energy.json").write_text(json.dumps(payload), encoding="utf-8")

            self.assertTrue(
                has_usable_existing_result(
                    root,
                    "mace_energy.json",
                    True,
                    "CONTCAR.mace",
                    "cartesian",
                    model,
                    "float32",
                )
            )
            poscar.write_text("changed structure\n", encoding="utf-8")
            self.assertFalse(
                has_usable_existing_result(
                    root,
                    "mace_energy.json",
                    True,
                    "CONTCAR.mace",
                    "cartesian",
                    model,
                    "float32",
                )
            )


class ClusterScriptTest(unittest.TestCase):
    def test_idle_gpu_wait_has_no_fixed_timeout(self):
        script = render_lsf_script(
            job_name="smoke",
            queue="normal",
            cores=4,
            compute_host="gpu11",
            remote_run_dir="/remote/run",
            remote_app_dir="/remote/app",
            env_activate="/env/activate",
            env_name="mace",
            lsf_profile="/lsf/profile",
            max_gpu_mem_mb=1000,
            max_gpu_util=10,
            wait_seconds=60,
            use_gpu=True,
        )
        self.assertIn("while true", script)
        self.assertNotIn("180", script)
        self.assertIn("mace-gsfe-run --config config.cluster.yaml", script)
        self.assertIn("#BSUB -n 4", script)
        self.assertIn('#BSUB -m "gpu11"', script)
        self.assertIn("source /env/activate mace", script)
        self.assertIn("nvidia-smi query failed", script)

    def test_cpu_job_does_not_probe_gpu(self):
        script = render_lsf_script(
            job_name="cpu_smoke",
            queue="normal",
            cores=4,
            compute_host=None,
            remote_run_dir="/remote/run",
            remote_app_dir="/remote/app",
            env_activate="/env/activate",
            env_name="mace",
            lsf_profile="/lsf/profile",
            max_gpu_mem_mb=1000,
            max_gpu_util=10,
            wait_seconds=60,
            use_gpu=False,
        )
        self.assertIn("CPU workflow selected", script)
        self.assertNotIn("nvidia-smi", script)


if __name__ == "__main__":
    unittest.main()
