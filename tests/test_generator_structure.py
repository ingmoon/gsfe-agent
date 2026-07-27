from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


HAS_ASE = importlib.util.find_spec("ase") is not None
HAS_YAML = importlib.util.find_spec("yaml") is not None


@unittest.skipUnless(HAS_ASE and HAS_YAML, "requires ase and PyYAML")
class SlabSingleFaultGenerationTest(unittest.TestCase):
    def test_slab_generation_uses_half_split_constraints(self):
        from ase import Atoms
        from ase.io import write

        from gsfe_agent.generator import _run_core

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            infile = root / "POSCAR"
            outdir = root / "out"

            atoms = Atoms(
                symbols=["Si", "Si"],
                scaled_positions=[(0.25, 0.25, 0.25), (0.75, 0.75, 0.75)],
                cell=[4.0, 4.0, 4.0],
                pbc=True,
            )
            write(infile, atoms, format="vasp", direct=True, vasp5=True)

            args = SimpleNamespace(
                infile=str(infile),
                outdir=str(outdir),
                repeat=[2, 2, 1],
                hkl=[0, 0, 1],
                uvw=[1, 0, 0],
                uvw2=[0, 1, 0],
                disp_mode="path",
                npoints=3,
                path_u_start=0.0,
                path_u_stop=1.0,
                grid_nx=2,
                grid_ny=2,
                include_endpoint=False,
                vacuum=10.0,
                relax_mode="normal",
                period="primitive",
                cut_rank=1,
                cut_mode="distinct",
                gap_tol=1e-8,
                dir_tol=1e-6,
                geometry_mode="slab_single_fault",
                n_fault_override=None,
                calculator_backend="vasp",
            )

            _run_core(args)

            meta = (outdir / "meta.txt").read_text(encoding="utf-8")
            self.assertIn("# geometry_mode=slab_single_fault", meta)
            self.assertIn("# n_fault=1", meta)
            self.assertIn("# fixed_layer_selector=normal_z_half", meta)
            self.assertIn("# top_atoms=4, fixed_atoms=4", meta)
            self.assertNotIn("fix_thickness", meta)

            poscar = (outdir / "000" / "POSCAR").read_text(encoding="utf-8")
            self.assertIn("Selective dynamics", poscar)
            self.assertIn("Cartesian", poscar)
            self.assertEqual(poscar.count("F F F"), 4)
            self.assertEqual(poscar.count("F F T"), 4)

            path_points = (outdir / "path_points.dat").read_text(encoding="utf-8")
            self.assertIn("   0   0.00000000", path_points)
            self.assertIn("   2   1.00000000", path_points)

    def test_slab_repeat_builds_integer_transform_for_shared_axes(self):
        from ase import Atoms
        from ase.io import write

        from gsfe_agent.generator import _run_core

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            infile = root / "POSCAR"
            outdir = root / "out"

            atoms = Atoms(
                symbols=["Si"],
                scaled_positions=[(0.0, 0.0, 0.0)],
                cell=[4.0, 4.0, 4.0],
                pbc=True,
            )
            write(infile, atoms, format="vasp", direct=True, vasp5=True)

            args = SimpleNamespace(
                infile=str(infile),
                outdir=str(outdir),
                repeat=[1, 1, 1],
                slab_repeat=[2, 3],
                slab_normal_repeat=2,
                slab_normal_uvw=[0, 0, 1],
                hkl=[0, 0, 1],
                uvw=[1, 1, 0],
                uvw2=[1, -1, 0],
                disp_mode="path",
                npoints=2,
                path_u_start=0.0,
                path_u_stop=1.0,
                grid_nx=2,
                grid_ny=2,
                include_endpoint=False,
                vacuum=10.0,
                relax_mode="normal",
                period="primitive",
                cut_rank=1,
                cut_mode="distinct",
                gap_tol=1e-8,
                dir_tol=1e-6,
                geometry_mode="slab_single_fault",
                slab_split_mode="normal_z_half",
                n_fault_override=None,
                calculator_backend="vasp",
            )

            _run_core(args)

            meta = (outdir / "meta.txt").read_text(encoding="utf-8")
            self.assertIn("# slab_repeat=[2, 3]", meta)
            self.assertIn("# slab_normal_uvw=[0, 0, 1]", meta)
            self.assertIn("# slab_transform_matrix=[[2, 2, 0], [3, -3, 0], [0, 0, -2]]", meta)
            self.assertIn("# fault_area_source=slab_a1_cross_a2", meta)


if __name__ == "__main__":
    unittest.main()
