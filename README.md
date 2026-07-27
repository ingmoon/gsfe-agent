# GSFE Agent

GSFE Agent is a command-line workflow for generalized stacking-fault energy
(GSFE) calculations. It builds a single-fault slab for a user-specified slip
plane and direction, runs constrained MACE relaxation, validates every sampled
point, and produces a one-dimensional GSFE curve or two-dimensional gamma
surface.

> Status: research software, alpha release. Validate the generated geometry and
> the interatomic potential against an appropriate first-principles reference
> before drawing quantitative conclusions.

## Features

- CIF, POSCAR, CONTCAR, and other ASE-readable structure inputs
- one-dimensional slip paths and two-dimensional gamma surfaces
- automatic in-plane basis and slab-size recommendations
- single-fault slab construction with a selected internal interface
- Cartesian selective constraints for constrained MACE relaxation
- restart protection using structure hashes and model fingerprints
- completeness, convergence, endpoint-closure, and contact-quality reports
- optional LSF submission, idle-GPU selection, and result synchronization
- VASP input preparation and result parsing without distributing `POTCAR`

## Installation

Core structure generation and post-processing:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Include the MACE backend:

```bash
python -m pip install -e '.[mace]'
```

Conda environment files are also provided:

```bash
conda env create -f environment-mace.yml
conda activate gsfe-agent-mace
python -m pip install -e .
```

MACE model weights are not included. Obtain a model from its official source
and provide its local path with `--model-path`.

## Quick Start

Generate a Cu FCC `(111)[1 -1 0]` path without running MACE:

```bash
gsfe-agent mace-gsfe \
  --infile examples/cu_fcc/POSCAR \
  --outdir outputs/cu_fcc_111_generate_only \
  --hkl 1 1 1 \
  --uvw 1 -1 0 \
  --auto-size \
  --target-inplane 8 \
  --target-slab-thickness 10 \
  --npoints 5 \
  --generate-only
```

Run a relaxed 17-point MACE path:

```bash
gsfe-agent mace-gsfe \
  --infile structure.cif \
  --outdir outputs/material_path \
  --hkl 1 -1 0 \
  --uvw 1 1 0 \
  --auto-size \
  --npoints 17 \
  --model-path /path/to/model.model \
  --device cuda \
  --default-dtype float32 \
  --fmax 0.05 \
  --steps 1000
```

Typical outputs include `meta.txt`, `auto_size_report.json`,
`contact_report.json`, `quality_report.md`, `mace_gsfe.dat`, and
`mace_gsfe.png`.

## Two-Dimensional Gamma Surface

Provide two independent in-plane directions and grid dimensions:

```bash
gsfe-agent mace-gsfe \
  --infile structure.cif \
  --outdir outputs/material_grid \
  --hkl 1 -1 0 \
  --uvw 1 1 0 \
  --uvw2 0 0 1 \
  --slab-repeat 2 2 \
  --slab-normal-repeat 3 \
  --disp-mode grid \
  --grid-nx 16 \
  --grid-ny 16 \
  --model-path /path/to/model.model \
  --device cuda
```

## LSF Cluster Configuration

Cluster-specific paths are deliberately not hard-coded. Set them in the shell
or pass the equivalent CLI options:

```bash
export GSFE_CLUSTER_HOST=login.example.org
export GSFE_REMOTE_BASE=/shared/path/to/gsfe_runs
export GSFE_REMOTE_APP=/shared/path/to/gsfe_agent_app
export GSFE_LSF_QUEUE=normal
export GSFE_ENV_ACTIVATE=/path/to/conda/bin/activate
export GSFE_ENV_NAME=gsfe-agent-mace
export GSFE_LSF_PROFILE=/path/to/lsf/conf/profile.lsf
```

Then add `--cluster-host "$GSFE_CLUSTER_HOST"` to `mace-gsfe`. Query and
synchronize a submitted job with:

```bash
gsfe-agent cluster-status \
  --record outputs/material_path/cluster_job.json \
  --sync
```

The LSF helper checks GPU memory and utilization before selecting a device. It
does not provide scheduler-level GPU accounting; use your site's native GPU
resource request when available.

## VASP Workflow

The repository contains redistributable example templates but never a
`POTCAR`. Supply a `POTCAR` obtained under your own VASP license:

```bash
gsfe-agent run --config path/to/config.yaml
gsfe-agent prepare-vasp \
  --root outputs/material_path \
  --potcar /licensed/path/to/POTCAR
gsfe-agent submit --root outputs/material_path --scheduler lsf
gsfe-agent parse --root outputs/material_path
```

Review the packaged `INCAR`, `KPOINTS`, and LSF template for your material and
cluster before submission.

## Validation and Scope

The workflow checks whether the requested direction lies in the requested
plane, records the fault area and number of faults, rejects incomplete or
unconverged MACE result sets, and reports short contacts and endpoint closure.

These checks establish workflow consistency, not physical correctness. In
particular:

- the largest atomic-layer gap is not always the physically relevant slip plane;
- a straight crystallographic direction may miss a curved minimum-energy path;
- a converged MACE result is not automatically accurate relative to DFT;
- slab size, vacuum, sampling density, and model transferability require
  material-specific convergence tests.

Use `gsfe-agent convergence --help` to compare multiple one-dimensional size
tests, and use selected DFT points when quantitative accuracy is required.

## Testing

```bash
python -m compileall -q gsfe_agent tests
python -m unittest discover -s tests -v
```

## License

MIT. See [LICENSE](LICENSE).
