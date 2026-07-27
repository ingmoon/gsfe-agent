# Cu FCC generation example

This example is intended to verify installation and slab generation. It does
not ship a MACE model or VASP `POTCAR`.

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
