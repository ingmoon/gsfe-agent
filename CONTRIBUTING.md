# Contributing

1. Create a focused branch.
2. Keep scientific behavior changes separate from formatting-only changes.
3. Add or update tests for structure generation, constraints, normalization,
   restart behavior, or result validation.
4. Run the checks before opening a pull request:

```bash
python -m compileall -q gsfe_agent tests
python -m unittest discover -s tests -v
```

Do not commit MACE model files, VASP `POTCAR` files, calculation outputs,
licensed papers, or unpublished datasets.
