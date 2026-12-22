# Regression tests

These scripts compare the package with reference outputs of the original implementation. They
need the study data, which are not distributed with this repository; the cases are listed in a
separate JSON file (see `run_cases.py`).

- `criteria.py`: acceptance criteria per output (bitwise where the computation is deterministic,
  otherwise tolerances of about twice the run-to-run variation of the original code).
- `run_cases.py`: runs the package on prepared network inputs and checks the VDM, the corrected
  b0 and, optionally, the field map in Hz against the references.

Two suites are kept apart: the package itself (99th-percentile normalisation, compared with the
external-cohort outputs) and the in-domain test outputs, which are reproduced from the stored
normalised tensors.

The unit tests in `tests/` use synthetic data only.
