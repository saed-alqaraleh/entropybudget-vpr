# Reproducibility

From a clean release directory, install the pinned CPU dependencies with Python 3.12 and run `python verify_all.py`. Use an environment outside the repository. The command validates the file inventory before copying the release into a temporary directory. It runs the original scorer, retrieval, timing and numerical analysis checks; then verifies chronology and frozen inputs, independently reproduces all 132 block-bootstrap rows and H2 bounds, and validates all 1,200 additional timing records. The original nine CSVs are checked byte-for-byte. The public v1.0.0 temperature replay uses a 1e-12 absolute entropy tolerance with exact ordering equality.

For a focused verification of the extended experiments and release integrity, run `python verify_all.py --extended-only`.

The stored-evidence tests require no GPU or image downloads. Exact CSV bytes are environment-sensitive: use Python 3.12 and pandas 2.2.3. The recorded GPU runtime is distinct from the CPU verification environment.

For the original per-stage verification commands, see the [README](../README.md#reproduce-the-stored-evidence). For the new runners and evidence, see [extended experiments](../extended/README.md).
