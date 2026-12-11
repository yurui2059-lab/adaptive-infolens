# Reproduction status and release provenance

This RC is a portable reconstruction from supplied archives, not the original Mac project. The earlier src/ files are exact copies of adaptive-infolens-review.zip; analysis scripts are exact copies of Phase 18 and Phase 19 evidence. The aggregate CSVs are exact copies of archived outputs. The static dashboard calculates Precision from frozen hits/denominators and uses archived paired interval and history tables. No model has been retrained in Phase 20.

The source project requires Python 3.12 with requirements.txt. Official files, versions and SHA256 are in data_sources.md. For archival base pipeline setup:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/adaptive-infolens-mpl
mkdir -p data/raw/onestop
# Download and verify the two files as documented in data_sources.md.
python src/prepare_data.py
python src/train_models.py
python src/evaluate_models.py
```

For exact late-phase replication, obtain the current **local** project source (including src/phase10_review.py and the latest src/ versions), frozen models/splits.json, Phase 10 direct model artifacts, frozen reports and Phase 15 hash manifest. Phase 18 loads pre-existing model files/reports rather than recreating them. Phase 19 scripts require compatible late-phase source and frozen split files. The present archive does not contain these artifacts or full data; the above commands have NOT been rerun end-to-end in this release. Do not overwrite existing frozen research files. Use an independent reproduction copy and compare archived hashes before any exact-reproduction claim.

The project team has authorized publication of this audited archival package; the full local research project remains outside this release. Run `python scripts/verify_release.py --out verification` for a locally reproducible archive-level check, and `python scripts/check_local_data.py` to validate official raw files when separately obtained. The manuscript remains private during peer review. Public demo can be static, independent of any raw data files or inference backend.
