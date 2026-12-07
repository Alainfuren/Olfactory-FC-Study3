# Ubuntu run and version-control workflow

1. Set the controlled project and data directories.
2. Run `python3 -u <script> --help` and verify the input/output arguments before execution.
3. Use a new output directory for each changed script or input version; do not mix results from different runs.
4. Save a run metadata JSON with script SHA-256, input SHA-256, sample counts, parameters, random seeds and software versions.
5. Review output columns for participant IDs or participant-level records. Only aggregate outputs may be copied into `02_results/`.
6. Update the stage README, `CHANGELOG.md`, project status and archive manifest.
7. Commit only after the script and outputs have been checked against run metadata.

Current Stage 05 script: `01_scripts/05_clinical_association/Ridge_Yeo8_OLD_clinical_associations_REVISED.py`. Its supported arguments are documented by `--help`; the archived output is in `02_results/05_clinical_association/`.
