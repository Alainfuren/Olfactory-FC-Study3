# CHANGELOG — Research 3

## 2026-12-07 — Final five-stage archive (archive version 2026-12-07-final)

- Replaced the active result set with the final five-stage aggregate outputs for the current analysis run.
- Stage 01–04 results use the run inputs recorded in their metadata (`Z.csv` SHA-256 `89d3fdb4…68c58bd`).
- Stage 05 is the confirmed final 24-feature clinical-association script and its matching 15 aggregate output files. Script SHA-256: `1bd9a08d42f1715c6106d29c8c36a783267af8a2a9ec4eed3524841ffb2fa071`. The Stage 05 run metadata records the same script hash.
- Removed the superseded Stage 05 branch and the separate Stage 06 follow-up branch from the current repository tree.
- Rebuilt the project README, stage indexes, project status, archive manifest, checkpoint and handover entry.
- Kept only aggregate results, feature definitions and run metadata; excluded subject-level predictions, participant identifiers, aligned clinical rows, raw matrices and imaging data.

## Versioning rules

- Every script change receives a version identifier, modification date and concise change description.
- The exact source used for a run is linked by SHA-256 in its run metadata and archive manifest.
- Results are not overwritten by a different script/data run without an explicit versioned archive decision.
- A successful GitHub commit and post-commit verification are required before an archive update is considered complete.
