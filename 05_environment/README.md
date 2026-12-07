# Ubuntu environment and reproducibility

Run scripts on the controlled research server where `Z.csv`, `FC_seed12_BNA246_Z.csv`, `subregion_func_network_Yeo_updated.csv` and the relevant stage outputs are stored. Raw inputs and participant-level outputs must remain outside GitHub.

The current archived workflow contains Stages 01–05. Use the exact script version in `01_scripts/` and the matching run metadata in `02_results/`; do not substitute a different script with a similar filename. Before each new run, record Python, NumPy, pandas, SciPy, scikit-learn and statsmodels versions, OS/BLAS details, command-line arguments, random seeds and SHA-256 hashes of all inputs.

Example setup (adjust paths to the controlled server):

```bash
PROJECT=/data/mxf/Olfactory-FC-Study3-main
DATA=/data/mxf
cd "$PROJECT"
python3 -u 01_scripts/01_original66_6D/Ridge_Original66_vs_6D_ALL3.py --help
python3 -u 01_scripts/02_Yeo8_Ridge/Ridge_Yeo8_ALL3_M0M1_PERM1000.py --help
python3 -u 01_scripts/03_seed_ablation/Ridge_Yeo8_OLD_12seed_ablation.py --help
python3 -u 01_scripts/04_network_direction_ablation/Ridge_Yeo8_OLD_majority_seed_network_ablation.py --help
python3 -u 01_scripts/05_clinical_association/Ridge_Yeo8_OLD_clinical_associations_REVISED.py --help
```

The commands above only display each script’s supported arguments; they do not imply a new analysis run. Do not write absolute personal paths, credentials, subject identifiers or raw data into Git.
