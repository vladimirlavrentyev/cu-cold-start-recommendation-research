# Reported experimental aggregates, 2026-12-08

These are user-reported results of completed Colab runs, imported for the paper PDF. They are not new runs, synthetic fixtures, or unrounded primary predictions. `provenance.json` records source hashes, scope and precision. Ratios are used unless a column ends in `_pct`; the train-size table preserves the printed percentages, with RMSE in rating units.

- `fanp_and_controls.csv`: FANP/FANP-M and train-only simple controls, one training seed; 10 inference repeats for neural models.
- `fanp_selection.csv`: zero-indexed checkpoint selections.
- `accepted_tanp_movielens.csv`: accepted corrected-clustering TaNP checkpoint, seed2020.
- `group_transfer_mean_metrics.csv`: 3 training-seed means/SD for four arms and five support sizes.
- `group_transfer_effects_support20.csv`: paired effects and conditional user-bootstrap intervals after seed averaging. Fractions are ratios; effect values are in metric units, not pp.
- `movielens_train_size.csv` and `train_size_inference.json`: train30 versus train40 with the same validation/test40 episodes; one training seed, more updates at equal epochs.
- `movielens_embedding_history.csv`: earlier protocol grid; distinguish own test760/test656 from the common test656.
- `movielens_year.csv`, `movielens_cluster_fix.csv`: separate one-seed controls.
- `lastfm_protocol_variants.csv`, `lastfm_protocols.csv`: LastFM protocol diagnostics. Different protocols are not directly comparable.
- `paper_reference_percent.csv`: published reference numbers, NOT results of this project.

Run `python scripts/render_reported_results.py` to recreate the generated paper tables and vector/raster figures. Then run `./scripts/build_paper.sh` to regenerate `paper/main.pdf` (requires a LaTeX installation with Cyrillic support, latexmk and BibTeX).

Full learning histories and individual-user predictions on Google Drive were not imported in this snapshot. No CDF, entropy histogram, learning curve or FANP diagnostic result is inferred from unavailable data. The separate FANP diagnostics notebook is ready, but its completed results have not yet been supplied.
