# Reported experimental aggregates, 2026-12-10

These are user-reported results of completed Colab runs, imported for the paper PDF. They are not new runs, synthetic fixtures, or unrounded primary predictions. `provenance.json` records source hashes, scope and precision. In the original neural snapshots, ratios are used unless a column ends in `_pct`; the train-size table preserves the printed percentages, with RMSE in rating units. Units for the newer algorithmic snapshots are listed separately below.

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

## Algorithmic snapshots added on 2026-12-10

The executed V1/V2/V3 notebooks returned by the user provide the following saved
HTML table outputs. Extraction preserves displayed precision, not unavailable
full-precision predictions. `algorithmic_provenance.json` records notebook SHA256,
cell/output locations and the limitation. No new training or bootstrap was run
while rewriting the article.

- `episode_composition.csv`: actual support/query sizes and labels.
- `lastfm_fixed_support_percent.csv`: earlier user-supplied nine-metric TaNP table; two-decimal percentages, epoch 146.
- `neural_paper_tables.csv`: published reference rows, not project scores.
- `algorithmic_main_support20.csv`: final algorithmic means and clustering SD;
  values are already in **percent**, including SD in percentage points.
- `algorithmic_contrasts_support20.csv`, `algorithmic_component_contrasts_support20.csv`,
  `algorithmic_schedule_fixed.csv`: paired differences/intervals in **percentage points**.
- `algorithmic_robustness_support20.csv`, `algorithmic_schedule_fixed_resplits.csv`:
  previously reported effects of additional user partitions in percentage points.
- `group_factorial_validation.csv`: validation score and seed SD in **metric units**.

`python scripts/render_prefinal_results.py` recreates the current manuscript's
numbered tables and two vector figures without training. The older renderer
remains available for archived figures but is no longer the paper build entry.
Use `./scripts/build_paper.sh` to render and compile the current article.

The data archive and individual prediction bundles are still needed to recompute
all paired statistics independently. Ellipsized DataFrame scope descriptions are
not treated as new primary metadata; the complete protocol is documented in code
and the manuscript.
