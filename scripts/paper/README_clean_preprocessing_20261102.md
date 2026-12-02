# OtiteNet: audited patient-grouped preprocessing (2026-11-02)

This is the **canonical preparation for the next experiments**. Earlier runs and their manifests remain historical artifacts. Nothing here launched training or changed the clinical source file `data/datasets/inference/classes.csv`.

## Sources for the next run

Historical train-only cohorts: Banque_Calaman_USA_2020_trie_CM (268), Banque_Comert_Turquie_2020_jpg (948), Banque_Viscaino_Chili_2020 (720), GMFUNL_jan2023 (15, 10 in five-class due to ambiguous labels). Québec: `inference`, 243 coded images in the binary and three-class tasks (242 in five-class). External train-only candidates: **68 DeepORL** after near-duplicate clustering, **7 perforation-CSOM** after one-frame-per-source-video policy.

The original 82 DeepORL are preserved; 14 highly related views were dropped from the candidate training manifest. This is a conservative regularization/overweighting choice, not a claim of patient identity. CSOM seven source-video IDs (`p6`, `p43`, `p91`, `p105`, `p115`, `p117`, `p121`) are **not confirmed unique patients**, and selected frames require clinical image-quality confirmation (especially `p117`).

Completely excluded as new external data: both TFS multiclass exports, `figshare_eardrum` (282/282 visual correspondences in the original Cömert Turkey cohort), and `zenodo_otomatch` (299/299 filename overlaps with Calaman USA, 298/299 byte-identical). Original source images remain unchanged.

## Three corrected patient-grouped tasks

Each task has **20 scenarios**: 4 rotating train/valid/test folds for each of 5 partition repetitions. The 243 Québec images are assigned by patient to roughly **50% training / 25% validation / 25% test**, with the exact Québec assignments identical across model modes, except for one five-class image excluded due to an unresolved subtype label. No Québec image is unused. Historical + external data are always train-only.

- Binary: `data/otitenet_clean_cv4x5_20261102_binary/`, **2,269 rows per scenario**, `Normal/NotNormal`.
- Three-class: `data/otitenet_clean_cv4x5_20261102_three/`, **2,269 rows**, `Normal/NotNormal/Wax`.
- Five-class: `data/otitenet_clean_cv4x5_20261102_five/`, **2,263 rows**, `Normal/Otitis/Perforation/Other/Wax`.

Source for Québec clinical rules: `data/perforation_v4_20261101/quebec_labels_corrected_for_cv4x5_20261102.csv`. Isolated tympanic retractions, local external otitis including moist external otitis, and eczema without other independent tympanic pathology are mapped according to the project clinical convention. Historical source labels are not overwritten. One source label in Québec five-class remains unknown and is excluded rather than imputed. Some decisions still warrant clinician review.

Use `src/otitenet/data/labels.py` to resolve the new task names to proper label schemes.

## How to reproduce and audit

The files below are in `scripts/paper/`:
- `audit_deeporl_csom_vs_historical_20261102.py` for exact/hash/perceptual comparison to the Québec and three historic cohorts; associated CSV and JSON reports in `data/perforation_v4_20261101/`.
- `deduplicate_deeporl_prepare_manifest_20261102.py` for the clustering and the final **75-row** `external_manifest_clean_cv4x5_20261102.csv`.
- `audit_tfs_cooccurrence_20261102.py` for cross-version TFS annotation comparisons.
- `prepare_otitenet_clean_cv4x5_20261102.py` produces the 20 scenario folders per task. **It intentionally refuses to overwrite an existing output folder.** A clean reproduction should use a fresh versioned destination, not delete an old run.
- `qa_otitenet_clean_cv4x5_20261102.py` confirms row counts, patient grouping, external-only train, and compatible labels between the three modes.

The CSV matching reports and source statuses are in the linked OtiteNet Google Sheet, with separate source tabs.

## What “Otitis + Perforation” in TFS does and does not mean

TFS1 provides mutually exclusive `Otitis_Media_Kronis`, `Otitis_Media_Supuratif_Kronik` or `normal_tm`. TFS2's own row annotations are likewise effectively exclusive between otitis and perforation (`perforated_tm` and/or `perforation_area`), with one conflicting Normal+Perforation row. **No source row in TFS1 or TFS2 has simultaneous positive Otitis and Perforation flags.**

However, **137 imported TFS1 images originally annotated Otitis** match a normalized source-image stem assigned Perforation by TFS2. These cross-version annotations explain why 136 TFS1 images appeared as `Perforation` in the **old** 5-class task; the other was excluded due to conflicting source annotations. There are also **59 source stems** with both otitis-labelled and perforation-labelled files *within TFS2 in different rows*. These data show an annotation conflict/revision across exports, **not confirmed simultaneous disease**. Clinical expert review would be required to use these as true Otitis+Perforation co-occurrences.

For example, `TFS_multiclass1!E323` / `com (296)` is Otitis in TFS1 and Perforation in TFS2, same source image, with one corresponding TFS2 variant. Original images are kept only for audit; TFS is excluded from the new training datasets.

## Model status

These are **preprocessed datasets only**, not newly trained or evaluated models. Do not compare old MCCs against future results without rerunning. The old experiment outputs, original images, original CSVs, and stopped queues were not altered.
