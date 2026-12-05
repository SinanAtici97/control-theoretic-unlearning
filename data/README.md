# Data lists

This folder contains small files only; the images themselves are not included. Obtain the images from the
Aerial vehicle detection dataset (llpukojluct, 2022), Kaggle:
<https://www.kaggle.com/datasets/llpukojluct/aerial-vehicle-detection-dataset>.
All paths are relative to the data root (the `aerial_data_split` folder) and use forward slashes,
for example `train/airplane/AIRPLANE_000001.png`. Class labels are `0` airplane, `1` drone, `2` helicopter.

## `splits/`

| File | Content |
|---|---|
| `train.csv`, `val.csv`, `test.csv` | Files of the train (14,210), validation (3,044) and test (3,048) split. Columns: `split`, `class`, `relative_path`. Rows are in class order (airplane, drone, helicopter) and sorted by file name within each class. |
| `seeds/<scenario>_s<seed>.json` | Partition of the training split for one (scenario, seed) pair (53 files). |

Per-seed files. Scenarios are `subset` (20% of the drone class forgotten), `class` (the whole drone class
forgotten) and `class_heli` (the whole helicopter class forgotten). Seed 0 is used only for the GA+PSO gain
tuning; seeds 42-51 and 52-61 are the evaluation seeds. The files contain no paths. All lists hold
**zero-based positions in the training file list of `train.csv`** (row number in `train.csv` minus one, i.e.
the order class by class, then sorted by file name, which is also the `idx` column of
`duplicates/train_md5.csv`). Keys:

| Key | Meaning |
|---|---|
| `scenario`, `seed`, `forget_class`, `forget_class_idx`, `forget_ratio` | Definition of the scenario. |
| `train_fingerprint` | SHA-1 prefix of the training file list (file name and label); the code refuses to load a partition whose fingerprint differs from the local training list. |
| `forget`, `retain` | Training images to forget and to retain. |
| `monitor_forget`, `monitor_retain` | Monitoring split: the only data the controller observes during unlearning (subset of `forget` / `retain`). |
| `report_forget`, `report_retain` | Report split: complement of the monitoring split, used for the reported results. |
| `fisher_forget`, `fisher_retain` | Fixed-size subsets (512 each) used for the Fisher information. |

To reuse these partitions, copy `seeds/*.json` into `$REV_OUT/splits/` (default `rev_results/splits/`; the location where the code looks for them).

## `duplicates/`

Byte-identical (MD5) and near-duplicate (perceptual-hash, feature-cosine) analysis of the splits (Section 4.10).
All files are in English; the column names are the ones written by the analysis scripts. The only translated text is the
`note` cell in `test_flag_definitions.csv`.

| File | Content | Columns |
|---|---|---|
| `train_md5.csv` | MD5 of every training file (input of the within-split duplicate groups). | `idx` (position in the training list), `path`, `label`, `md5` |
| `md5_pairs_train_test.csv`, `md5_pairs_train_val.csv`, `md5_pairs_val_test.csv` | Byte-identical pairs across two splits. | `split_a`, `path_a`, `class_a`, `split_b`, `path_b`, `class_b`, `same_label` |
| `md5_counts.csv` | Number of byte-identical pairs between (`between`) and within (`within`) splits. | `kind`, `split_a`, `split_b`, `n_pairs`, `n_b_imgs_with_dup`, `n_a_imgs_with_dup`, `pairs_same_label`, `pairs_label_conflict` |
| `md5_class_distribution.csv` | Class distribution of the images with a byte-identical twin. | `set`, `airplane`, `drone`, `helicopter`, `total` |
| `trainmd5_groups_vs_splits.csv` | For each (scenario, seed): how the byte-identical groups of the training split fall on the forget/retain and monitoring/report partitions. | `scenario`, `seed`, `n_groups`, `n_images`, `label_conflict_groups`, `cross_monitor_report`, `cross_forget_retain`, `cross_forget_monitor_report`, `cross_retain_monitor_report`, `groups_with_any_forget`, `report_retain_imgs_with_monitor_retain_twin`, `report_imgs_with_monitor_twin`, `report_forget_imgs_with_monitor_forget_twin`, `n_report_forget`, `n_report_retain` |
| `trainmd5_groups_vs_splits_summary.csv` | The same, summarized per scenario (mean, min, max over seeds). | `scenario`, `<column>_mean`, `<column>_min`, `<column>_max` |
| `pairs_phash_<a>_<b>_le0.csv` | Pairs of images in two splits with perceptual-hash (DCT pHash, 64 bit) Hamming distance 0. | `query_split`, `query_path`, `query_class`, `ref_split`, `ref_path`, `ref_class`, `hamming` |
| `pairs_dhash_<a>_<b>_le0.csv`, `pairs_dhash_<a>_<b>_le4.csv` | Same for dHash with Hamming distance 0 and at most 4. | same as above |
| `hash_counts.csv` | Number of pairs and affected images per split pair, hash and threshold (0, 4, 8). | `hash`, `ref`, `query`, `thr`, `n_pairs`, `n_query_imgs`, `n_ref_imgs`, `n_query`, `frac_query` |
| `test_flags.csv` | Near-duplicate flags of each test image under the seven definitions A-G. | `path`, `label`, `cos_nn`, `cos_nn_train`, `phash_min`, `phash_nn_train`, `dhash_min`, `exact_md5_in_train`, then one boolean column per definition |
| `test_flag_counts.csv`, `test_flag_definitions.csv` | Number of flagged and remaining ("clean") test images per definition. | `definition`, `n_flagged`, `frac`/`frac_flagged`, `flagged_drone`, `flagged_other`, `n_clean`, `clean_drone`, `clean_other` (the definitions file also has `n_test` and `note`) |

Column notes.

- `cos_nn`: highest cosine similarity of the image's backbone feature to any training image (the reference is the training split only);
  `cos_nn_train`: file of the nearest training image; `phash_min`, `dhash_min`: smallest Hamming distance to a training image
  (`phash_nn_train`: the corresponding file).
- Definitions: A `phash<=4 or cos>=0.98`, B `phash<=8 or cos>=0.95`, C `phash==0 or cos>=0.99`,
  D `phash<=4 and cos>=0.98`, E `phash==0 and cos>=0.98`, F `md5_dup_in_train`, G `F or (dhash==0 and cos>=0.99)`.
- In `md5_counts.csv`, for `within` rows `n_a_imgs_with_dup` is the number of duplicate groups, `n_b_imgs_with_dup` the number of images in duplicate groups and `pairs_label_conflict` the number of groups with conflicting labels.
- `trainmd5_groups_vs_splits.csv` covers seeds 42-51 only; when `rev_r3_analysis.py e7` is re-run with its default `--e7-seeds 42-61`, seeds 52-61 are added.
- In `test_flag_definitions.csv`, `n_test` is the number of test images, and `frac_flagged` the flagged fraction.
- In `trainmd5_groups_vs_splits.csv`, `cross_*` columns count byte-identical groups whose members fall on both
  sides of the named partition. The `report_*` columns count report-split images that have a twin in the monitoring split.

Not included because of size (about 10-12 MB each) and reproducible with `rev_r2_neardup.py`: the pHash pair lists with
distance <= 4 or <= 8, the dHash pair lists with distance <= 8, the cosine nearest-neighbour tables and the hash cache.
