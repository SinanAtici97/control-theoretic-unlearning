# Train-validation duplicate impact on checkpoint selection

112 byte-identical train-val pairs, 110 unique validation images.

## Part A: original model

| checkpoint | val acc (full) | val acc (no dups) | n full / n no-dup | dup images misclassified |
|---|---|---|---|---|
| epoch6_best | 0.9793 | 0.9789 | 3044 / 2934 | 1 of 110 |
| epoch8_final | 0.9773 | 0.9765 | 3044 / 2934 | 0 of 110 |

Epoch 6 selected over epoch 8 without duplicates: **True** (margin full +0.0020, no-dup +0.0024).

Logged training metrics (unsaved epochs): ```{"train_loss": [1.2673422680448094, 0.4210890933755919, 0.25979506994724105, 0.23720733730999372, 0.2111263265640571, 0.1939170120951158, 0.18771493201977052, 0.17694880887918452], "train_acc": [0.3000703729767769, 0.8327234342012667, 0.9046446164672766, 0.9109781843771991, 0.9211822660098522, 0.9294862772695285, 0.9320197044334976, 0.9361013370865587], "val_loss": [1.291664839260838, 0.2140910226488229, 0.18013576203296913, 0.12334073676703465, 0.11005885392059603, 0.06495607693936892, 0.09161687777481416, 0.060496448214385934], "val_acc": [0.27102496714848884, 0.9172141918528253, 0.9277266754270697, 0.9494086727989488, 0.9612352168199737, 0.9793035479632063, 0.9658344283837057, 0.9773324572930355], "learning_rate": [0.00016666666666666666, 0.0003333333333333333, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005]}```

## Part B: retrained references (class scenario)

### Seed 42: selected with dups = epoch 6, without = epoch 6 (differ: False); original logged selection: 6

| epoch | rerun full | rerun no-dup | dup wrong | original logged |
|---|---|---|---|---|
| 1 | 0.5892 | 0.5932 | 28 | 0.5892 |
| 2 | 0.9380 | 0.9396 | 6 | 0.9380 |
| 3 | 0.9625 | 0.9625 | 2 | 0.9625 |
| 4 | 0.9445 | 0.9463 | 6 | 0.9467 |
| 5 | 0.9597 | 0.9614 | 5 | 0.9587 |
| 6 | 0.9864 | 0.9860 | 0 | 0.9886 |
| 7 | 0.9837 | 0.9843 | 2 | 0.9848 |
| 8 | 0.9771 | 0.9782 | 3 | 0.9799 |

### Seed 43: selected with dups = epoch 7, without = epoch 7 (differ: False); original logged selection: 4

| epoch | rerun full | rerun no-dup | dup wrong | original logged |
|---|---|---|---|---|
| 1 | 0.3770 | 0.3721 | 23 | 0.3770 |
| 2 | 0.9690 | 0.9687 | 1 | 0.9690 |
| 3 | 0.9728 | 0.9720 | 0 | 0.9728 |
| 4 | 0.9782 | 0.9793 | 3 | 0.9782 |
| 5 | 0.9668 | 0.9670 | 2 | 0.9668 |
| 6 | 0.9782 | 0.9776 | 0 | 0.3955 |
| 7 | 0.9859 | 0.9860 | 1 | 0.3961 |
| 8 | 0.9831 | 0.9827 | 0 | 0.3950 |

### Seed 44: selected with dups = epoch 8, without = epoch 8 (differ: False); original logged selection: 8

| epoch | rerun full | rerun no-dup | dup wrong | original logged |
|---|---|---|---|---|
| 1 | 0.2546 | 0.2546 | 38 | 0.2546 |
| 2 | 0.9483 | 0.9480 | 2 | 0.9483 |
| 3 | 0.9701 | 0.9692 | 0 | 0.9701 |
| 4 | 0.9782 | 0.9776 | 0 | 0.9782 |
| 5 | 0.9712 | 0.9709 | 1 | 0.9706 |
| 6 | 0.9494 | 0.9530 | 9 | 0.9592 |
| 7 | 0.9810 | 0.9804 | 0 | 0.9810 |
| 8 | 0.9831 | 0.9827 | 0 | 0.9859 |

### Seed 45: selected with dups = epoch 7, without = epoch 7 (differ: False); original logged selection: 6

| epoch | rerun full | rerun no-dup | dup wrong | original logged |
|---|---|---|---|---|
| 1 | 0.3346 | 0.3391 | 42 | 0.3346 |
| 2 | 0.9418 | 0.9440 | 7 | 0.9418 |
| 3 | 0.9701 | 0.9698 | 1 | 0.9701 |
| 4 | 0.9668 | 0.9664 | 1 | 0.9668 |
| 5 | 0.9761 | 0.9754 | 0 | 0.9761 |
| 6 | 0.9815 | 0.9810 | 0 | 0.9815 |
| 7 | 0.9837 | 0.9843 | 2 | 0.3928 |
| 8 | 0.9625 | 0.9631 | 3 | 0.3939 |

### Seed 46: selected with dups = epoch 8, without = epoch 8 (differ: False); original logged selection: 8

| epoch | rerun full | rerun no-dup | dup wrong | original logged |
|---|---|---|---|---|
| 1 | 0.2203 | 0.2065 | 15 | 0.2203 |
| 2 | 0.9576 | 0.9586 | 4 | 0.9576 |
| 3 | 0.9733 | 0.9731 | 1 | 0.9733 |
| 4 | 0.9701 | 0.9703 | 2 | 0.9701 |
| 5 | 0.9701 | 0.9703 | 2 | 0.9701 |
| 6 | 0.9799 | 0.9799 | 1 | 0.9799 |
| 7 | 0.9820 | 0.9815 | 0 | 0.9820 |
| 8 | 0.9848 | 0.9849 | 1 | 0.9848 |

## Conclusion

Part A: selection of epoch 6 unchanged when duplicates are removed. Part B: selected epoch differs for seeds none.
