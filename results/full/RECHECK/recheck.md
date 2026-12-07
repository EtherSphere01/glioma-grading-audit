# Independent recheck of H1-H6 (tools/recheck_verdicts.py; no gaudit code used)

## integrity

```
{
 "n_units": 3550,
 "n_models": 142,
 "issues": [
  "none"
 ]
}
```

## H1

```
                       pipeline  n_splits  reported  percentile  at_or_above  mean_acc passes
              P1_stacking_GB_LR      1000    0.9405        99.8            2    0.8705   True
                         P2_GAM      1000    0.9012        92.3           77    0.8677  False
               P4_LASSO_XGBoost      1000    0.8630        48.5          515    0.8602  False
                    P5_LightGBM      1000    0.8988        93.6           64    0.8582  False
                     P7_XGBoost      1000    0.8800        89.9          101    0.8465  False
P1 on its documented split (S2)         1    0.9405         NaN            0    0.8690    NaN
```

## H2

```
cohort                    model    auc  delta_pooled  ci90_lo  ci90_hi  equivalent  delta_fold_mean  fold_ci90_lo  fold_ci90_hi  fold_equivalent  folds_better
 GLASS        P1_stacking_GB_LR 0.9449        0.0177  -0.0127   0.0504       False           0.0119       -0.0057        0.0296            False            20
 GLASS                   P2_GAM 0.9599        0.0327   0.0083   0.0603       False           0.0060       -0.0124        0.0243            False            17
 GLASS      P3_RFE_SMOTE_voting 0.9564        0.0292   0.0064   0.0563       False          -0.0001       -0.0140        0.0137             True            12
 GLASS         P4_LASSO_XGBoost 0.9504        0.0233   0.0001   0.0508       False          -0.0018       -0.0168        0.0132             True            12
 GLASS              P5_LightGBM 0.9554        0.0282   0.0045   0.0559       False          -0.0043       -0.0194        0.0109             True             9
 GLASS P6_oversampling_ensemble 0.9602        0.0330   0.0130   0.0577       False           0.0046       -0.0143        0.0235            False            16
 GLASS               P7_XGBoost 0.9494        0.0222  -0.0022   0.0503       False          -0.0042       -0.0210        0.0126            False             9
 GLASS    P8_voting_FS_ensemble 0.9608        0.0336   0.0119   0.0594       False           0.0057       -0.0118        0.0232            False            15
   MSK        P1_stacking_GB_LR 0.8383        0.0193  -0.0051   0.0438       False           0.0188       -0.0019        0.0394            False            21
   MSK                   P2_GAM 0.8605        0.0415   0.0168   0.0677       False           0.0299        0.0101        0.0498            False            22
   MSK      P3_RFE_SMOTE_voting 0.8399        0.0209  -0.0045   0.0475       False           0.0101       -0.0135        0.0338            False            14
   MSK         P4_LASSO_XGBoost 0.8576        0.0386   0.0168   0.0615       False           0.0267        0.0043        0.0490            False            22
   MSK              P5_LightGBM 0.8612        0.0422   0.0200   0.0660       False           0.0266        0.0028        0.0505            False            21
   MSK P6_oversampling_ensemble 0.8566        0.0376   0.0111   0.0649       False           0.0302        0.0078        0.0525            False            22
   MSK               P7_XGBoost 0.8524        0.0334   0.0100   0.0582       False           0.0187       -0.0051        0.0426            False            18
   MSK    P8_voting_FS_ensemble 0.8563        0.0373   0.0125   0.0618       False           0.0211       -0.0000        0.0421            False            21
  TCGA        P1_stacking_GB_LR 0.9076        0.0001  -0.0121   0.0122        True           0.0182        0.0065        0.0300            False            24
  TCGA                   P2_GAM 0.9190        0.0115   0.0004   0.0234       False           0.0212        0.0085        0.0339            False            24
  TCGA      P3_RFE_SMOTE_voting 0.9104        0.0029  -0.0093   0.0154        True           0.0063       -0.0075        0.0201            False            15
  TCGA         P4_LASSO_XGBoost 0.9088        0.0013  -0.0095   0.0124        True           0.0146        0.0027        0.0265            False            20
  TCGA              P5_LightGBM 0.9148        0.0073  -0.0042   0.0190        True           0.0146        0.0026        0.0266            False            20
  TCGA P6_oversampling_ensemble 0.9137        0.0062  -0.0044   0.0180        True           0.0167        0.0050        0.0284            False            24
  TCGA               P7_XGBoost 0.9024       -0.0051  -0.0161   0.0055        True           0.0092       -0.0021        0.0205            False            20
  TCGA    P8_voting_FS_ensemble 0.9153        0.0078  -0.0036   0.0192        True           0.0110        0.0000        0.0220            False            19
```

## H3

```
                      practice  auc_safe  auc_leaky  delta_auc_recomputed
            SMOTE before split    0.9008     0.9215                0.0208
feature selection before split    0.8962     0.8918               -0.0044
          scaling before split    0.9133     0.9133                0.0000
```

## H4

```
{
 "GLASS_type_axis": {
  "discordant": 12,
  "resolved": 263,
  "share": 0.045627376425855515
 },
 "GLASS_grade_axis": {
  "discordant": 6,
  "resolved": 257,
  "share": 0.023346303501945526
 },
 "GLASS_IDHwt_C_label": {
  "n": 173,
  "events": 154,
  "C": 0.5225566789215687,
  "C_age": 0.6176087622549019
 },
 "MSK_type_axis": {
  "discordant": 69,
  "resolved": 569,
  "share": 0.12126537785588752
 },
 "MSK_grade_axis": {
  "discordant": 54,
  "resolved": 569,
  "share": 0.09490333919156414
 },
 "MSK_IDHwt_C_label": {
  "n": 419,
  "events": 170,
  "C": 0.49329863370201693,
  "C_age": 0.61855888093689
 },
 "TCGA_type_axis": {
  "discordant": 92,
  "resolved": 820,
  "share": 0.11219512195121951
 },
 "TCGA_grade_axis": {
  "discordant": 83,
  "resolved": 818,
  "share": 0.10146699266503667
 },
 "TCGA_IDHwt_C_label": {
  "n": 389,
  "events": 248,
  "C": 0.548485824742268,
  "C_age": 0.6392504295532646
 }
}
```

## H5

```
cohort  near_equal_runs                           model_types  n_model_types                                unstable_by_runs  n_by_runs                       unstable_by_model_type  n_by_model_type
 GLASS                9     HistGB, LR, RF, RS_stacking_GB_LR              4                                     NF1, NOTCH1          2                       CSMD3, SMARCA4, GRIN2A                3
   MSK                7 GB, HistGB, LR, RF, RS_stacking_GB_LR              5                                       NF1, BCOR          2 PIK3CA, FUBP1, NOTCH1, BCOR, SMARCA4, GRIN2A                6
  TCGA               14             GB, LR, RS_stacking_GB_LR              3 ATRX, EGFR, CIC, PIK3CA, FUBP1, RB1, BCOR, FAT4          8           ATRX, EGFR, CIC, FUBP1, BCOR, FAT4                6
```

## H6

```
source target  auc_all_genes  auc_age_idh   delta  below_0.02
 GLASS    MSK         0.8545       0.8337  0.0207       False
 GLASS   TCGA         0.9030       0.8991  0.0039        True
   MSK  GLASS         0.9563       0.9550  0.0013        True
   MSK   TCGA         0.9035       0.9034  0.0001        True
  TCGA  GLASS         0.9476       0.9550 -0.0074        True
  TCGA    MSK         0.8423       0.8382  0.0041        True
```

## A1_vs_ref

```
cohort                   model    auc  delta_pooled  ci90_lo  ci90_hi  equivalent  delta_fold_mean  fold_ci90_lo  fold_ci90_hi  fold_equivalent  folds_better
 GLASS A1_S045_weighted_FS_SVM 0.9422        0.0150  -0.0100   0.0417       False          -0.0140       -0.0447        0.0166            False             8
 GLASS              A1_S080_LR 0.9600        0.0329   0.0093   0.0606       False           0.0059       -0.0144        0.0261            False            20
 GLASS    A1_S002_gated_fusion 0.9351        0.0079  -0.0228   0.0411       False          -0.0019       -0.0192        0.0154             True            14
 GLASS             A1_S016_VQC 0.9420        0.0148  -0.0067   0.0392       False          -0.0061       -0.0220        0.0097            False            12
   MSK A1_S045_weighted_FS_SVM 0.8618        0.0428   0.0193   0.0683       False           0.0271       -0.0014        0.0555            False            21
   MSK              A1_S080_LR 0.8588        0.0397   0.0226   0.0579       False           0.0272        0.0066        0.0478            False            22
   MSK    A1_S002_gated_fusion 0.8458        0.0268   0.0001   0.0546       False           0.0284        0.0046        0.0522            False            22
   MSK             A1_S016_VQC 0.8371        0.0181  -0.0079   0.0454       False           0.0118       -0.0170        0.0406            False            17
  TCGA A1_S045_weighted_FS_SVM 0.9125        0.0050  -0.0077   0.0191        True           0.0088       -0.0052        0.0228            False            17
  TCGA              A1_S080_LR 0.9113        0.0038  -0.0080   0.0157        True           0.0136        0.0009        0.0263            False            21
  TCGA    A1_S002_gated_fusion 0.9127        0.0052  -0.0061   0.0172        True           0.0114       -0.0018        0.0246            False            19
  TCGA             A1_S016_VQC 0.8899       -0.0176  -0.0292  -0.0059       False          -0.0074       -0.0269        0.0121            False             9
```

## ABLATION

```
                pipeline        ablation  n   delta  ci90_lo  ci90_hi  beyond_0_01
    A1_S002_gated_fusion        lr_final 25 -0.0033  -0.0116   0.0051        False
    A1_S002_gated_fusion           no_fs 25  0.0084   0.0004   0.0164        False
             A1_S016_VQC        lr_final 25  0.0157  -0.0041   0.0354         True
 A1_S045_weighted_FS_SVM        lr_final 25  0.0048  -0.0070   0.0166        False
 A1_S045_weighted_FS_SVM           no_fs 25  0.0032  -0.0064   0.0128        False
       P1_stacking_GB_LR     best_member 25 -0.0033  -0.0077   0.0011        False
       P1_stacking_GB_LR        lr_final 25 -0.0030  -0.0073   0.0014        False
       P1_stacking_GB_LR       no_tuning 25  0.0006  -0.0026   0.0039        False
                  P2_GAM        lr_final 25 -0.0045  -0.0111   0.0020        False
                  P2_GAM           no_fs 25 -0.0006  -0.0042   0.0031        False
                  P2_GAM       no_tuning 25  0.0000  -0.0027   0.0028        False
     P3_RFE_SMOTE_voting     best_member 25  0.0043  -0.0059   0.0146        False
     P3_RFE_SMOTE_voting        lr_final 25  0.0048  -0.0078   0.0173        False
     P3_RFE_SMOTE_voting           no_fs 25  0.0051  -0.0041   0.0144        False
     P3_RFE_SMOTE_voting no_oversampling 25 -0.0009  -0.0068   0.0049        False
     P3_RFE_SMOTE_voting       no_tuning 25 -0.0006  -0.0051   0.0038        False
        P4_LASSO_XGBoost        lr_final 25 -0.0006  -0.0073   0.0062        False
        P4_LASSO_XGBoost           no_fs 25 -0.0003  -0.0025   0.0020        False
        P4_LASSO_XGBoost       no_tuning 25  0.0027  -0.0050   0.0104        False
             P5_LightGBM        lr_final 25  0.0007  -0.0066   0.0079        False
             P5_LightGBM       no_tuning 25  0.0016  -0.0024   0.0055        False
P6_oversampling_ensemble        lr_final 25 -0.0015  -0.0079   0.0049        False
P6_oversampling_ensemble no_oversampling 25  0.0009  -0.0027   0.0045        False
P6_oversampling_ensemble       no_tuning 25 -0.0166  -0.0259  -0.0073         True
              P7_XGBoost        lr_final 25 -0.0004  -0.0096   0.0088        False
              P7_XGBoost           no_fs 25  0.0052   0.0001   0.0103        False
              P7_XGBoost       no_tuning 25 -0.0004  -0.0059   0.0050        False
   P8_voting_FS_ensemble     best_member 25 -0.0001  -0.0120   0.0119        False
   P8_voting_FS_ensemble        lr_final 25  0.0037  -0.0064   0.0138        False
   P8_voting_FS_ensemble           no_fs 25  0.0018  -0.0049   0.0085        False
   P8_voting_FS_ensemble       no_tuning 25  0.0031  -0.0019   0.0081        False
```
