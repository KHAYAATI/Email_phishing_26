# Extension of PACE-X v2.1 (exploratory, tag r2)

Computed after the confirmatory analysis; no verdict of H1-H4 is changed by these tables.

## Reference check: PACE-X v2.1 refitted against r1

| protocol | fold | seed | messages | max_abs_diff | decisions_changed |
|---|---|---|---|---|---|
| campaign_holdout | campaign_holdout | 3407 | 38027 | 0.0000 | 0 |
| loco | loco__Ling | 3407 | 2859 | 0.0004 | 0 |
| loco | loco__TREC_07 | 3407 | 53312 | 0.0000 | 0 |
| loco | loco__TREC_06 | 3407 | 16332 | 0.0000 | 0 |
| loco | loco__Enron | 3407 | 29423 | 0.0081 | 1 |
| loco | loco__TREC_05 | 3407 | 54918 | 0.0000 | 0 |
| loco | loco__SpamAssasin | 3407 | 5769 | 0.0042 | 1 |
| loco | loco__CEAS_08 | 3407 | 36006 | 0.0114 | 7 |
| within | within_pooled | 3407 | 39754 | 0.0000 | 0 |
| within | within_pooled | 1234 | 39754 | 0.0064 | 1 |
| within | within_pooled | 777 | 39754 | 0.0011 | 0 |
| temporal | temporal | 3407 | 33713 | 0.0000 | 0 |
| fused | modern_all | 3407 | 14047 | 0.0000 | 0 |
| fused | zenodo_locked_test | 777 | 39754 | 0.0255 | 10 |
| fused | zenodo_locked_test | 1234 | 39754 | 0.0031 | 1 |
| fused | modern_all | 777 | 14050 | 0.0253 | 6 |
| fused | zenodo_locked_test | 3407 | 39754 | 0.0000 | 0 |
| fused | modern_all | 1234 | 14047 | 0.0031 | 2 |
| loto | loto__Nigerian_Fraud | 3407 | 18755 | 0.0000 | 0 |
| loto | loto__Nazario | 3407 | 5618 | 0.0000 | 0 |

## Gate study: same experts, same CBR, different gates

| model | seeds | within_f1 | loco_mean_f1 | loco_worst_f1 | temporal_f1 | campaign_holdout_f1 | modern_f1 | modern_fpr | Nazario_recall_fpr1 |
|---|---|---|---|---|---|---|---|---|---|
| PACEX2 | 5 | 0.9881 | 0.9311 | 0.8738 | 0.9276 | 0.9443 | 0.9799 | 0.0713 | 0.4299 |
| G_both_static | 5 | 0.9886 | 0.9225 | 0.8534 | 0.9278 | 0.9443 | 0.9789 | 0.0716 | 0.3027 |
| G_both_main | 5 | 0.9885 | 0.9295 | 0.8694 | 0.9279 | 0.9447 | 0.9794 | 0.0739 | 0.3816 |
| G_rand_full | 5 | 0.9893 | 0.9150 | 0.8420 | 0.9245 | 0.9440 | 0.9814 | 0.0706 | 0.2658 |
| G_rand_static | 5 | 0.9895 | 0.9166 | 0.8448 | 0.9252 | 0.9428 | 0.9812 | 0.0721 | 0.2937 |
| G_loco_full | 5 | 0.9842 | 0.9325 | 0.8798 | 0.9266 | 0.9434 | 0.9750 | 0.1147 | 0.4239 |
| G_loco_static | 5 | 0.9872 | 0.9234 | 0.8570 | 0.9281 | 0.9428 | 0.9764 | 0.0730 | 0.3044 |
| G_camp_full | 5 | 0.9863 | 0.9314 | 0.8744 | 0.9280 | 0.9435 | 0.9795 | 0.0770 | 0.4248 |
| G_camp_static | 5 | 0.9876 | 0.9219 | 0.8500 | 0.9285 | 0.9436 | 0.9785 | 0.0742 | 0.2980 |

## Paired contrasts (A - B), 95% intervals by campaign family

| contrast | protocol | seed | metric | delta | cluster_lo | cluster_hi |
|---|---|---|---|---|---|---|
| novelty, both regimes | within | 101 | F1 | -0.0004 | -0.0012 | 0.0002 |
| novelty, both regimes | within | 777 | F1 | 0.0002 | -0.0003 | 0.0009 |
| novelty, both regimes | within | 1234 | F1 | -0.0003 | -0.0010 | 0.0004 |
| novelty, both regimes | within | 2027 | F1 | -0.0012 | -0.0032 | -0.0000 |
| novelty, both regimes | within | 3407 | F1 | -0.0005 | -0.0012 | 0.0001 |
| novelty, both regimes | loco | 101 | F1 | 0.0107 | 0.0086 | 0.0131 |
| novelty, both regimes | loco | 777 | F1 | 0.0090 | 0.0069 | 0.0114 |
| novelty, both regimes | loco | 1234 | F1 | 0.0080 | 0.0056 | 0.0106 |
| novelty, both regimes | loco | 2027 | F1 | 0.0045 | 0.0028 | 0.0064 |
| novelty, both regimes | loco | 3407 | F1 | 0.0107 | 0.0082 | 0.0136 |
| novelty, both regimes | temporal | 101 | F1 | -0.0005 | -0.0029 | 0.0013 |
| novelty, both regimes | temporal | 777 | F1 | -0.0002 | -0.0018 | 0.0013 |
| novelty, both regimes | temporal | 1234 | F1 | -0.0004 | -0.0026 | 0.0012 |
| novelty, both regimes | temporal | 2027 | F1 | -0.0002 | -0.0024 | 0.0016 |
| novelty, both regimes | temporal | 3407 | F1 | 0.0003 | -0.0008 | 0.0013 |
| novelty, both regimes | campaign_holdout | 101 | F1 | -0.0012 | -0.0044 | 0.0010 |
| novelty, both regimes | campaign_holdout | 777 | F1 | -0.0000 | -0.0011 | 0.0011 |
| novelty, both regimes | campaign_holdout | 1234 | F1 | 0.0012 | -0.0006 | 0.0038 |
| novelty, both regimes | campaign_holdout | 2027 | F1 | -0.0004 | -0.0027 | 0.0041 |
| novelty, both regimes | campaign_holdout | 3407 | F1 | 0.0005 | -0.0006 | 0.0015 |
| novelty, both regimes | fused | 777 | F1 | 0.0010 | 0.0004 | 0.0017 |
| novelty, both regimes | fused | 777 | FPR | 0.0000 | -0.0034 | 0.0034 |
| novelty, both regimes | fused | 1234 | F1 | 0.0011 | 0.0002 | 0.0021 |
| novelty, both regimes | fused | 1234 | FPR | -0.0023 | -0.0065 | 0.0019 |
| novelty, both regimes | fused | 3407 | F1 | 0.0007 | 0.0000 | 0.0014 |
| novelty, both regimes | fused | 3407 | FPR | 0.0012 | -0.0028 | 0.0052 |
| interactions only, both regimes | within | 101 | F1 | -0.0004 | -0.0011 | 0.0001 |
| interactions only, both regimes | within | 777 | F1 | 0.0000 | -0.0002 | 0.0003 |
| interactions only, both regimes | within | 1234 | F1 | -0.0004 | -0.0010 | 0.0000 |
| interactions only, both regimes | within | 2027 | F1 | -0.0010 | -0.0028 | 0.0000 |
| interactions only, both regimes | within | 3407 | F1 | -0.0000 | -0.0003 | 0.0003 |
| interactions only, both regimes | loco | 101 | F1 | 0.0031 | 0.0019 | 0.0044 |
| interactions only, both regimes | loco | 777 | F1 | 0.0013 | 0.0004 | 0.0023 |
| interactions only, both regimes | loco | 1234 | F1 | 0.0013 | 0.0002 | 0.0025 |
| interactions only, both regimes | loco | 2027 | F1 | 0.0006 | -0.0004 | 0.0016 |
| interactions only, both regimes | loco | 3407 | F1 | 0.0020 | 0.0000 | 0.0037 |
| interactions only, both regimes | temporal | 101 | F1 | -0.0008 | -0.0017 | -0.0002 |
| interactions only, both regimes | temporal | 777 | F1 | -0.0007 | -0.0016 | 0.0001 |
| interactions only, both regimes | temporal | 1234 | F1 | -0.0002 | -0.0009 | 0.0005 |
| interactions only, both regimes | temporal | 2027 | F1 | 0.0001 | -0.0004 | 0.0006 |
| interactions only, both regimes | temporal | 3407 | F1 | 0.0000 | -0.0006 | 0.0007 |
| interactions only, both regimes | campaign_holdout | 101 | F1 | 0.0001 | -0.0006 | 0.0008 |
| interactions only, both regimes | campaign_holdout | 777 | F1 | -0.0015 | -0.0041 | -0.0001 |
| interactions only, both regimes | campaign_holdout | 1234 | F1 | -0.0002 | -0.0013 | 0.0005 |
| interactions only, both regimes | campaign_holdout | 2027 | F1 | -0.0004 | -0.0010 | 0.0002 |
| interactions only, both regimes | campaign_holdout | 3407 | F1 | 0.0000 | -0.0008 | 0.0006 |
| interactions only, both regimes | fused | 777 | F1 | 0.0006 | 0.0001 | 0.0012 |
| interactions only, both regimes | fused | 777 | FPR | -0.0050 | -0.0083 | -0.0020 |
| interactions only, both regimes | fused | 1234 | F1 | 0.0004 | -0.0002 | 0.0010 |
| interactions only, both regimes | fused | 1234 | FPR | -0.0012 | -0.0041 | 0.0016 |
| interactions only, both regimes | fused | 3407 | F1 | 0.0003 | -0.0001 | 0.0007 |
| interactions only, both regimes | fused | 3407 | FPR | -0.0016 | -0.0043 | 0.0008 |
| novelty, random regime | within | 101 | F1 | 0.0001 | -0.0002 | 0.0004 |
| novelty, random regime | within | 777 | F1 | -0.0000 | -0.0004 | 0.0003 |
| novelty, random regime | within | 1234 | F1 | -0.0003 | -0.0008 | 0.0001 |
| novelty, random regime | within | 2027 | F1 | -0.0007 | -0.0025 | 0.0003 |
| novelty, random regime | within | 3407 | F1 | -0.0000 | -0.0006 | 0.0004 |
| novelty, random regime | loco | 101 | F1 | -0.0019 | -0.0035 | -0.0004 |
| novelty, random regime | loco | 777 | F1 | -0.0022 | -0.0037 | -0.0006 |
| novelty, random regime | loco | 1234 | F1 | -0.0009 | -0.0024 | 0.0008 |
| novelty, random regime | loco | 2027 | F1 | 0.0000 | -0.0015 | 0.0016 |
| novelty, random regime | loco | 3407 | F1 | -0.0032 | -0.0051 | -0.0016 |
| novelty, random regime | temporal | 101 | F1 | -0.0004 | -0.0011 | 0.0002 |
| novelty, random regime | temporal | 777 | F1 | -0.0009 | -0.0031 | 0.0005 |
| novelty, random regime | temporal | 1234 | F1 | -0.0003 | -0.0010 | 0.0003 |
| novelty, random regime | temporal | 2027 | F1 | -0.0011 | -0.0028 | 0.0001 |
| novelty, random regime | temporal | 3407 | F1 | -0.0011 | -0.0041 | 0.0007 |
| novelty, random regime | campaign_holdout | 101 | F1 | -0.0004 | -0.0023 | 0.0009 |
| novelty, random regime | campaign_holdout | 777 | F1 | 0.0064 | -0.0014 | 0.0235 |
| novelty, random regime | campaign_holdout | 1234 | F1 | -0.0001 | -0.0007 | 0.0006 |
| novelty, random regime | campaign_holdout | 2027 | F1 | 0.0001 | -0.0002 | 0.0003 |
| novelty, random regime | campaign_holdout | 3407 | F1 | 0.0001 | -0.0004 | 0.0008 |
| novelty, random regime | fused | 777 | F1 | 0.0004 | -0.0002 | 0.0010 |
| novelty, random regime | fused | 777 | FPR | -0.0027 | -0.0063 | 0.0004 |
| novelty, random regime | fused | 1234 | F1 | 0.0002 | -0.0004 | 0.0008 |
| novelty, random regime | fused | 1234 | FPR | -0.0023 | -0.0053 | 0.0004 |
| novelty, random regime | fused | 3407 | F1 | -0.0001 | -0.0006 | 0.0004 |
| novelty, random regime | fused | 3407 | FPR | 0.0004 | -0.0024 | 0.0037 |
| novelty, corpus regime | within | 101 | F1 | -0.0032 | -0.0049 | -0.0019 |
| novelty, corpus regime | within | 777 | F1 | -0.0001 | -0.0011 | 0.0010 |
| novelty, corpus regime | within | 1234 | F1 | -0.0006 | -0.0014 | 0.0002 |
| novelty, corpus regime | within | 2027 | F1 | -0.0107 | -0.0179 | -0.0064 |
| novelty, corpus regime | within | 3407 | F1 | -0.0003 | -0.0011 | 0.0005 |
| novelty, corpus regime | loco | 101 | F1 | 0.0098 | 0.0076 | 0.0121 |
| novelty, corpus regime | loco | 777 | F1 | 0.0088 | 0.0062 | 0.0116 |
| novelty, corpus regime | loco | 1234 | F1 | 0.0086 | 0.0058 | 0.0117 |
| novelty, corpus regime | loco | 2027 | F1 | 0.0051 | 0.0032 | 0.0072 |
| novelty, corpus regime | loco | 3407 | F1 | 0.0135 | 0.0102 | 0.0169 |
| novelty, corpus regime | temporal | 101 | F1 | -0.0027 | -0.0069 | 0.0005 |
| novelty, corpus regime | temporal | 777 | F1 | -0.0009 | -0.0036 | 0.0014 |
| novelty, corpus regime | temporal | 1234 | F1 | -0.0021 | -0.0060 | 0.0009 |
| novelty, corpus regime | temporal | 2027 | F1 | -0.0012 | -0.0041 | 0.0011 |
| novelty, corpus regime | temporal | 3407 | F1 | -0.0007 | -0.0021 | 0.0006 |
| novelty, corpus regime | campaign_holdout | 101 | F1 | 0.0015 | -0.0027 | 0.0070 |
| novelty, corpus regime | campaign_holdout | 777 | F1 | 0.0008 | -0.0002 | 0.0020 |
| novelty, corpus regime | campaign_holdout | 1234 | F1 | 0.0004 | -0.0011 | 0.0031 |
| novelty, corpus regime | campaign_holdout | 2027 | F1 | -0.0003 | -0.0052 | 0.0080 |
| novelty, corpus regime | campaign_holdout | 3407 | F1 | 0.0007 | -0.0006 | 0.0023 |
| novelty, corpus regime | fused | 777 | F1 | -0.0011 | -0.0034 | 0.0008 |
| novelty, corpus regime | fused | 777 | FPR | 0.0428 | 0.0291 | 0.0586 |
| novelty, corpus regime | fused | 1234 | F1 | 0.0020 | 0.0007 | 0.0035 |
| novelty, corpus regime | fused | 1234 | FPR | 0.0098 | 0.0041 | 0.0154 |
| novelty, corpus regime | fused | 3407 | F1 | -0.0053 | -0.0082 | -0.0028 |
| novelty, corpus regime | fused | 3407 | FPR | 0.0727 | 0.0524 | 0.0970 |
| second regime, no novelty (vs random) | within | 101 | F1 | -0.0008 | -0.0015 | -0.0004 |
| second regime, no novelty (vs random) | within | 777 | F1 | -0.0020 | -0.0036 | -0.0010 |
| second regime, no novelty (vs random) | within | 1234 | F1 | -0.0009 | -0.0021 | 0.0001 |
| second regime, no novelty (vs random) | within | 2027 | F1 | -0.0006 | -0.0014 | 0.0002 |
| second regime, no novelty (vs random) | within | 3407 | F1 | -0.0001 | -0.0027 | 0.0042 |
| second regime, no novelty (vs random) | loco | 101 | F1 | 0.0046 | 0.0020 | 0.0074 |
| second regime, no novelty (vs random) | loco | 777 | F1 | 0.0082 | 0.0053 | 0.0114 |
| second regime, no novelty (vs random) | loco | 1234 | F1 | 0.0057 | 0.0032 | 0.0084 |
| second regime, no novelty (vs random) | loco | 2027 | F1 | 0.0087 | 0.0066 | 0.0112 |
| second regime, no novelty (vs random) | loco | 3407 | F1 | 0.0024 | -0.0007 | 0.0055 |
| second regime, no novelty (vs random) | temporal | 101 | F1 | 0.0012 | -0.0012 | 0.0046 |
| second regime, no novelty (vs random) | temporal | 777 | F1 | 0.0026 | -0.0010 | 0.0071 |
| second regime, no novelty (vs random) | temporal | 1234 | F1 | 0.0017 | -0.0011 | 0.0056 |
| second regime, no novelty (vs random) | temporal | 2027 | F1 | 0.0024 | -0.0007 | 0.0065 |
| second regime, no novelty (vs random) | temporal | 3407 | F1 | 0.0047 | 0.0006 | 0.0107 |
| second regime, no novelty (vs random) | campaign_holdout | 101 | F1 | -0.0003 | -0.0019 | 0.0012 |
| second regime, no novelty (vs random) | campaign_holdout | 777 | F1 | 0.0094 | -0.0075 | 0.0400 |
| second regime, no novelty (vs random) | campaign_holdout | 1234 | F1 | 0.0006 | -0.0063 | 0.0065 |
| second regime, no novelty (vs random) | campaign_holdout | 2027 | F1 | -0.0026 | -0.0078 | -0.0004 |
| second regime, no novelty (vs random) | campaign_holdout | 3407 | F1 | 0.0002 | -0.0007 | 0.0013 |
| second regime, no novelty (vs random) | fused | 777 | F1 | -0.0021 | -0.0033 | -0.0009 |
| second regime, no novelty (vs random) | fused | 777 | FPR | -0.0027 | -0.0099 | 0.0043 |
| second regime, no novelty (vs random) | fused | 1234 | F1 | -0.0018 | -0.0027 | -0.0009 |
| second regime, no novelty (vs random) | fused | 1234 | FPR | -0.0039 | -0.0079 | 0.0000 |
| second regime, no novelty (vs random) | fused | 3407 | F1 | -0.0029 | -0.0040 | -0.0017 |
| second regime, no novelty (vs random) | fused | 3407 | FPR | 0.0052 | -0.0008 | 0.0111 |
| second regime, no novelty (vs corpus) | within | 101 | F1 | 0.0006 | 0.0002 | 0.0010 |
| second regime, no novelty (vs corpus) | within | 777 | F1 | 0.0021 | 0.0011 | 0.0037 |
| second regime, no novelty (vs corpus) | within | 1234 | F1 | 0.0005 | 0.0002 | 0.0010 |
| second regime, no novelty (vs corpus) | within | 2027 | F1 | 0.0009 | 0.0005 | 0.0016 |
| second regime, no novelty (vs corpus) | within | 3407 | F1 | 0.0027 | 0.0017 | 0.0044 |
| second regime, no novelty (vs corpus) | loco | 101 | F1 | -0.0018 | -0.0033 | -0.0006 |
| second regime, no novelty (vs corpus) | loco | 777 | F1 | -0.0015 | -0.0033 | 0.0002 |
| second regime, no novelty (vs corpus) | loco | 1234 | F1 | -0.0005 | -0.0019 | 0.0008 |
| second regime, no novelty (vs corpus) | loco | 2027 | F1 | -0.0005 | -0.0023 | 0.0010 |
| second regime, no novelty (vs corpus) | loco | 3407 | F1 | 0.0001 | -0.0011 | 0.0012 |
| second regime, no novelty (vs corpus) | temporal | 101 | F1 | -0.0003 | -0.0027 | 0.0020 |
| second regime, no novelty (vs corpus) | temporal | 777 | F1 | -0.0009 | -0.0029 | 0.0011 |
| second regime, no novelty (vs corpus) | temporal | 1234 | F1 | 0.0004 | -0.0009 | 0.0020 |
| second regime, no novelty (vs corpus) | temporal | 2027 | F1 | 0.0000 | -0.0012 | 0.0012 |
| second regime, no novelty (vs corpus) | temporal | 3407 | F1 | -0.0008 | -0.0023 | 0.0004 |
| second regime, no novelty (vs corpus) | campaign_holdout | 101 | F1 | 0.0035 | 0.0005 | 0.0087 |
| second regime, no novelty (vs corpus) | campaign_holdout | 777 | F1 | 0.0020 | 0.0000 | 0.0044 |
| second regime, no novelty (vs corpus) | campaign_holdout | 1234 | F1 | 0.0000 | -0.0018 | 0.0024 |
| second regime, no novelty (vs corpus) | campaign_holdout | 2027 | F1 | 0.0016 | 0.0003 | 0.0048 |
| second regime, no novelty (vs corpus) | campaign_holdout | 3407 | F1 | 0.0004 | 0.0000 | 0.0009 |
| second regime, no novelty (vs corpus) | fused | 777 | F1 | 0.0026 | 0.0017 | 0.0036 |
| second regime, no novelty (vs corpus) | fused | 777 | FPR | -0.0027 | -0.0068 | 0.0016 |
| second regime, no novelty (vs corpus) | fused | 1234 | F1 | 0.0025 | 0.0015 | 0.0035 |
| second regime, no novelty (vs corpus) | fused | 1234 | FPR | 0.0023 | -0.0012 | 0.0066 |
| second regime, no novelty (vs corpus) | fused | 3407 | F1 | 0.0023 | 0.0013 | 0.0034 |
| second regime, no novelty (vs corpus) | fused | 3407 | FPR | -0.0036 | -0.0085 | 0.0013 |
| second regime, with novelty (vs random) | within | 101 | F1 | -0.0013 | -0.0024 | -0.0005 |
| second regime, with novelty (vs random) | within | 777 | F1 | -0.0018 | -0.0031 | -0.0009 |
| second regime, with novelty (vs random) | within | 1234 | F1 | -0.0010 | -0.0022 | 0.0004 |
| second regime, with novelty (vs random) | within | 2027 | F1 | -0.0012 | -0.0037 | 0.0013 |
| second regime, with novelty (vs random) | within | 3407 | F1 | -0.0005 | -0.0035 | 0.0044 |
| second regime, with novelty (vs random) | loco | 101 | F1 | 0.0172 | 0.0140 | 0.0208 |
| second regime, with novelty (vs random) | loco | 777 | F1 | 0.0193 | 0.0156 | 0.0235 |
| second regime, with novelty (vs random) | loco | 1234 | F1 | 0.0145 | 0.0114 | 0.0182 |
| second regime, with novelty (vs random) | loco | 2027 | F1 | 0.0132 | 0.0106 | 0.0161 |
| second regime, with novelty (vs random) | loco | 3407 | F1 | 0.0164 | 0.0134 | 0.0196 |
| second regime, with novelty (vs random) | temporal | 101 | F1 | 0.0011 | -0.0016 | 0.0040 |
| second regime, with novelty (vs random) | temporal | 777 | F1 | 0.0034 | -0.0015 | 0.0089 |
| second regime, with novelty (vs random) | temporal | 1234 | F1 | 0.0016 | -0.0007 | 0.0047 |
| second regime, with novelty (vs random) | temporal | 2027 | F1 | 0.0032 | 0.0003 | 0.0073 |
| second regime, with novelty (vs random) | temporal | 3407 | F1 | 0.0061 | 0.0012 | 0.0141 |
| second regime, with novelty (vs random) | campaign_holdout | 101 | F1 | -0.0011 | -0.0027 | -0.0000 |
| second regime, with novelty (vs random) | campaign_holdout | 777 | F1 | 0.0030 | -0.0068 | 0.0168 |
| second regime, with novelty (vs random) | campaign_holdout | 1234 | F1 | 0.0019 | -0.0038 | 0.0085 |
| second regime, with novelty (vs random) | campaign_holdout | 2027 | F1 | -0.0030 | -0.0051 | -0.0010 |
| second regime, with novelty (vs random) | campaign_holdout | 3407 | F1 | 0.0006 | -0.0005 | 0.0016 |
| second regime, with novelty (vs random) | fused | 777 | F1 | -0.0015 | -0.0026 | -0.0004 |
| second regime, with novelty (vs random) | fused | 777 | FPR | 0.0000 | -0.0058 | 0.0059 |
| second regime, with novelty (vs random) | fused | 1234 | F1 | -0.0009 | -0.0018 | 0.0001 |
| second regime, with novelty (vs random) | fused | 1234 | FPR | -0.0039 | -0.0084 | 0.0008 |
| second regime, with novelty (vs random) | fused | 3407 | F1 | -0.0021 | -0.0032 | -0.0011 |
| second regime, with novelty (vs random) | fused | 3407 | FPR | 0.0060 | 0.0004 | 0.0115 |
| campaign folds instead of random folds | within | 101 | F1 | -0.0021 | -0.0036 | -0.0011 |
| campaign folds instead of random folds | within | 777 | F1 | -0.0009 | -0.0017 | -0.0004 |
| campaign folds instead of random folds | within | 1234 | F1 | -0.0004 | -0.0011 | 0.0002 |
| campaign folds instead of random folds | within | 2027 | F1 | -0.0049 | -0.0079 | -0.0029 |
| campaign folds instead of random folds | within | 3407 | F1 | -0.0008 | -0.0015 | -0.0003 |
| campaign folds instead of random folds | loco | 101 | F1 | -0.0010 | -0.0021 | 0.0001 |
| campaign folds instead of random folds | loco | 777 | F1 | 0.0004 | -0.0005 | 0.0015 |
| campaign folds instead of random folds | loco | 1234 | F1 | 0.0009 | -0.0002 | 0.0019 |
| campaign folds instead of random folds | loco | 2027 | F1 | -0.0009 | -0.0018 | 0.0001 |
| campaign folds instead of random folds | loco | 3407 | F1 | 0.0020 | 0.0007 | 0.0037 |
| campaign folds instead of random folds | temporal | 101 | F1 | 0.0003 | -0.0006 | 0.0012 |
| campaign folds instead of random folds | temporal | 777 | F1 | 0.0012 | 0.0002 | 0.0026 |
| campaign folds instead of random folds | temporal | 1234 | F1 | 0.0001 | -0.0010 | 0.0010 |
| campaign folds instead of random folds | temporal | 2027 | F1 | 0.0000 | -0.0009 | 0.0008 |
| campaign folds instead of random folds | temporal | 3407 | F1 | 0.0006 | -0.0001 | 0.0013 |
| campaign folds instead of random folds | campaign_holdout | 101 | F1 | -0.0024 | -0.0074 | 0.0003 |
| campaign folds instead of random folds | campaign_holdout | 777 | F1 | -0.0001 | -0.0018 | 0.0013 |
| campaign folds instead of random folds | campaign_holdout | 1234 | F1 | 0.0007 | -0.0003 | 0.0021 |
| campaign folds instead of random folds | campaign_holdout | 2027 | F1 | -0.0016 | -0.0039 | 0.0006 |
| campaign folds instead of random folds | campaign_holdout | 3407 | F1 | -0.0006 | -0.0023 | 0.0020 |
| campaign folds instead of random folds | fused | 777 | F1 | -0.0007 | -0.0014 | -0.0001 |
| campaign folds instead of random folds | fused | 777 | FPR | 0.0077 | 0.0040 | 0.0119 |
| campaign folds instead of random folds | fused | 1234 | F1 | 0.0001 | -0.0007 | 0.0009 |
| campaign folds instead of random folds | fused | 1234 | FPR | 0.0070 | 0.0037 | 0.0105 |
| campaign folds instead of random folds | fused | 3407 | F1 | -0.0004 | -0.0010 | 0.0001 |
| campaign folds instead of random folds | fused | 3407 | FPR | 0.0024 | -0.0004 | 0.0056 |
| novelty, campaign folds | within | 101 | F1 | -0.0019 | -0.0032 | -0.0010 |
| novelty, campaign folds | within | 777 | F1 | 0.0002 | -0.0004 | 0.0009 |
| novelty, campaign folds | within | 1234 | F1 | -0.0001 | -0.0009 | 0.0008 |
| novelty, campaign folds | within | 2027 | F1 | -0.0044 | -0.0081 | -0.0023 |
| novelty, campaign folds | within | 3407 | F1 | -0.0003 | -0.0009 | 0.0003 |
| novelty, campaign folds | loco | 101 | F1 | 0.0105 | 0.0083 | 0.0129 |
| novelty, campaign folds | loco | 777 | F1 | 0.0093 | 0.0070 | 0.0119 |
| novelty, campaign folds | loco | 1234 | F1 | 0.0095 | 0.0072 | 0.0122 |
| novelty, campaign folds | loco | 2027 | F1 | 0.0052 | 0.0033 | 0.0073 |
| novelty, campaign folds | loco | 3407 | F1 | 0.0129 | 0.0097 | 0.0166 |
| novelty, campaign folds | temporal | 101 | F1 | -0.0013 | -0.0036 | 0.0006 |
| novelty, campaign folds | temporal | 777 | F1 | -0.0004 | -0.0023 | 0.0010 |
| novelty, campaign folds | temporal | 1234 | F1 | -0.0005 | -0.0030 | 0.0013 |
| novelty, campaign folds | temporal | 2027 | F1 | -0.0007 | -0.0034 | 0.0012 |
| novelty, campaign folds | temporal | 3407 | F1 | 0.0003 | -0.0007 | 0.0015 |
| novelty, campaign folds | campaign_holdout | 101 | F1 | -0.0007 | -0.0031 | 0.0010 |
| novelty, campaign folds | campaign_holdout | 777 | F1 | -0.0001 | -0.0010 | 0.0008 |
| novelty, campaign folds | campaign_holdout | 1234 | F1 | 0.0021 | -0.0002 | 0.0071 |
| novelty, campaign folds | campaign_holdout | 2027 | F1 | -0.0015 | -0.0051 | 0.0041 |
| novelty, campaign folds | campaign_holdout | 3407 | F1 | 0.0000 | -0.0009 | 0.0017 |
| novelty, campaign folds | fused | 777 | F1 | 0.0011 | 0.0003 | 0.0018 |
| novelty, campaign folds | fused | 777 | FPR | 0.0042 | 0.0008 | 0.0082 |
| novelty, campaign folds | fused | 1234 | F1 | 0.0012 | 0.0003 | 0.0022 |
| novelty, campaign folds | fused | 1234 | FPR | 0.0008 | -0.0027 | 0.0039 |
| novelty, campaign folds | fused | 3407 | F1 | 0.0008 | 0.0002 | 0.0014 |
| novelty, campaign folds | fused | 3407 | FPR | 0.0032 | -0.0004 | 0.0069 |

## Baselines with and without corpus-balanced reweighting

| model | within_f1 | loco_mean_f1 | loco_worst_f1 | temporal_f1 | campaign_holdout_f1 | modern_f1 | modern_fpr | Nazario_recall_fpr1 |
|---|---|---|---|---|---|---|---|---|
| PACEX2 | 0.9881 | 0.9311 | 0.8738 | 0.9276 | 0.9443 | 0.9799 | 0.0713 | 0.4299 |
| PACEX2_wo_CBR | 0.9880 | 0.9279 | 0.8625 |  |  | 0.9782 | 0.1216 |  |
| gbm | 0.9829 | 0.8821 | 0.7396 | 0.9194 | 0.9713 | 0.9646 | 0.1147 | 0.1837 |
| linsvm | 0.9864 | 0.9097 | 0.8351 | 0.9182 | 0.9422 | 0.9770 | 0.1113 | 0.2512 |
| linsvm_cbr | 0.9862 | 0.9107 | 0.8390 | 0.9212 | 0.9418 | 0.9798 | 0.0862 | 0.2611 |
| logreg | 0.9833 | 0.9088 | 0.8352 | 0.9146 | 0.9442 | 0.9733 | 0.1287 | 0.2477 |
| logreg_cbr | 0.9844 | 0.9143 | 0.8386 | 0.9190 | 0.9408 | 0.9765 | 0.0945 | 0.2020 |
| mnb | 0.9724 | 0.9160 | 0.8505 | 0.9086 | 0.9439 | 0.9507 | 0.3641 | 0.0793 |
| mnb_cbr | 0.9736 | 0.9177 | 0.8666 | 0.9171 | 0.9446 | 0.9555 | 0.2635 | 0.1367 |
| tfidf_word | 0.9787 | 0.9049 | 0.8398 | 0.9148 | 0.9398 | 0.9727 | 0.1363 | 0.1496 |
| tfidf_word_cbr | 0.9799 | 0.9070 | 0.8354 | 0.9206 | 0.9406 | 0.9779 | 0.0891 | 0.1570 |
| transformer | 0.9880 | 0.9284 | 0.8596 | 0.9256 | 0.9261 | 0.9727 | 0.0765 | 0.2598 |

## False-positive rate on modern legitimate mail: PACE-X v2.1 minus comparator

| comparator | seed | delta | cluster_lo | cluster_hi |
|---|---|---|---|---|
| mnb | 777 | -0.3069 | -0.3454 | -0.2692 |
| mnb | 1234 | -0.2823 | -0.3154 | -0.2489 |
| mnb | 3407 | -0.2892 | -0.3283 | -0.2519 |
| mnb_cbr | 777 | -0.2016 | -0.2364 | -0.1702 |
| mnb_cbr | 1234 | -0.1827 | -0.2126 | -0.1548 |
| mnb_cbr | 3407 | -0.1923 | -0.2265 | -0.1570 |
| logreg | 777 | -0.0617 | -0.0770 | -0.0470 |
| logreg | 1234 | -0.0652 | -0.0814 | -0.0503 |
| logreg | 3407 | -0.0453 | -0.0560 | -0.0347 |
| logreg_cbr | 777 | -0.0227 | -0.0311 | -0.0136 |
| logreg_cbr | 1234 | -0.0230 | -0.0323 | -0.0139 |
| logreg_cbr | 3407 | -0.0238 | -0.0348 | -0.0135 |
| linsvm | 777 | -0.0459 | -0.0591 | -0.0333 |
| linsvm | 1234 | -0.0437 | -0.0551 | -0.0323 |
| linsvm | 3407 | -0.0306 | -0.0404 | -0.0213 |
| linsvm_cbr | 777 | -0.0185 | -0.0264 | -0.0112 |
| linsvm_cbr | 1234 | -0.0219 | -0.0301 | -0.0139 |
| linsvm_cbr | 3407 | -0.0044 | -0.0098 | 0.0008 |
| tfidf_word | 777 | -0.0975 | -0.1160 | -0.0801 |
| tfidf_word | 1234 | -0.0504 | -0.0636 | -0.0373 |
| tfidf_word | 3407 | -0.0473 | -0.0599 | -0.0348 |
| tfidf_word_cbr | 777 | -0.0177 | -0.0259 | -0.0096 |
| tfidf_word_cbr | 1234 | -0.0289 | -0.0402 | -0.0178 |
| tfidf_word_cbr | 3407 | -0.0068 | -0.0148 | 0.0019 |
| gbm | 777 | -0.0401 | -0.0561 | -0.0245 |
| gbm | 1234 | -0.0512 | -0.0653 | -0.0372 |
| gbm | 3407 | -0.0389 | -0.0534 | -0.0246 |

## PACE-X v2.1 minus comparator over training seeds (t interval)

| comparator | metric | seeds | mean_diff | sd | lo | hi | seeds_positive |
|---|---|---|---|---|---|---|---|
| G_both_main | within_f1 | 5 | -0.0004 | 0.0004 | -0.0009 | 0.0002 | 1 |
| G_both_main | temporal_f1 | 5 | -0.0003 | 0.0004 | -0.0008 | 0.0002 | 2 |
| G_both_main | campaign_holdout_f1 | 5 | -0.0004 | 0.0006 | -0.0012 | 0.0004 | 2 |
| G_both_main | loco_mean_f1 | 5 | 0.0016 | 0.0009 | 0.0005 | 0.0028 | 5 |
| G_both_main | loco_worst_f1 | 5 | 0.0044 | 0.0052 | -0.0021 | 0.0109 | 4 |
| G_both_main | modern_f1 | 3 | 0.0004 | 0.0002 | 0.0001 | 0.0008 | 3 |
| G_both_main | modern_fpr | 3 | -0.0026 | 0.0021 | -0.0078 | 0.0026 | 0 |
| G_both_main | Nazario_recall_fpr1 | 3 | 0.0483 | 0.0413 | -0.0543 | 0.1509 | 3 |
| G_both_static | within_f1 | 5 | -0.0004 | 0.0005 | -0.0011 | 0.0002 | 1 |
| G_both_static | temporal_f1 | 5 | -0.0002 | 0.0003 | -0.0006 | 0.0002 | 1 |
| G_both_static | campaign_holdout_f1 | 5 | 0.0000 | 0.0009 | -0.0011 | 0.0011 | 2 |
| G_both_static | loco_mean_f1 | 5 | 0.0086 | 0.0025 | 0.0054 | 0.0117 | 5 |
| G_both_static | loco_worst_f1 | 5 | 0.0204 | 0.0066 | 0.0122 | 0.0286 | 5 |
| G_both_static | modern_f1 | 3 | 0.0009 | 0.0002 | 0.0003 | 0.0015 | 3 |
| G_both_static | modern_fpr | 3 | -0.0004 | 0.0018 | -0.0049 | 0.0041 | 1 |
| G_both_static | Nazario_recall_fpr1 | 3 | 0.1272 | 0.0567 | -0.0136 | 0.2680 | 3 |
| G_camp_full | within_f1 | 5 | 0.0018 | 0.0018 | -0.0005 | 0.0041 | 5 |
| G_camp_full | temporal_f1 | 5 | -0.0004 | 0.0005 | -0.0010 | 0.0002 | 0 |
| G_camp_full | campaign_holdout_f1 | 5 | 0.0008 | 0.0012 | -0.0007 | 0.0023 | 4 |
| G_camp_full | loco_mean_f1 | 5 | -0.0003 | 0.0013 | -0.0019 | 0.0013 | 2 |
| G_camp_full | loco_worst_f1 | 5 | -0.0005 | 0.0044 | -0.0060 | 0.0049 | 3 |
| G_camp_full | modern_f1 | 3 | 0.0003 | 0.0004 | -0.0006 | 0.0013 | 2 |
| G_camp_full | modern_fpr | 3 | -0.0057 | 0.0029 | -0.0129 | 0.0015 | 0 |
| G_camp_full | Nazario_recall_fpr1 | 3 | 0.0052 | 0.0052 | -0.0077 | 0.0180 | 2 |
| G_camp_static | within_f1 | 5 | 0.0005 | 0.0004 | 0.0000 | 0.0010 | 5 |
| G_camp_static | temporal_f1 | 5 | -0.0009 | 0.0006 | -0.0017 | -0.0002 | 0 |
| G_camp_static | campaign_holdout_f1 | 5 | 0.0007 | 0.0007 | -0.0002 | 0.0016 | 4 |
| G_camp_static | loco_mean_f1 | 5 | 0.0092 | 0.0021 | 0.0065 | 0.0118 | 5 |
| G_camp_static | loco_worst_f1 | 5 | 0.0239 | 0.0108 | 0.0105 | 0.0372 | 5 |
| G_camp_static | modern_f1 | 3 | 0.0013 | 0.0003 | 0.0005 | 0.0022 | 3 |
| G_camp_static | modern_fpr | 3 | -0.0030 | 0.0035 | -0.0118 | 0.0058 | 1 |
| G_camp_static | Nazario_recall_fpr1 | 3 | 0.1320 | 0.0583 | -0.0128 | 0.2767 | 3 |
| G_loco_full | within_f1 | 5 | 0.0039 | 0.0037 | -0.0007 | 0.0085 | 5 |
| G_loco_full | temporal_f1 | 5 | 0.0010 | 0.0010 | -0.0003 | 0.0023 | 4 |
| G_loco_full | campaign_holdout_f1 | 5 | 0.0009 | 0.0005 | 0.0003 | 0.0015 | 5 |
| G_loco_full | loco_mean_f1 | 5 | -0.0014 | 0.0007 | -0.0023 | -0.0005 | 0 |
| G_loco_full | loco_worst_f1 | 5 | -0.0059 | 0.0026 | -0.0091 | -0.0028 | 0 |
| G_loco_full | modern_f1 | 3 | 0.0049 | 0.0033 | -0.0034 | 0.0132 | 3 |
| G_loco_full | modern_fpr | 3 | -0.0434 | 0.0327 | -0.1247 | 0.0378 | 0 |
| G_loco_full | Nazario_recall_fpr1 | 3 | 0.0060 | 0.0249 | -0.0559 | 0.0680 | 2 |
| G_loco_static | within_f1 | 5 | 0.0009 | 0.0013 | -0.0007 | 0.0025 | 4 |
| G_loco_static | temporal_f1 | 5 | -0.0005 | 0.0005 | -0.0011 | 0.0000 | 1 |
| G_loco_static | campaign_holdout_f1 | 5 | 0.0015 | 0.0006 | 0.0008 | 0.0023 | 5 |
| G_loco_static | loco_mean_f1 | 5 | 0.0077 | 0.0025 | 0.0047 | 0.0108 | 5 |
| G_loco_static | loco_worst_f1 | 5 | 0.0168 | 0.0079 | 0.0070 | 0.0266 | 5 |
| G_loco_static | modern_f1 | 3 | 0.0034 | 0.0004 | 0.0025 | 0.0043 | 3 |
| G_loco_static | modern_fpr | 3 | -0.0017 | 0.0015 | -0.0054 | 0.0020 | 0 |
| G_loco_static | Nazario_recall_fpr1 | 3 | 0.1255 | 0.0578 | -0.0182 | 0.2691 | 3 |
| G_rand_full | within_f1 | 5 | -0.0011 | 0.0005 | -0.0017 | -0.0006 | 0 |
| G_rand_full | temporal_f1 | 5 | 0.0031 | 0.0020 | 0.0006 | 0.0055 | 5 |
| G_rand_full | campaign_holdout_f1 | 5 | 0.0003 | 0.0024 | -0.0027 | 0.0032 | 3 |
| G_rand_full | loco_mean_f1 | 5 | 0.0161 | 0.0024 | 0.0132 | 0.0191 | 5 |
| G_rand_full | loco_worst_f1 | 5 | 0.0318 | 0.0034 | 0.0276 | 0.0360 | 5 |
| G_rand_full | modern_f1 | 3 | -0.0015 | 0.0006 | -0.0030 | 0.0000 | 0 |
| G_rand_full | modern_fpr | 3 | 0.0007 | 0.0050 | -0.0117 | 0.0130 | 1 |
| G_rand_full | Nazario_recall_fpr1 | 3 | 0.1641 | 0.0333 | 0.0813 | 0.2468 | 3 |
| G_rand_static | within_f1 | 5 | -0.0013 | 0.0005 | -0.0020 | -0.0007 | 0 |
| G_rand_static | temporal_f1 | 5 | 0.0023 | 0.0016 | 0.0003 | 0.0044 | 5 |
| G_rand_static | campaign_holdout_f1 | 5 | 0.0015 | 0.0048 | -0.0045 | 0.0074 | 3 |
| G_rand_static | loco_mean_f1 | 5 | 0.0145 | 0.0017 | 0.0124 | 0.0166 | 5 |
| G_rand_static | loco_worst_f1 | 5 | 0.0290 | 0.0040 | 0.0240 | 0.0339 | 5 |
| G_rand_static | modern_f1 | 3 | -0.0013 | 0.0008 | -0.0033 | 0.0007 | 0 |
| G_rand_static | modern_fpr | 3 | -0.0009 | 0.0065 | -0.0170 | 0.0153 | 1 |
| G_rand_static | Nazario_recall_fpr1 | 3 | 0.1363 | 0.0344 | 0.0509 | 0.2216 | 3 |
| PACEX2_ID | within_f1 | 5 | -0.0012 | 0.0014 | -0.0030 | 0.0005 | 1 |
| PACEX2_ID | temporal_f1 | 5 | 0.0038 | 0.0014 | 0.0020 | 0.0055 | 5 |
| PACEX2_ID | campaign_holdout_f1 | 5 | 0.0007 | 0.0040 | -0.0043 | 0.0057 | 3 |
| PACEX2_ID | loco_mean_f1 | 5 | 0.0178 | 0.0018 | 0.0156 | 0.0201 | 5 |
| PACEX2_ID | loco_worst_f1 | 5 | 0.0356 | 0.0063 | 0.0278 | 0.0433 | 5 |
| PACEX2_ID | modern_f1 | 3 | 0.0003 | 0.0003 | -0.0004 | 0.0011 | 3 |
| PACEX2_ID | modern_fpr | 3 | -0.0280 | 0.0043 | -0.0388 | -0.0172 | 0 |
| PACEX2_ID | Nazario_recall_fpr1 | 3 | 0.1682 | 0.0422 | 0.0634 | 0.2729 | 3 |
| PACEX_full | within_f1 | 3 | 0.0023 | 0.0011 | -0.0005 | 0.0051 | 3 |
| PACEX_full | modern_f1 | 3 | 0.0092 | 0.0031 | 0.0015 | 0.0169 | 3 |
| PACEX_full | modern_fpr | 3 | -0.0601 | 0.0039 | -0.0697 | -0.0504 | 0 |
| emb_lr | within_f1 | 3 | 0.0353 | 0.0010 | 0.0327 | 0.0378 | 3 |
| emb_lr | modern_f1 | 3 | 0.0649 | 0.0027 | 0.0581 | 0.0716 | 3 |
| emb_lr | modern_fpr | 3 | -0.2395 | 0.0044 | -0.2505 | -0.2286 | 0 |
| gbm | within_f1 | 3 | 0.0052 | 0.0032 | -0.0028 | 0.0132 | 3 |
| gbm | modern_f1 | 3 | 0.0152 | 0.0021 | 0.0100 | 0.0205 | 3 |
| gbm | modern_fpr | 3 | -0.0434 | 0.0067 | -0.0601 | -0.0266 | 0 |
| linsvm | within_f1 | 5 | 0.0018 | 0.0004 | 0.0012 | 0.0023 | 5 |
| linsvm | temporal_f1 | 5 | 0.0093 | 0.0017 | 0.0072 | 0.0115 | 5 |
| linsvm | campaign_holdout_f1 | 5 | 0.0021 | 0.0021 | -0.0004 | 0.0047 | 5 |
| linsvm | loco_mean_f1 | 5 | 0.0214 | 0.0025 | 0.0183 | 0.0245 | 5 |
| linsvm | loco_worst_f1 | 5 | 0.0387 | 0.0093 | 0.0271 | 0.0502 | 5 |
| linsvm | modern_f1 | 3 | 0.0029 | 0.0010 | 0.0005 | 0.0053 | 3 |
| linsvm | modern_fpr | 3 | -0.0401 | 0.0083 | -0.0606 | -0.0195 | 0 |
| linsvm | Nazario_recall_fpr1 | 3 | 0.1787 | 0.0538 | 0.0451 | 0.3124 | 3 |
| linsvm_cbr | within_f1 | 3 | 0.0018 | 0.0003 | 0.0010 | 0.0027 | 3 |
| linsvm_cbr | temporal_f1 | 5 | 0.0064 | 0.0015 | 0.0045 | 0.0083 | 5 |
| linsvm_cbr | campaign_holdout_f1 | 5 | 0.0025 | 0.0025 | -0.0005 | 0.0056 | 5 |
| linsvm_cbr | loco_mean_f1 | 5 | 0.0204 | 0.0022 | 0.0176 | 0.0232 | 5 |
| linsvm_cbr | loco_worst_f1 | 5 | 0.0348 | 0.0047 | 0.0290 | 0.0406 | 5 |
| linsvm_cbr | modern_f1 | 3 | 0.0001 | 0.0001 | -0.0003 | 0.0004 | 1 |
| linsvm_cbr | modern_fpr | 3 | -0.0149 | 0.0093 | -0.0380 | 0.0081 | 0 |
| linsvm_cbr | Nazario_recall_fpr1 | 3 | 0.1688 | 0.0634 | 0.0114 | 0.3262 | 3 |
| logreg | within_f1 | 5 | 0.0049 | 0.0035 | 0.0005 | 0.0093 | 5 |
| logreg | temporal_f1 | 5 | 0.0130 | 0.0022 | 0.0102 | 0.0158 | 5 |
| logreg | campaign_holdout_f1 | 5 | 0.0001 | 0.0036 | -0.0043 | 0.0045 | 2 |
| logreg | loco_mean_f1 | 5 | 0.0223 | 0.0019 | 0.0200 | 0.0246 | 5 |
| logreg | loco_worst_f1 | 5 | 0.0387 | 0.0105 | 0.0257 | 0.0517 | 5 |
| logreg | modern_f1 | 3 | 0.0065 | 0.0022 | 0.0011 | 0.0120 | 3 |
| logreg | modern_fpr | 3 | -0.0574 | 0.0106 | -0.0838 | -0.0310 | 0 |
| logreg | Nazario_recall_fpr1 | 3 | 0.1822 | 0.0290 | 0.1101 | 0.2542 | 3 |
| logreg_cbr | within_f1 | 3 | 0.0037 | 0.0008 | 0.0018 | 0.0056 | 3 |
| logreg_cbr | temporal_f1 | 5 | 0.0085 | 0.0012 | 0.0071 | 0.0100 | 5 |
| logreg_cbr | campaign_holdout_f1 | 5 | 0.0035 | 0.0048 | -0.0025 | 0.0094 | 5 |
| logreg_cbr | loco_mean_f1 | 5 | 0.0168 | 0.0032 | 0.0128 | 0.0209 | 5 |
| logreg_cbr | loco_worst_f1 | 5 | 0.0353 | 0.0113 | 0.0213 | 0.0492 | 5 |
| logreg_cbr | modern_f1 | 3 | 0.0034 | 0.0041 | -0.0068 | 0.0136 | 2 |
| logreg_cbr | modern_fpr | 3 | -0.0232 | 0.0006 | -0.0246 | -0.0218 | 0 |
| logreg_cbr | Nazario_recall_fpr1 | 3 | 0.2279 | 0.0402 | 0.1280 | 0.3278 | 3 |
| mlp | within_f1 | 3 | 0.0045 | 0.0016 | 0.0004 | 0.0086 | 3 |
| mlp | modern_f1 | 3 | 0.0130 | 0.0046 | 0.0017 | 0.0244 | 3 |
| mlp | modern_fpr | 3 | -0.0252 | 0.0091 | -0.0477 | -0.0027 | 0 |
| mnb | within_f1 | 5 | 0.0157 | 0.0018 | 0.0134 | 0.0180 | 5 |
| mnb | temporal_f1 | 5 | 0.0190 | 0.0018 | 0.0168 | 0.0212 | 5 |
| mnb | campaign_holdout_f1 | 5 | 0.0004 | 0.0109 | -0.0131 | 0.0139 | 3 |
| mnb | loco_mean_f1 | 5 | 0.0151 | 0.0029 | 0.0115 | 0.0187 | 5 |
| mnb | loco_worst_f1 | 5 | 0.0233 | 0.0137 | 0.0064 | 0.0403 | 5 |
| mnb | modern_f1 | 3 | 0.0292 | 0.0013 | 0.0259 | 0.0326 | 3 |
| mnb | modern_fpr | 3 | -0.2928 | 0.0127 | -0.3242 | -0.2614 | 0 |
| mnb | Nazario_recall_fpr1 | 3 | 0.3506 | 0.0648 | 0.1897 | 0.5115 | 3 |
| mnb_cbr | within_f1 | 3 | 0.0145 | 0.0012 | 0.0116 | 0.0175 | 3 |
| mnb_cbr | temporal_f1 | 5 | 0.0104 | 0.0019 | 0.0080 | 0.0128 | 5 |
| mnb_cbr | campaign_holdout_f1 | 5 | -0.0003 | 0.0089 | -0.0113 | 0.0108 | 3 |
| mnb_cbr | loco_mean_f1 | 5 | 0.0135 | 0.0034 | 0.0092 | 0.0177 | 5 |
| mnb_cbr | loco_worst_f1 | 5 | 0.0072 | 0.0145 | -0.0107 | 0.0252 | 3 |
| mnb_cbr | modern_f1 | 3 | 0.0243 | 0.0020 | 0.0194 | 0.0293 | 3 |
| mnb_cbr | modern_fpr | 3 | -0.1922 | 0.0094 | -0.2157 | -0.1688 | 0 |
| mnb_cbr | Nazario_recall_fpr1 | 3 | 0.2932 | 0.0775 | 0.1008 | 0.4857 | 3 |
| rf | within_f1 | 3 | 0.0153 | 0.0026 | 0.0088 | 0.0217 | 3 |
| rf | modern_f1 | 3 | 0.0240 | 0.0003 | 0.0233 | 0.0248 | 3 |
| rf | modern_fpr | 3 | -0.0985 | 0.0137 | -0.1326 | -0.0644 | 0 |
| tfidf_word | within_f1 | 5 | 0.0094 | 0.0035 | 0.0051 | 0.0138 | 5 |
| tfidf_word | temporal_f1 | 5 | 0.0127 | 0.0017 | 0.0106 | 0.0148 | 5 |
| tfidf_word | campaign_holdout_f1 | 5 | 0.0045 | 0.0041 | -0.0005 | 0.0096 | 5 |
| tfidf_word | loco_mean_f1 | 5 | 0.0262 | 0.0018 | 0.0240 | 0.0284 | 5 |
| tfidf_word | loco_worst_f1 | 5 | 0.0340 | 0.0088 | 0.0231 | 0.0449 | 5 |
| tfidf_word | modern_f1 | 3 | 0.0072 | 0.0024 | 0.0011 | 0.0132 | 3 |
| tfidf_word | modern_fpr | 3 | -0.0651 | 0.0282 | -0.1350 | 0.0049 | 0 |
| tfidf_word | Nazario_recall_fpr1 | 3 | 0.2803 | 0.0598 | 0.1316 | 0.4290 | 3 |
| tfidf_word_cbr | within_f1 | 3 | 0.0082 | 0.0020 | 0.0033 | 0.0130 | 3 |
| tfidf_word_cbr | temporal_f1 | 5 | 0.0070 | 0.0019 | 0.0046 | 0.0094 | 5 |
| tfidf_word_cbr | campaign_holdout_f1 | 5 | 0.0037 | 0.0023 | 0.0009 | 0.0066 | 5 |
| tfidf_word_cbr | loco_mean_f1 | 5 | 0.0241 | 0.0025 | 0.0210 | 0.0272 | 5 |
| tfidf_word_cbr | loco_worst_f1 | 5 | 0.0384 | 0.0049 | 0.0323 | 0.0445 | 5 |
| tfidf_word_cbr | modern_f1 | 3 | 0.0020 | 0.0023 | -0.0037 | 0.0076 | 3 |
| tfidf_word_cbr | modern_fpr | 3 | -0.0178 | 0.0111 | -0.0453 | 0.0097 | 0 |
| tfidf_word_cbr | Nazario_recall_fpr1 | 3 | 0.2730 | 0.0657 | 0.1097 | 0.4362 | 3 |
| transformer | within_f1 | 5 | 0.0001 | 0.0021 | -0.0025 | 0.0027 | 2 |
| transformer | temporal_f1 | 3 | 0.0018 | 0.0031 | -0.0060 | 0.0095 | 2 |
| transformer | campaign_holdout_f1 | 3 | -0.0020 | 0.0027 | -0.0086 | 0.0046 | 1 |
| transformer | loco_mean_f1 | 3 | 0.0034 | 0.0114 | -0.0250 | 0.0318 | 1 |
| transformer | loco_worst_f1 | 3 | 0.0137 | 0.0402 | -0.0861 | 0.1135 | 1 |
| transformer | modern_f1 | 3 | 0.0072 | 0.0024 | 0.0012 | 0.0131 | 3 |
| transformer | modern_fpr | 3 | -0.0053 | 0.0079 | -0.0249 | 0.0144 | 1 |
| transformer | Nazario_recall_fpr1 | 3 | 0.1701 | 0.0753 | -0.0169 | 0.3572 | 3 |

## Fine-tuned encoders

| model | within_f1 | loco_mean_f1 | loco_worst_f1 | temporal_f1 | campaign_holdout_f1 | modern_f1 | modern_fpr | Nazario_recall_fpr1 |
|---|---|---|---|---|---|---|---|---|
| PACEX2 | 0.9874 | 0.9316 | 0.8673 | 0.9284 | 0.9595 | 0.9805 | 0.0683 | 0.4276 |
| transformer | 0.9887 | 0.9363 | 0.8698 | 0.9231 | 0.9617 | 0.9746 | 0.0783 | 0.1721 |
| tx_roberta-base | 0.9871 | 0.9320 | 0.8872 | 0.9259 | 0.9643 | 0.9763 | 0.0580 | 0.3506 |
