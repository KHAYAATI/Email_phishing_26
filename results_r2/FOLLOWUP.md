# Follow-up checks (exploratory, tag r2)

Rules: `configs/extension_r2_plan.yaml`, written before the run. The verdicts of H1-H4 come from r1 and do not change.

## Outcomes

| check | statement | outcome |
|---|---|---|
| F1 | average of the two models above DistilBERT, grouped split | met |
| F2 | average of the two models best on the worst LOCO corpus | not met |
| F3 | PACE-X v2.1 below every reweighted linear model on modern FPR | met |
| F4 | batch test detects every external set, not two halves of the reference | met |
| F5 | novelty term improves LOCO mean F1 | met |

## F1. Average of PACE-X v2.1 and DistilBERT, grouped split, new seeds

| A | B | seed | delta | cluster_lo | cluster_hi |
|---|---|---|---|---|---|
| average | transformer | 101 | 0.0048 | 0.0024 | 0.0088 |
| average | transformer | 2027 | 0.0016 | 0.0008 | 0.0028 |
| average | PACEX2 | 101 | 0.0014 | 0.0002 | 0.0030 |
| average | PACEX2 | 2027 | 0.0030 | 0.0009 | 0.0057 |

## F2. Worst held-out corpus (seed 3407 is that of r1 and does not enter the rule)

| seed | model | loco_mean | loco_worst | worst_corpus |
|---|---|---|---|---|
| 3407 | PACEX2 | 0.9316 | 0.8673 | SpamAssasin |
| 3407 | transformer | 0.9363 | 0.8698 | SpamAssasin |
| 3407 | average | 0.9429 | 0.8791 | SpamAssasin |
| 777 | PACEX2 | 0.9326 | 0.8764 | SpamAssasin |
| 777 | transformer | 0.9161 | 0.8169 | SpamAssasin |
| 777 | average | 0.9312 | 0.8387 | SpamAssasin |
| 1234 | PACEX2 | 0.9312 | 0.8762 | SpamAssasin |
| 1234 | transformer | 0.9328 | 0.8920 | SpamAssasin |
| 1234 | average | 0.9410 | 0.9031 | SpamAssasin |

## F3. False positives on modern legitimate mail, linear models with the same weights (mean over seeds)

| model | fpr_all | fpr_without_spaphish | f1_all | seeds |
|---|---|---|---|---|
| PACEX2 | 0.0713 | 0.0674 | 0.9799 | 3 |
| linsvm | 0.1113 | 0.1047 | 0.9770 | 3 |
| linsvm_cbr | 0.0862 | 0.0807 | 0.9798 | 3 |
| logreg | 0.1287 | 0.1233 | 0.9733 | 3 |
| logreg_cbr | 0.0945 | 0.0881 | 0.9765 | 3 |
| mnb | 0.3641 | 0.3322 | 0.9507 | 3 |
| mnb_cbr | 0.2635 | 0.2629 | 0.9555 | 3 |
| tfidf_word | 0.1363 | 0.1260 | 0.9727 | 3 |
| tfidf_word_cbr | 0.0891 | 0.0848 | 0.9779 | 3 |

## F4. Detection of a shift from a batch of messages

| set | messages_per_side | auroc_mean | auroc_p05 | auroc_p95 |
|---|---|---|---|---|
| reference, two halves | 200 | 0.4756 | 0.4017 | 0.5538 |
| ApacheLists | 200 | 0.9840 | 0.9766 | 0.9901 |
| PhishFuzzer_LLM | 200 | 0.9734 | 0.9649 | 0.9826 |
| PhishFuzzer_human | 200 | 0.8987 | 0.8759 | 0.9214 |
| PhishingPot | 200 | 0.9483 | 0.9414 | 0.9579 |
| hf_drorrabin | 200 | 0.9820 | 0.9753 | 0.9885 |
| hf_jmmrcp_ibm | 200 | 0.9457 | 0.9297 | 0.9612 |
| kaggle_greco_human_llm | 200 | 0.9971 | 0.9950 | 0.9991 |
| mendeley_spaphish | 200 | 0.9978 | 0.9955 | 1.0000 |

The test detects that a source is new, not that the classifier is wrong on it.

## F5. Novelty-conditioned gate minus static gate (same experts, weights and regimes)

| protocol | seed | delta | cluster_lo | cluster_hi |
|---|---|---|---|---|
| loco | 3407 | 0.0107 | 0.0082 | 0.0136 |
| loco | 777 | 0.0090 | 0.0069 | 0.0114 |
| loco | 1234 | 0.0080 | 0.0056 | 0.0106 |
| temporal | 3407 | 0.0003 | -0.0008 | 0.0013 |
| temporal | 777 | -0.0002 | -0.0018 | 0.0013 |
| temporal | 1234 | -0.0004 | -0.0026 | 0.0012 |
| campaign_holdout | 3407 | 0.0005 | -0.0006 | 0.0015 |
| campaign_holdout | 777 | -0.0000 | -0.0011 | 0.0011 |
| campaign_holdout | 1234 | 0.0012 | -0.0006 | 0.0038 |
| within | 3407 | -0.0005 | -0.0012 | 0.0001 |
| within | 777 | 0.0002 | -0.0003 | 0.0009 |
| within | 1234 | -0.0003 | -0.0010 | 0.0004 |
| fused | 3407 | 0.0007 | 0.0000 | 0.0014 |
| fused | 777 | 0.0010 | 0.0004 | 0.0017 |
| fused | 1234 | 0.0011 | 0.0002 | 0.0021 |

## Shift protocols over training seeds: F1 of PACE-X v2.1 minus comparator

| protocol | comparator | seeds | mean | sd | lowest | highest | intervals_above_0 | intervals_below_0 |
|---|---|---|---|---|---|---|---|---|
| campaign_holdout | PACEX2_ID | 5 | 0.0007 | 0.0040 | -0.0035 | 0.0070 | 0 | 1 |
| campaign_holdout | average | 3 | -0.0035 | 0.0026 | -0.0061 | -0.0009 | 0 | 2 |
| campaign_holdout | linsvm | 5 | 0.0021 | 0.0021 | 0.0005 | 0.0057 | 0 | 0 |
| campaign_holdout | logreg | 5 | 0.0001 | 0.0036 | -0.0038 | 0.0056 | 1 | 0 |
| campaign_holdout | mnb | 5 | 0.0004 | 0.0109 | -0.0122 | 0.0113 | 3 | 0 |
| campaign_holdout | transformer | 3 | -0.0020 | 0.0027 | -0.0045 | 0.0007 | 0 | 1 |
| loco | PACEX2_ID | 5 | 0.0178 | 0.0018 | 0.0158 | 0.0206 | 5 | 0 |
| loco | average | 3 | -0.0066 | 0.0069 | -0.0113 | 0.0013 | 0 | 2 |
| loco | linsvm | 5 | 0.0214 | 0.0025 | 0.0189 | 0.0251 | 5 | 0 |
| loco | logreg | 5 | 0.0223 | 0.0019 | 0.0204 | 0.0246 | 5 | 0 |
| loco | mnb | 5 | 0.0151 | 0.0029 | 0.0111 | 0.0187 | 5 | 0 |
| loco | transformer | 3 | 0.0034 | 0.0114 | -0.0047 | 0.0165 | 1 | 0 |
| temporal | PACEX2_ID | 5 | 0.0038 | 0.0014 | 0.0018 | 0.0056 | 3 | 0 |
| temporal | average | 3 | -0.0022 | 0.0024 | -0.0043 | 0.0004 | 0 | 1 |
| temporal | linsvm | 5 | 0.0093 | 0.0017 | 0.0074 | 0.0118 | 5 | 0 |
| temporal | logreg | 5 | 0.0130 | 0.0022 | 0.0105 | 0.0165 | 5 | 0 |
| temporal | mnb | 5 | 0.0190 | 0.0018 | 0.0162 | 0.0205 | 5 | 0 |
| temporal | transformer | 3 | 0.0018 | 0.0031 | -0.0006 | 0.0053 | 0 | 0 |

## DistilBERT in mixed precision against r1 (temporal split, seed 3407)

| f1_mixed_precision | f1_full_precision_r1 | decisions_changed | messages |
|---|---|---|---|
| 0.9284 | 0.9231 | 497 | 33713 |

## Unseen phishing corpus (Nazario) with each corpus of legitimate mail

| legitimate_mail_from | model | roc_auc | pr_auc | recall_fpr1 | recall_at_0.5 | fpr_at_0.5 |
|---|---|---|---|---|---|---|
| CEAS_08 | PACEX2 | 0.9622 | 0.6493 | 0.2678 | 0.7962 | 0.0585 |
| CEAS_08 | linsvm | 0.9351 | 0.5161 | 0.1695 | 0.7361 | 0.0801 |
| CEAS_08 | linsvm_cbr | 0.9393 | 0.5309 | 0.1824 | 0.7510 | 0.0795 |
| CEAS_08 | logreg | 0.9347 | 0.5007 | 0.1565 | 0.7536 | 0.0848 |
| CEAS_08 | logreg_cbr | 0.9397 | 0.5282 | 0.1792 | 0.7574 | 0.0779 |
| CEAS_08 | mnb | 0.9250 | 0.3996 | 0.0556 | 0.4787 | 0.0492 |
| Enron | PACEX2 | 0.9795 | 0.8404 | 0.6488 | 0.7497 | 0.0163 |
| Enron | linsvm | 0.9678 | 0.7665 | 0.5162 | 0.6882 | 0.0189 |
| Enron | linsvm_cbr | 0.9651 | 0.7486 | 0.4974 | 0.6966 | 0.0226 |
| Enron | logreg | 0.9624 | 0.7292 | 0.4580 | 0.6235 | 0.0193 |
| Enron | logreg_cbr | 0.9656 | 0.7291 | 0.4386 | 0.7180 | 0.0304 |
| Enron | mnb | 0.9194 | 0.5593 | 0.2484 | 0.2807 | 0.0126 |
| Ling | PACEX2 | 0.9565 | 0.9505 | 0.7012 | 0.7484 | 0.0192 |
| Ling | linsvm | 0.9124 | 0.8819 | 0.2995 | 0.7393 | 0.0812 |
| Ling | linsvm_cbr | 0.9194 | 0.8903 | 0.3221 | 0.7490 | 0.0733 |
| Ling | logreg | 0.8895 | 0.8462 | 0.2070 | 0.6617 | 0.0683 |
| Ling | logreg_cbr | 0.9069 | 0.8801 | 0.3163 | 0.6882 | 0.0566 |
| Ling | mnb | 0.8659 | 0.8134 | 0.2225 | 0.3991 | 0.0296 |
| SpamAssasin (r1 pairing) | PACEX2 | 0.9239 | 0.8458 | 0.4276 | 0.7613 | 0.1051 |
| SpamAssasin (r1 pairing) | linsvm | 0.8861 | 0.7630 | 0.2568 | 0.7225 | 0.1439 |
| SpamAssasin (r1 pairing) | linsvm_cbr | 0.8905 | 0.7709 | 0.2658 | 0.7316 | 0.1442 |
| SpamAssasin (r1 pairing) | logreg | 0.8901 | 0.7695 | 0.2684 | 0.6805 | 0.1194 |
| SpamAssasin (r1 pairing) | logreg_cbr | 0.8885 | 0.7578 | 0.2380 | 0.6559 | 0.1031 |
| SpamAssasin (r1 pairing) | mnb | 0.8696 | 0.6797 | 0.1210 | 0.3771 | 0.0562 |
| SpamAssasin (r1 pairing) | transformer | 0.9290 | 0.7969 | 0.1721 | 0.8131 | 0.1024 |
| TREC_05 | PACEX2 | 0.9792 | 0.7420 | 0.6151 | 0.7594 | 0.0232 |
| TREC_05 | linsvm | 0.9668 | 0.6274 | 0.4806 | 0.8047 | 0.0440 |
| TREC_05 | linsvm_cbr | 0.9674 | 0.6293 | 0.4890 | 0.8040 | 0.0442 |
| TREC_05 | logreg | 0.9619 | 0.5869 | 0.4463 | 0.7348 | 0.0379 |
| TREC_05 | logreg_cbr | 0.9642 | 0.5973 | 0.4528 | 0.7471 | 0.0381 |
| TREC_05 | mnb | 0.9335 | 0.4052 | 0.2529 | 0.4774 | 0.0321 |
| TREC_06 | PACEX2 | 0.9669 | 0.8201 | 0.6164 | 0.7154 | 0.0171 |
| TREC_06 | linsvm | 0.9385 | 0.7341 | 0.4715 | 0.7238 | 0.0464 |
| TREC_06 | linsvm_cbr | 0.9413 | 0.7396 | 0.4780 | 0.7309 | 0.0467 |
| TREC_06 | logreg | 0.9270 | 0.7016 | 0.4340 | 0.6850 | 0.0462 |
| TREC_06 | logreg_cbr | 0.9445 | 0.7430 | 0.4890 | 0.7109 | 0.0370 |
| TREC_06 | mnb | 0.9048 | 0.5877 | 0.2736 | 0.4476 | 0.0282 |
| TREC_07 | PACEX2 | 0.9621 | 0.6510 | 0.4754 | 0.7109 | 0.0480 |
| TREC_07 | linsvm | 0.9342 | 0.5141 | 0.3195 | 0.6675 | 0.0721 |
| TREC_07 | linsvm_cbr | 0.9374 | 0.5272 | 0.3312 | 0.6895 | 0.0736 |
| TREC_07 | logreg | 0.9370 | 0.5328 | 0.3376 | 0.7083 | 0.0770 |
| TREC_07 | logreg_cbr | 0.9384 | 0.5219 | 0.3603 | 0.6889 | 0.0732 |
| TREC_07 | mnb | 0.9214 | 0.3503 | 0.1235 | 0.3551 | 0.0365 |
