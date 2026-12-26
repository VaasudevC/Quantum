# Phase 4, study 2 (few patients): cloud summary

Run on branch `limited-data-pilot`, 26 Dec 2026, 20:15–22:01 UTC. Rows: 1,440 from the first round already in the repo, and 4,320 from
this run (`results/small/rows_cloud_vm.jsonl`). `python -m pilot.run --study small --list`: **5760/5760 finished**. Failed units:
**0** (no `FAILED_*.log`). `tests.test_pilot` ended with ALL OK. No code, rule, question, size or angle scale was changed. The vault was
not used, and no `CONFIRM.json` was created.

Tables copied from `notebooks/05_small_data_results.ipynb` (executed with `scripts/execute_notebooks.py`). 20 of 20 patient groups were finished
at every size.

## Average test AUC per question and training size (n = training patients)

### MI vs healthy

| n | 50 | 100 | 200 | 300 |
|---|---|---|---|---|
| model |  |  |  |  |
| rf | 0.882 | 0.899 | 0.915 | 0.919 |
| gp | 0.881 | 0.894 | 0.911 | 0.919 |
| rf_all | 0.879 | 0.906 | 0.926 | 0.934 |
| svm_rbf | 0.876 | 0.895 | 0.911 | 0.921 |
| vqc_poster | 0.875 | 0.899 | 0.910 | 0.914 |
| vqc_lead_shuf | 0.872 | 0.892 | 0.908 | 0.918 |
| vqc_lead | 0.872 | 0.894 | 0.916 | 0.918 |
| lr_pairs | 0.871 | 0.883 | 0.905 | 0.911 |
| xgb | 0.866 | 0.888 | 0.911 | 0.919 |
| qk_lead_shuf | 0.865 | 0.885 | 0.901 | 0.911 |
| xgb_all | 0.865 | 0.898 | 0.926 | 0.937 |
| lr | 0.863 | 0.874 | 0.894 | 0.902 |
| lr_all | 0.859 | 0.891 | 0.916 | 0.924 |
| qk_lead | 0.856 | 0.876 | 0.890 | 0.901 |
| vqc_lead_noent | 0.851 | 0.884 | 0.905 | 0.911 |
| quad | 0.827 | 0.872 | 0.892 | 0.901 |
| lr2 | 0.798 | 0.848 | 0.880 | 0.898 |
| qk_lead_noent | 0.786 | 0.810 | 0.831 | 0.840 |

### Anterior vs other MI

| n | 50 | 100 | 200 | 300 |
|---|---|---|---|---|
| model |  |  |  |  |
| rf_all | 0.884 | 0.910 | 0.934 | 0.940 |
| xgb_all | 0.875 | 0.905 | 0.932 | 0.939 |
| rf | 0.869 | 0.894 | 0.908 | 0.916 |
| xgb | 0.860 | 0.881 | 0.901 | 0.908 |
| vqc_lead | 0.836 | 0.859 | 0.874 | 0.881 |
| vqc_poster | 0.833 | 0.857 | 0.879 | 0.884 |
| lr_all | 0.832 | 0.867 | 0.896 | 0.906 |
| gp | 0.829 | 0.853 | 0.875 | 0.886 |
| vqc_lead_shuf | 0.822 | 0.850 | 0.865 | 0.868 |
| qk_lead | 0.819 | 0.844 | 0.859 | 0.868 |
| svm_rbf | 0.818 | 0.842 | 0.867 | 0.880 |
| qk_lead_shuf | 0.815 | 0.837 | 0.858 | 0.870 |
| lr_pairs | 0.810 | 0.844 | 0.862 | 0.876 |
| lr | 0.810 | 0.828 | 0.848 | 0.856 |
| vqc_lead_noent | 0.799 | 0.833 | 0.852 | 0.861 |
| quad | 0.755 | 0.797 | 0.833 | 0.846 |
| lr2 | 0.726 | 0.799 | 0.837 | 0.856 |
| qk_lead_noent | 0.679 | 0.706 | 0.716 | 0.729 |

### Inferior vs other MI

| n | 50 | 100 | 200 | 300 |
|---|---|---|---|---|
| model |  |  |  |  |
| xgb_all | 0.858 | 0.904 | 0.934 | 0.944 |
| rf_all | 0.841 | 0.889 | 0.928 | 0.941 |
| lr_all | 0.834 | 0.874 | 0.905 | 0.915 |
| vqc_lead | 0.759 | 0.784 | 0.814 | 0.827 |
| svm_rbf | 0.736 | 0.787 | 0.809 | 0.826 |
| vqc_lead_shuf | 0.734 | 0.775 | 0.801 | 0.819 |
| qk_lead_shuf | 0.730 | 0.772 | 0.796 | 0.815 |
| rf | 0.724 | 0.766 | 0.810 | 0.830 |
| vqc_poster | 0.722 | 0.767 | 0.807 | 0.820 |
| lr_pairs | 0.721 | 0.765 | 0.798 | 0.812 |
| lr | 0.719 | 0.760 | 0.792 | 0.805 |
| xgb | 0.717 | 0.760 | 0.811 | 0.837 |
| vqc_lead_noent | 0.717 | 0.766 | 0.798 | 0.815 |
| qk_lead | 0.716 | 0.740 | 0.767 | 0.781 |
| quad | 0.703 | 0.738 | 0.783 | 0.796 |
| gp | 0.684 | 0.790 | 0.821 | 0.839 |
| lr2 | 0.677 | 0.719 | 0.767 | 0.799 |
| qk_lead_noent | 0.603 | 0.663 | 0.688 | 0.710 |

### Lateral vs other MI

| n | 50 | 100 | 200 | 300 |
|---|---|---|---|---|
| model |  |  |  |  |
| gp | 0.813 | 0.842 | 0.867 | 0.875 |
| vqc_lead | 0.795 | 0.822 | 0.858 | 0.870 |
| rf | 0.793 | 0.832 | 0.856 | 0.871 |
| xgb | 0.792 | 0.828 | 0.853 | 0.871 |
| vqc_lead_shuf | 0.787 | 0.825 | 0.855 | 0.865 |
| svm_rbf | 0.780 | 0.813 | 0.849 | 0.859 |
| lr_pairs | 0.777 | 0.819 | 0.850 | 0.861 |
| qk_lead | 0.776 | 0.818 | 0.848 | 0.858 |
| lr | 0.770 | 0.816 | 0.841 | 0.851 |
| vqc_poster | 0.766 | 0.837 | 0.855 | 0.870 |
| qk_lead_shuf | 0.765 | 0.807 | 0.840 | 0.854 |
| vqc_lead_noent | 0.761 | 0.802 | 0.835 | 0.847 |
| rf_all | 0.704 | 0.782 | 0.838 | 0.856 |
| quad | 0.699 | 0.778 | 0.787 | 0.833 |
| lr_all | 0.698 | 0.773 | 0.825 | 0.840 |
| xgb_all | 0.683 | 0.794 | 0.843 | 0.869 |
| qk_lead_noent | 0.655 | 0.682 | 0.717 | 0.725 |
| lr2 | 0.655 | 0.704 | 0.753 | 0.792 |

## Comparison table (quantum minus rival, average test AUC over 20 groups; `vs_best_lo`/`vs_best_hi` = 95% interval of `vs_best`)

`vs_same_size` = against `quad`; `vs_xgb_same_inputs` = against XGBoost on the same 32 inputs; `vs_no_entanglement` = against the
model's no-CNOT version; `vs_shuffled_leads` = against its shuffled-lead version.

|  | task | n | quantum | best_classical | groups | vs_best | vs_best_lo | vs_best_hi | vs_best_same_features | vs_same_size | vs_xgb_same_inputs | vs_lr2_twin | vs_no_entanglement | vs_shuffled_leads |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | MI | 50 | vqc_lead | rf | 20 | -0.011 | -0.023 | 0.001 | -0.011 | 0.044 | 0.006 | 0.073 | 0.021 | -0.000 |
| 1 | MI | 50 | qk_lead | rf | 20 | -0.027 | -0.046 | -0.011 | -0.027 | 0.029 | -0.010 | 0.058 | 0.070 | -0.010 |
| 2 | MI | 100 | vqc_lead | rf_all | 20 | -0.013 | -0.021 | -0.005 | -0.006 | 0.021 | 0.006 | 0.046 | 0.009 | 0.002 |
| 3 | MI | 100 | qk_lead | rf_all | 20 | -0.030 | -0.039 | -0.021 | -0.023 | 0.004 | -0.011 | 0.029 | 0.066 | -0.009 |
| 4 | MI | 200 | vqc_lead | xgb_all | 20 | -0.010 | -0.016 | -0.005 | 0.001 | 0.024 | 0.005 | 0.036 | 0.011 | 0.007 |
| 5 | MI | 200 | qk_lead | xgb_all | 20 | -0.036 | -0.044 | -0.029 | -0.024 | -0.002 | -0.020 | 0.010 | 0.060 | -0.011 |
| 6 | MI | 300 | vqc_lead | xgb_all | 20 | -0.018 | -0.026 | -0.013 | -0.002 | 0.017 | -0.001 | 0.021 | 0.007 | 0.001 |
| 7 | MI | 300 | qk_lead | xgb_all | 20 | -0.036 | -0.041 | -0.032 | -0.020 | -0.001 | -0.019 | 0.003 | 0.061 | -0.011 |
| 8 | anterior | 50 | vqc_lead | rf_all | 20 | -0.048 | -0.065 | -0.031 | -0.033 | 0.080 | -0.025 | 0.110 | 0.037 | 0.014 |
| 9 | anterior | 50 | qk_lead | rf_all | 20 | -0.064 | -0.079 | -0.050 | -0.050 | 0.064 | -0.041 | 0.093 | 0.141 | 0.005 |
| 10 | anterior | 100 | vqc_lead | rf_all | 20 | -0.052 | -0.065 | -0.037 | -0.035 | 0.062 | -0.022 | 0.060 | 0.026 | 0.009 |
| 11 | anterior | 100 | qk_lead | rf_all | 20 | -0.067 | -0.082 | -0.052 | -0.050 | 0.046 | -0.037 | 0.045 | 0.138 | 0.007 |
| 12 | anterior | 200 | vqc_lead | rf_all | 20 | -0.061 | -0.071 | -0.049 | -0.034 | 0.041 | -0.028 | 0.037 | 0.022 | 0.008 |
| 13 | anterior | 200 | qk_lead | rf_all | 20 | -0.076 | -0.089 | -0.061 | -0.049 | 0.026 | -0.043 | 0.022 | 0.143 | 0.001 |
| 14 | anterior | 300 | vqc_lead | rf_all | 20 | -0.059 | -0.069 | -0.048 | -0.035 | 0.035 | -0.027 | 0.025 | 0.020 | 0.013 |
| 15 | anterior | 300 | qk_lead | rf_all | 20 | -0.072 | -0.083 | -0.060 | -0.047 | 0.022 | -0.040 | 0.012 | 0.139 | -0.002 |
| 16 | inferior | 50 | vqc_lead | xgb_all | 20 | -0.099 | -0.117 | -0.079 | 0.023 | 0.056 | 0.041 | 0.082 | 0.042 | 0.025 |
| 17 | inferior | 50 | qk_lead | xgb_all | 20 | -0.142 | -0.164 | -0.117 | -0.019 | 0.013 | -0.001 | 0.039 | 0.113 | -0.014 |
| 18 | inferior | 100 | vqc_lead | xgb_all | 20 | -0.121 | -0.138 | -0.103 | -0.006 | 0.046 | 0.024 | 0.065 | 0.018 | 0.009 |
| 19 | inferior | 100 | qk_lead | xgb_all | 20 | -0.165 | -0.183 | -0.145 | -0.050 | 0.002 | -0.020 | 0.021 | 0.077 | -0.032 |
| 20 | inferior | 200 | vqc_lead | xgb_all | 20 | -0.120 | -0.130 | -0.111 | -0.007 | 0.031 | 0.003 | 0.047 | 0.016 | 0.013 |
| 21 | inferior | 200 | qk_lead | xgb_all | 20 | -0.167 | -0.183 | -0.152 | -0.054 | -0.017 | -0.045 | -0.001 | 0.079 | -0.029 |
| 22 | inferior | 300 | vqc_lead | xgb_all | 20 | -0.116 | -0.124 | -0.108 | -0.011 | 0.031 | -0.009 | 0.028 | 0.013 | 0.009 |
| 23 | inferior | 300 | qk_lead | xgb_all | 20 | -0.163 | -0.175 | -0.152 | -0.058 | -0.015 | -0.056 | -0.018 | 0.071 | -0.034 |
| 24 | lateral | 50 | vqc_lead | gp | 20 | -0.019 | -0.035 | -0.007 | -0.019 | 0.095 | 0.003 | 0.140 | 0.033 | 0.007 |
| 25 | lateral | 50 | qk_lead | gp | 20 | -0.038 | -0.052 | -0.023 | -0.038 | 0.077 | -0.016 | 0.121 | 0.120 | 0.010 |
| 26 | lateral | 100 | vqc_lead | gp | 20 | -0.020 | -0.033 | -0.005 | -0.020 | 0.044 | -0.006 | 0.118 | 0.019 | -0.003 |
| 27 | lateral | 100 | qk_lead | gp | 20 | -0.023 | -0.037 | -0.012 | -0.023 | 0.040 | -0.010 | 0.114 | 0.136 | 0.011 |
| 28 | lateral | 200 | vqc_lead | gp | 20 | -0.008 | -0.015 | -0.001 | -0.008 | 0.072 | 0.005 | 0.105 | 0.023 | 0.003 |
| 29 | lateral | 200 | qk_lead | gp | 20 | -0.019 | -0.027 | -0.011 | -0.019 | 0.061 | -0.006 | 0.094 | 0.131 | 0.008 |
| 30 | lateral | 300 | vqc_lead | gp | 20 | -0.005 | -0.014 | 0.004 | -0.005 | 0.037 | -0.000 | 0.078 | 0.023 | 0.005 |
| 31 | lateral | 300 | qk_lead | gp | 20 | -0.016 | -0.027 | -0.006 | -0.016 | 0.026 | -0.012 | 0.066 | 0.134 | 0.004 |

## GO table

|  | task | quantum | sizes_passed | GO |
|---|---|---|---|---|
| 0 | MI | qk_lead | [] | False |
| 1 | MI | vqc_lead | [] | False |
| 2 | anterior | qk_lead | [] | False |
| 3 | anterior | vqc_lead | [] | False |
| 4 | inferior | qk_lead | [] | False |
| 5 | inferior | vqc_lead | [] | False |
| 6 | lateral | qk_lead | [] | False |
| 7 | lateral | vqc_lead | [] | False |

Notebook verdict: **NO GO: this design does not earn the final test.**

## In three sentences

1. There is no GO: no question passes the rule at any training size for either quantum model, and every quantum model is 0.005 to 0.167 AUC below the best classical model.
2. Both circuits beat their no-CNOT versions in all 16 question-and-size cells, `vqc_lead` by 0.007 to 0.042 AUC and `qk_lead` by 0.060 to 0.143.
3. `vqc_lead` beats the same-size model `quad` in all 16 cells (by 0.017 to 0.095) but is mixed against XGBoost on the same 32 inputs (8 ahead, 7 behind, 1 tied; −0.028 to +0.041), while `qk_lead` beats `quad` in 12 of 16 cells (−0.017 to +0.077) and is behind XGBoost on the same inputs in all 16 (−0.056 to −0.001).
