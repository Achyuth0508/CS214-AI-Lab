# Technical Audit Report — CS214 AI Lab Coursework

**Scope:** the 9 items in `Ai_course/`: 6 ZIP archives (Labs 4, 5, 6, 7, 8, 9) and 3 loose notebooks (Lab 11, Lab 12, AR time series). In total 38 notebooks (including 3 duplicate copies), the datasets and 3 question PDFs were read cell by cell. The `.ipynb_checkpoints` copies were inspected only to confirm they are autosave copies.
**Principle:** genuine errors were corrected and everything else was left as written. Each corrected cell has a short **Audit note** above it explaining the change.
**Original files:** untouched, backed up byte-for-byte in `Desktop/Ai_course_ORIGINAL_BACKUP/`.

## 1. Test environment

Python 3.12.10 in an isolated virtual environment: numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, scipy 1.18.1, statsmodels 0.15.0, torch 2.16.0 (CPU), scikit-learn-extra 0.3.1. Notebooks were executed top to bottom with `nbclient` in a fresh kernel.

## 2. AI techniques found in the project

Train/validation/test splitting, standardisation, PCA (eigen-decomposition); K-NN; multivariate-Gaussian Bayes classifier; Gaussian Naive Bayes; logistic regression; SVM with linear/RBF/polynomial kernels; PyTorch multilayer perceptrons (classification and regression); simple and multiple linear regression; polynomial regression; Pearson-correlation feature selection; K-Means, K-Medoids, agglomerative clustering (single/complete/average/ward), DBSCAN, purity and elbow analysis; autocorrelation (ACF) and autoregressive AR(p) forecasting with RMSE/MAPE. No search, logic or reinforcement-learning components are present.

## 3. Findings and corrections

Severity: **Critical** = wrong results or execution failure; **High** = significant methodological/implementation problem; **Medium** = reliability/maintainability; **Low** = presentation.

| # | Sev. | Where | Problem (evidence) | Correction | Verified result |
|---|---|---|---|---|---|
| 1 | Critical | Lab 6 Parts A–L (12 notebooks) | Validation precision computed as `precision_score(y_valid, y_valid)`, labels against themselves, so it is always **1.0000** | `precision_score(y_valid, y_valid_pred)` | Real values, e.g. Part C 0.9643, Part K 0.9688, Part B 0.9545 (G, H, L really are 1.0000) |
| 2 | Critical | Time-series cell 22 | RMSE = `sqrt(mean_absolute_error)`. Also `new_test` was defined but `test_new` used, so the cell ended in `NameError` and never printed results | `sqrt(mean_squared_error)`, correct variable name, `test.copy()` | Runs end to end (tested on a synthetic series, since the CSV is missing) |
| 3 | Critical | Time-series cell 19 | `coef[0]` / `coef[i+1]` positional indexing on a string-indexed Series: `KeyError` under pandas ≥ 3 | `coef.iloc[...]` (identical values) | Manual AR forecast matches `statsmodels` prediction (test) |
| 4 | Critical | Lab 9 `P1_Complete_Solution_Top2` NN | Unscaled inputs (~1000) saturate the sigmoid; every network predicts the mean: val RMSE **1.4299 for all 4 sizes**, test 1.4751 | Standardise on training data, 1000 SGD epochs, seed | val 0.6805, test **0.6586** (64 neurons) |
| 5 | High | Lab 9 `P1_Complete_Solution_Top2` NN | NN "train RMSE" used `y_train_pred` (the *linear-regression* output), giving constant 0.6591 | Uses `y_train_pred_nn` | 0.714 / 0.691 / 0.687 / 0.681 |
| 6 | High | Lab 9 `P2_Complete_Solution_All12` | Polynomial and NN cells had never been executed; NN on unscaled 12 features | Scaling + 1000 epochs, executed | NN val/test 0.7383/0.8097 → **0.5097/0.5244**; poly: degree 3, test 0.4285 |
| 7 | Critical | Lab 9 `P1_PartC_Neural_Network_Experiments_Top2` | `train_test_split`/`mean_squared_error` used before being imported (fails from a clean kernel); 3-D plot cell uses an undefined `regressor`; sigmoid version stuck at RMSE 1.43 | Imports, scaling, seed, fit `regressor` in the plot cell | Runs; sigmoid version val 0.65, test 0.61 |
| 8 | High | Lab 9 Problem 1 (3 notebooks) | Correlations computed on **all** rows, although Lab_9.pdf says training data only (leakage into feature selection) | Correlation on the training rows (same split) | Same top-2 features (C6H6(GT), PT08.S2(NMHC)), so results unchanged |
| 9 | Medium | Lab 9 P1_PartA, P1_PartB | "Actual vs predicted" plotted on **training** data (part_b: the last loop degree, not the best) | Plot test data with the best model | — |
| 10 | Critical | Lab 8 Part C | `X`, `y` used but never defined (defining cell deleted, see execution-count gap 48→50) | Definition cell restored (`y` kept 2-D to match the network output) | Runs (functional test on a format-compatible file) |
| 11 | Medium | Lab 8 Part C | `StandardScaler` fitted on the full data before splitting | Fit on the training split only | — |
| 12 | High | Lab 8 Part B | `mean_squared_error(..., squared=False)` was removed in scikit-learn 1.6 and now raises `TypeError` | `np.sqrt(mean_squared_error(...))` (same values; saved outputs kept) | Runs |
| 13 | High | Lab 11 | K-Means with one initialisation (`n_init="auto"` = 1) converged to a poor optimum at K=3: inertia **166.97**, setosa split in two, purity 0.6667 | `n_init=10` on every K-Means call | inertia **116.11**, purity **0.8333** |
| 14 | Medium | Lab 11 K-Medoids | Per-cluster cost used squared distance, but `inertia_` sums plain distances, so the parts did not add up (121.6 vs 113.9) | Euclidean distance | Parts sum to `inertia_` (test) |
| 15 | High | Lab 12 cells 13, 15 | Comparison chart hard-codes K-Means 0.4867 / K-Medoids 0.4267, which no notebook output supports (Lab 11 printed 0.6667 / 0.8467) | Verified K=3 values 0.8333 / 0.8467 | K-Medoids is best at K=3, not Agglomerative |
| 16 | High | Lab 6 Part M | LR / Original / validation entered as 0.9298; Part A printed 0.9561 | 0.9649 (Part A re-run, see #17) | All 24 entries checked against Parts A–L |
| 17 | Medium | Lab 6 Parts A, I | `LogisticRegression()` did not converge on unscaled features (`ConvergenceWarning`) | `max_iter=10000` | Part A validation accuracy 0.9561 → 0.9649 (test unchanged 0.9474) |
| 18 | High | Lab 7 Parts A, B, C | No random seed; Part C's typed values disagreed with its own saved output | `torch.manual_seed(42)`; Part C rebuilt from the seeded runs; title "Test" → "Validation"; "hiddne" key typo; chart labels | Table matches the Parts A/B outputs |
| 19 | High | Lab 5 Parts D, E | k chosen differently for validation (D: K=1, E: K=11) and test (K=7), so the validation result did not describe the tested model | K=7 for both, as in Part A | D validation: 0.9649 (was 0.9737 with K=1); test 0.9912 |
| 20 | Medium | Lab 5 Part b | Bayes posterior divided by Σp(x\|c) instead of the evidence Σp(x\|c)P(c) | Correct evidence | Posteriors sum to 1; predictions identical (91.23 / 90.35 %) |
| 21 | High | Lab 4 Part C | PCA input included the saved row index `Unnamed: 0` as a feature | Drop index and label | Leading eigenvalue 13.597 → 13.575 |
| 22 | High | Lab 4 Part C | Re-standardisation `columns[1:]` included the `diagnosis` label | `columns[2:]` | — |
| 23 | Medium | Lab 4 Part B | Validation CSV kept its row-index column (train/test dropped theirs), so the three scaled files had different columns | Dropped consistently | — |
| 24 | Low | Time-series cells 19–20 | RMSE/MAPE bar charts drawn 13 times inside the loop; MAPE plotted as a fraction on a "%" axis; scatter axes swapped and titled "Lag vs Current" | Charts drawn once, MAPE in %, axes/title fixed | — |

## 4. Identified but deliberately not changed

These are documented rather than "fixed", because changing them would alter what the coursework is or needs your judgement:

- **Lab 6, no cross-validation tuning.** The question asks for C (and γ, degree) to be tuned by cross-validation; every SVM uses the template defaults (`C=1.0, gamma='scale', degree=3`). This is a missing requirement, not a bug. Adding it would change every SVM result, so it is left for you (e.g. `GridSearchCV` on the training set).
- **Lab 7, two-hidden-layer networks on standardised data still collapse** to "always benign" (accuracy = class prior 0.62/0.63). The setup follows the instructor's template (sigmoid, `MSELoss`, SGD lr 0.01, 1000 full-batch epochs). Gradients vanish through two sigmoid layers at this learning rate. Using a sum-reduced loss (`reduction='sum'`, which is what the PDF's "Sum of Squared Error" literally means), a larger learning rate or more epochs would fix it. Recommended for the write-up.
- **Lab 9 `P1_PartC_Neural_Network_Experiments_Top2`** uses Adam (and ReLU in one version), while the PDF specifies a sigmoid layer with SGD for Problem 1. The compliant implementation is `P1_Complete_Solution_Top2`.
- **Lab 11, `optimal_k = 6`** is a judgement from the elbow plot. The elbow is not sharp, and purity naturally increases with K, so a short justification would help.
- **Lab 5 Part E** cannot be verified (no `WDBC_PCA2_*.csv`). Its saved outputs are identical to Part A on the original data, including both confusion matrices, so check which files were actually loaded.
- Low-level style issues left as written: unused imports, `list` used as a variable name (Lab 8), the global `model` inside `evaluate_model` (Lab 7), the duplicate training cell in `P1_Complete_Solution_Top2`, and the file `iris_dataset_2D` saved without an extension.

## 5. Correct components left unchanged

Lab 4 Part A (split 60/20/20 and its outputs); Lab 5 Parts A and C; the multivariate-Gaussian likelihoods and class priors in Part b; Lab 6 model code and all accuracy values (only the precision computation changed); the Lab 7 network architecture, training loop and metric code; Lab 8 Part A; Lab 9 linear/polynomial models, RMSE computation and best-degree selection; Lab 12 linkage comparison, dendrogram (cut at 6 gives 5 clusters, verified), DBSCAN and purity code (all outputs reproduced exactly); the AR-model training, the lag sweep and the `2/√T` autocorrelation heuristic.

## 6. Execution report

| Notebooks | Before | After |
|---|---|---|
| Lab 4 B, C | ran, but with bugs #21–23 | 0 errors when Part A's CSVs are present (tested with a reconstruction of the raw WDBC file that reproduces your split exactly, with identical feature means). They need Part A to be run first with your raw CSV. |
| Lab 5 A, b, C, D | ran | 0 errors; A, b and C reproduce the saved results exactly |
| Lab 6 A–M (13) | ran, wrong precision | 0 errors, re-executed |
| Lab 7 A, B, C | ran, not reproducible | 0 errors, seeded, re-executed |
| Lab 9 (5 notebooks) | `P1_PartC_Neural_Network_Experiments_Top2` failed (NameError); `pb-2-2` partly unexecuted | 0 errors, all re-executed |
| Lab 11 | ImportError on modern scikit-learn (scikit-learn-extra) | 0 errors (with the shim in README) |
| Lab 12 | ran | 0 errors; all original purities reproduced |
| Lab 4 A, Lab 5 E, Lab 8 A/B/C, Time-series | data not in the submission | Code verified with stand-in data in a scratch copy (0 errors). Saved outputs kept where the code change does not affect them, cleared where it does. Re-run with your data files. |

`tests/test_audit_fixes.py`: **8 passed**.

Small numeric differences in unchanged cells come from library versions, not from code changes. For example, Lab 9 degree-5 polynomial validation RMSE 0.65251 → 0.65274, because degree-5 features are ill-conditioned for least squares.

## 7. Repository and GitHub readiness

- Removed from the cleaned copy (still in the backup): `.ipynb_checkpoints/`, `MC23BT018_LAB5_PART_A-Copy1` (identical duplicate), `mc23bt018_lab_5_partC-Copy1` (reads a non-existent file), `problem_statement_ONE_PARTA-Copy2` (exploratory variant).
- Reorganised for GitHub: folders `LabNN_Topic/`, notebooks renamed `PartX_Description.ipynb`, datasets moved to each lab's `data/` folder (notebook paths updated to `data/...`), question PDFs renamed `LabNN_Question.pdf`. The original file names are listed in section 8.
- Added `README.md`, `requirements.txt`, `.gitignore` and `tests/`. 
- No API keys, passwords or tokens were found. Saved outputs contain lab-machine paths such as `/home/user/.local/...`, which are harmless.
- Before publishing: your roll number appears in the folder name and in file names, and some institutions do not allow lab solutions to be posted publicly. A private repository is the safe choice. Nothing has been pushed.

## 8. Original → new file names

| Original | New |
|---|---|
| `mc23bt018_lab_4_partA.ipynb` | `Lab04_Data_Preprocessing/PartA_Train_Validation_Test_Split.ipynb` |
| `mc23bt018_lab_4_partB.ipynb` | `Lab04_Data_Preprocessing/PartB_Standardization.ipynb` |
| `mc23bt018_lab_4_partC.ipynb` | `Lab04_Data_Preprocessing/PartC_PCA_Analysis.ipynb` |
| `MC23BT018_LAB5_PART_A.ipynb` | `Lab05_KNN_and_Bayes/PartA_KNN_Original_Data.ipynb` |
| `mc23bt018_lab5_partb.ipynb` | `Lab05_KNN_and_Bayes/PartB_Bayes_Classifier.ipynb` |
| `mc23bt018_lab_5_partC.ipynb` | `Lab05_KNN_and_Bayes/PartC_Naive_Bayes.ipynb` |
| `MC23BT018_LAB5_PART_D.ipynb` | `Lab05_KNN_and_Bayes/PartD_KNN_Standardized_Data.ipynb` |
| `MC23BT018_LAB5_PART_E.ipynb` | `Lab05_KNN_and_Bayes/PartE_KNN_PCA2_Data.ipynb` |
| `MC23BT018_PARTA.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartA_LogReg_Original.ipynb` |
| `MC23BT018_PARTB.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartB_SVM_Linear_Original.ipynb` |
| `MC23BT018_PARTC.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartC_SVM_RBF_Original.ipynb` |
| `MC23BT018_PARTd.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartD_SVM_Polynomial_Original.ipynb` |
| `MC23BT018_lab6_partE.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartE_LogReg_Standardized.ipynb` |
| `MC23BT018_lab6_partF.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartF_SVM_Linear_Standardized.ipynb` |
| `MC23BT018_lab6_partG.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartG_SVM_RBF_Standardized.ipynb` |
| `MC23BT018_lab6_parth.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartH_SVM_Polynomial_Standardized.ipynb` |
| `MC23BT018_lab6_parti.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartI_LogReg_PCA10.ipynb` |
| `MC23BT018_lab6_partJ.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartJ_SVM_Linear_PCA10.ipynb` |
| `MC23BT018_lab6_partK.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartK_SVM_RBF_PCA10.ipynb` |
| `MC23BT018_lab6_partL.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartL_SVM_Polynomial_PCA10.ipynb` |
| `MC23BT018_lab6_partM.ipynb` | `Lab06_Logistic_Regression_and_SVM/PartM_Accuracy_Summary.ipynb` |
| `CS214_Lab6_Question.pdf` | `Lab06_Logistic_Regression_and_SVM/Lab06_Question.pdf` |
| `MC23BT018_problem-statement1_PartA.ipynb` | `Lab07_Neural_Networks/PartA_MLP_Standardized_Data.ipynb` |
| `MC23BT018_problem-statement1_PartB.ipynb` | `Lab07_Neural_Networks/PartB_MLP_PCA10_Data.ipynb` |
| `MC23BT018_problem-statement1_partC.ipynb` | `Lab07_Neural_Networks/PartC_Accuracy_Summary.ipynb` |
| `Lab_7_NN_Question.pdf` | `Lab07_Neural_Networks/Lab07_Question.pdf` |
| `MC23BT018_PART_A.ipynb` | `Lab08_Single_Input_Regression/PartA_Linear_Regression.ipynb` |
| `mc23bt018_partb.ipynb` | `Lab08_Single_Input_Regression/PartB_Polynomial_Regression.ipynb` |
| `mc23bt018_partc.ipynb` | `Lab08_Single_Input_Regression/PartC_Neural_Network.ipynb` |
| `problem_statement_ONE_PARTA.ipynb` | `Lab09_Multi_Input_Regression/P1_PartA_Linear_Regression_Top2.ipynb` |
| `mc23bt018_pb-1-part_b.ipynb` | `Lab09_Multi_Input_Regression/P1_PartB_Polynomial_Regression_Top2.ipynb` |
| `mc23bt018_pb-1-part_c.ipynb` | `Lab09_Multi_Input_Regression/P1_PartC_Neural_Network_Experiments_Top2.ipynb` |
| `mc23bt018_pb-2.ipynb` | `Lab09_Multi_Input_Regression/P1_Complete_Solution_Top2.ipynb` |
| `mc23bt018-pb-2-2.ipynb` | `Lab09_Multi_Input_Regression/P2_Complete_Solution_All12.ipynb` |
| `Lab_9.pdf` | `Lab09_Multi_Input_Regression/Lab09_Question.pdf` |
| `MC23BT018_Lab11.ipynb` | `Lab11_KMeans_and_KMedoids/KMeans_and_KMedoids_Clustering.ipynb` |
| `MC23BT018_Lab12.ipynb` | `Lab12_Hierarchical_and_DBSCAN/Hierarchical_and_DBSCAN_Clustering.ipynb` |
| `mc23bt018_ps-1.ipynb` | `TimeSeries_Autoregression/AR_Forecasting_COVID_Cases.ipynb` |
