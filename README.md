# Energy Efficiency Prediction: Estimating Building Heating Load

Course project for **SW434-Introduction to Machine Learning**. Dataset **R5 (Energy Efficiency, UCI ID 242)**, regression task.

## Team

| Name | Lead role | Responsibilities |
|---|---|---|
| Raghad | Project coordinator | README, requirements, contribution log; report: Abstract, Introduction, References |
| Rania | Data lead and repository | Repository; `01_eda_preprocessing`; report: Data, Preprocessing. Also contributed to all of the code |
| Shatha | Modelling lead | `02_models`, `03_ensembles_evaluation`; report: Models and experiments |
| Layan | Evaluation and reporting lead | Final evaluation review; report: Results, Limitations and ethics |

The presentation is a shared task of all four members.

## Overview

We predict the **Heating Load** (`Y1`) of a building from eight design parameters. A model like this can help architects and engineers compare design alternatives early, without running a full energy simulation for each one.

| Item | Details |
|---|---|
| Task | Regression |
| Target | Heating Load (kWh/m²) |
| Main metric | **RMSE**: penalizes large errors and is in the target's units |
| Other metrics | MAE, MSE, R² |
| Final model | Tuned Gradient Boosting Regressor |
| Test performance | **RMSE = 0.394, MAE = 0.271, R² = 0.9985** |
| Main limitation | Much weaker on unseen building shapes (grouped CV RMSE = 4.136) |

## Dataset

- **Source:** [UCI Machine Learning Repository, Energy Efficiency (ID 242)](https://archive.ics.uci.edu/dataset/242/energy+efficiency)
- **Creators:** Athanasios Tsanas and Angeliki Xifara
- **Origin:** simulated in Ecotect from 12 building shapes
- **Size:** 768 rows, 8 input features, 2 targets
- **License:** CC BY 4.0

| Original | Name in the notebook | Treated as | Distinct values |
|---|---|---|---|
| X1 | `Relative_Compactness` | Numeric | 12 |
| X2 | `Surface_Area` | Numeric | 12 |
| X3 | `Wall_Area` | Numeric | 7 |
| X4 | `Roof_Area` | Numeric | 4 |
| X5 | `Overall_Height` | Numeric | 2 |
| X6 | `Orientation` | Categorical | 4 |
| X7 | `Glazing_Area` | Numeric | 4 |
| X8 | `Glazing_Area_Distribution` | Categorical | 6 |
| Y1 | `Heating_Load` | **Main target** | 586 |
| Y2 | `Cooling_Load` | Additional analysis only | 636 |

The data is downloaded automatically with `ucimlrepo`. If that fails, the notebook downloads the ZIP file directly from UCI. No manual download is needed.

## Repository Structure

```
project/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb       # data loading, EDA, cleaning, pipeline
│   ├── 02_models.ipynb                  # baseline and core models
│   └── 03_ensembles_evaluation.ipynb    # ensembles, tuning, final evaluation, PCA
├── report/                              # final report (PDF) and figures
└── contribution_log.md                  # date, task, who did it
```

## Installation and Usage

The notebooks need an internet connection to download the data. Run them in order: `01`, `02`, then `03`.

### Option A: Google Colab

1. Upload a notebook from `notebooks/` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Run all**.
3. Repeat for the next notebook.

### Option B: Run locally

Python 3.13 was used for the saved results.

```bash
# from the project folder
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

Then open each notebook and select **Run All**.

## Methodology

### 1. Exploratory data analysis

- No missing values and no duplicate rows.
- No outliers by the 1.5 × IQR rule, and no training observation with |z| > 3.
- No feature or target has |skewness| > 1 in the training set.
- `Overall_Height` (r = 0.889) and `Roof_Area` (r = -0.862) have the strongest linear correlation with Heating Load.
- Mean Heating Load is 13.34 for height 3.5 and 31.28 for height 7.0.
- Strong multicollinearity: `Surface_Area = Wall_Area + 2 × Roof_Area` holds exactly, so the six numeric features have rank 5.
- Heating Load and Cooling Load are highly correlated (r = 0.976).

### 2. Preprocessing

| Step | Choice | Reason |
|---|---|---|
| Split | 80% train (614), 20% test (154), `random_state=42` | Done before fitting any transformer or model |
| Numeric features | `StandardScaler` for Linear Regression, KNN and SVR; passthrough for tree-based models | Tree splits do not depend on feature scale |
| Categorical features | `OneHotEncoder(handle_unknown="ignore")` | The numeric codes have no meaningful order |
| SVR target | Standardized with `TransformedTargetRegressor` | SVR is sensitive to the target scale |
| Leakage control | `Pipeline` and `ColumnTransformer` | Preprocessing is re-fitted inside each CV fold |

After encoding, the 8 original features become 16 model inputs.

### 3. Models

| Model | Why it suits this data | Main weakness |
|---|---|---|
| Dummy (mean) | Reference point for all other models | Ignores all inputs |
| Linear Regression | Simple and interpretable | Cannot capture non-linear effects unaided; coefficients are unstable under multicollinearity |
| Decision Tree | Captures non-linear effects and interactions | Can memorize the training data |
| KNN (k = 5) | Similar designs tend to have similar loads | Sensitive to scaling and to irrelevant features |
| SVR (RBF) | Models smooth non-linear relations on small data | Sensitive to `C`, `gamma` and `epsilon`; hard to interpret |
| Random Forest | Averaging many trees reduces variance | Less interpretable than a single tree |
| Gradient Boosting | Corrects errors sequentially; strong on tabular data | Sensitive to hyperparameters |

### 4. Validation and tuning

- All models share the same **5-fold cross-validation** (shuffled, `random_state=42`) on the training set.
- The two best models by CV RMSE were tuned with `GridSearchCV` (24 combinations each).
- The test set was kept out of model selection and tuning. Only the final model was scored on it.

## Results

### Cross-validation, default settings

Mean ± standard deviation over 5 folds, training data only.

| Model | MAE | RMSE | R² | Train R² |
|---|---|---|---|---|
| **Gradient Boosting** | 0.345 ± 0.012 | **0.494 ± 0.040** | 0.9975 ± 0.0004 | 0.9983 |
| Random Forest | 0.351 ± 0.017 | 0.539 ± 0.036 | 0.9971 ± 0.0005 | 0.9996 |
| Decision Tree | 0.393 ± 0.039 | 0.647 ± 0.111 | 0.9956 ± 0.0019 | 1.0000 |
| SVR (RBF) | 1.565 ± 0.118 | 2.350 ± 0.234 | 0.9438 ± 0.0136 | 0.9610 |
| KNN | 1.699 ± 0.130 | 2.486 ± 0.164 | 0.9377 ± 0.0098 | 0.9515 |
| Linear Regression | 2.031 ± 0.087 | 2.828 ± 0.124 | 0.9196 ± 0.0096 | 0.9245 |
| Dummy (mean) | 9.119 ± 0.274 | 10.060 ± 0.236 | -0.0106 ± 0.0137 | 0.0000 |

The three tree-based models are clearly ahead, which points to non-linear effects and feature interactions. Gradient Boosting reduces RMSE by 95.1% against the baseline and by 82.5% against Linear Regression.

### Hyperparameter tuning

| Model | CV RMSE before | CV RMSE after | Best parameters |
|---|---|---|---|
| **Gradient Boosting** | 0.494 | **0.383** | `learning_rate=0.1`, `max_depth=4`, `n_estimators=400`, `subsample=1.0` |
| Random Forest | 0.539 | 0.525 | `max_depth=10`, `max_features=0.5`, `min_samples_leaf=1`, `n_estimators=400` |

### Final model

| Set | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| Train | 0.105 | 0.024 | 0.155 | 0.9998 |
| **Test** | **0.271** | **0.155** | **0.394** | **0.9985** |

- Test RMSE (0.394) is close to the tuned CV RMSE (0.383).
- Training RMSE is lower than both, so there is some fit to the training data, but performance on random held-out rows remains high.
- 97.4% of test predictions are within ±1 kWh/m², and all are within ±2.

### Error analysis

- The four largest errors (1.04 to 1.94 kWh/m²) share one design: compactness 0.62, height 3.5, orientation 2 and glazing area 0.40. The model **under-predicted** all four.
- Mean absolute error is lowest in the lowest load quartile (0.131) and higher in Q2 (0.382) and Q4 (0.359).
- Mean absolute error is 0.236 for height 3.5 and 0.301 for height 7.0.

### Feature importance

| Method | Top three features |
|---|---|
| Impurity-based | `Relative_Compactness`, `Surface_Area`, `Roof_Area` (74.9% of total) |
| Permutation (validation split of training data) | `Relative_Compactness`, `Glazing_Area`, `Surface_Area` |

`Orientation` ranks last in both. Because several features are strongly correlated, importance is shared among them and should not be read as a causal effect.

### Generalization to unseen building shapes

| Validation scheme | RMSE | R² |
|---|---|---|
| Random 5-fold CV | 0.383 | 0.9985 |
| Grouped 5-fold CV (whole shapes held out) | 4.136 ± 2.484 | 0.7986 ± 0.1356 |

`GroupKFold` grouped by `Relative_Compactness` keeps each building shape entirely in one fold. RMSE rises more than tenfold (per fold: 2.08 to 8.90). The headline test score therefore applies to **new configurations of known shapes**, not to new shapes. Hyperparameters were tuned with random CV, not grouped CV.

### Additional target: Cooling Load

5-fold CV on the training data, reusing the hyperparameters tuned for Heating Load. Not evaluated on the test set.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Dummy (mean) | 8.545 | 9.482 | -0.0108 |
| Gradient Boosting | 0.670 | 1.046 | 0.9876 |

### Extension: PCA

PCA was fitted on scaled training data. 7, 9 and 11 components (of 16) explain 90%, 95% and 99% of the variance.

| Model (CV RMSE) | No PCA | PCA 95% | PCA 99% |
|---|---|---|---|
| Linear Regression | 2.829 | 3.453 | 3.422 |
| KNN | 2.486 | 2.782 | 2.545 |
| Gradient Boosting (tuned) | 0.384 | 0.640 | 0.615 |

PCA made all three models worse, so the final model does not use it. In this comparison all variants use scaled numeric features.

## Reproducing the Results

1. Install the versions in `requirements.txt`.
2. For each notebook, in order, restart the kernel and run all cells.
3. The seed is fixed at `RANDOM_STATE = 42` for the split, the CV folds and the stochastic models.

| Library | Version used |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.4.6 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| seaborn | 0.13.2 |
| Matplotlib | 3.10.0 |

Run times differ between machines. Different library versions may change the numbers slightly.

## Limitations and Ethics

- **Simulated data:** results have not been validated on measured energy use from real buildings.
- **Narrow design space:** only 12 building shapes and a few discrete values per feature.
- **Weak extrapolation:** do not rely on the model for new shapes or values outside the training ranges.
- **Intended use:** early design comparison only. It does not replace engineering simulation, building-code compliance checks or professional judgement.
- **Privacy:** the dataset contains no personal data.

## Future Work

- Collect more building shapes and validate on real measurements.
- Tune and select models with grouped cross-validation.
- Widen the Gradient Boosting grid, since the best `max_depth` and `n_estimators` are at its upper edge.
- Tune and test a separate model for Cooling Load.

## References

1. Tsanas, A., & Xifara, A. (2012). *Energy Efficiency* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51307
2. Tsanas, A., & Xifara, A. (2012). Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools. *Energy and Buildings, 49*, 560–567.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
