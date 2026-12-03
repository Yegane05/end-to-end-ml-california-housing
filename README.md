# End-to-End Machine Learning Regression Pipeline — California Housing

An end-to-end supervised machine learning project predicting median house values across **20,640** California districts, built during my ML/DL internship at **Resana** (based on Chapter 2 of *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, 3rd ed.).

The project covers the full ML lifecycle: exploratory data analysis, stratified sampling, custom Scikit-Learn transformation pipelines, cross-validation, joint hyperparameter tuning of preprocessing and model parameters, feature importance analysis, test-set evaluation with confidence intervals, and pipeline serialization.

---

## Dataset & Problem Framing

* **Samples:** 20,640 districts (`16,512` train / `4,128` test via 80/20 **Stratified Sampling** on binned `median_income` categories)
* **Features:** 9 input features (`longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms` with 207 missing values, `population`, `households`, `median_income`, and categorical `ocean_proximity`)
* **Target:** `median_house_value` (continuous regression)
* **Primary Metric:** Root Mean Squared Error (RMSE)
* ![California Housing Map](california_housing_map.jpg)

---

## Preprocessing & Feature Engineering Pipeline

All transformations are encapsulated in a reproducible Scikit-Learn `Pipeline` to prevent data leakage and allow joint hyperparameter tuning:

1. **Missing Value Imputation:** Median imputation for numerical columns (`total_bedrooms`, etc.).
2. **Engineered Ratio Features:** `bedrooms_ratio`, `rooms_per_house`, and `people_per_house`.
3. **Heavy-Tail Transformations:** Log-transforms on skewed numerical features (e.g., `median_income`, `population`, `total_rooms`).
4. **Geographic Feature Extraction:** Custom `ClusterSimilarity` transformer computing RBF similarity to geographic cluster centers (`n_clusters` tuned jointly with the regressor).
5. **Categorical Encoding:** One-hot encoding for `ocean_proximity`.

---

## Model Benchmarking & Hyperparameter Tuning

| Model / Experiment | Validation Method | Mean RMSE (USD) | Notes |
| :--- | :--- | :---: | :--- |
| **Linear Regression** | Training Set | ~$69,123 | Clear underfitting baseline |
| **Decision Tree Regressor** | Training Set / 10-Fold CV | $0 / ~$67,647 (±$2,619) | Severe overfitting |
| **Random Forest (Default)** | 10-Fold CV | ~$47,313 (±$2,389) | Strongest baseline candidate |
| **Random Forest + GridSearchCV** | 3-Fold CV (15 combos) | ~$44,366 | Best: `n_clusters=15`, `max_features=6` |
| **Random Forest + RandomizedSearchCV** | 3-Fold CV (10 iter) | ~$42,634 | Best: `n_clusters=45`, `max_features=9` |
| **Final Tuned Pipeline (Test Set)** | Stratified Test Set | **~$39,565** | **95% CI: `[$37,712, $41,336]`** |

---

## Top Feature Importances (Final Model)

| Feature | Importance |
| :--- | :---: |
| `log__median_income` | `0.181` |
| `cat__ocean_proximity_INLAND` | `0.082` |
| `bedrooms__ratio` | `0.072` |
| `rooms_per_house__ratio` | `0.058` |
| `people_per_house__ratio` | `0.050` |
| `geo__Clusters 2 similarity` | `0.032` |
| `geo__Clusters 43 similarity` | `0.028` |

All three engineered ratio features ranked above nearly every individual geographic cluster feature, confirming the value of domain-driven feature engineering.

---

## Packaging & Deployment

The complete preprocessing + model pipeline is serialized using `joblib` (`my_california_housing_model.pkl`) so raw inputs can be passed directly to `.predict()`.

> **Note:** Because `joblib` serializes parameters rather than source code, any custom transformer definitions (such as `ClusterSimilarity`) must be imported or defined in the serving environment before loading the `.pkl` file.

---

## Tech Stack

* **Language:** Python 3
* **Libraries:** Scikit-Learn, Pandas, NumPy, SciPy, Matplotlib, Joblib
* **Environment:** Jupyter Notebook
