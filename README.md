# Kaggle competitions

Notebooks from Kaggle competitions, focused on end-to-end regression workflows: cleaning, feature engineering, tuning and submission.

## Used car price prediction

[`Kaggle regression used car price.ipynb`](Kaggle%20regression%20used%20car%20price.ipynb) predicts used car prices from listing attributes (a Kaggle Playground regression task).

**Approach**

1. **Pre-processing**: parse free-text fields with regular expressions to extract numeric features, handle missing values and drop high-cardinality columns such as brand and model.
2. **Encoding, scaling and PCA**: one-hot encode categoricals, scale numerics with a `ColumnTransformer`, and reduce dimensions with PCA.
3. **Gradient boosting**: tune `XGBRegressor` with `RandomizedSearchCV`, then refine with `GridSearchCV`, scored on RMSE.
4. **Neural network**: a Keras dense network with batch normalization, dropout, early stopping and checkpointing, restored from the best epoch.
5. **Submission**: write predictions to a Kaggle submission CSV.

## Run it

Download the competition data from Kaggle into the notebook's folder, then:

```sh
pip install pandas numpy scikit-learn xgboost tensorflow jupyter
jupyter notebook "Kaggle regression used car price.ipynb"
```

**Tech:** Python, pandas, scikit-learn, XGBoost, TensorFlow/Keras
