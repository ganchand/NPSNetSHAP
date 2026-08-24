import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn import metrics
from scipy.stats import spearmanr

from DataProcessing_NPIQ import data_processing

# ── Column mapping vs. original paper code ────────────────────────────────────
# Training on semi-simulated data; NPI-Q column is 'NPI-Q Total Score' (handled
# inside DataProcessing.py). Everything else is identical to the revised code.

data_file = 'semi_simulated_data_npiq.csv'

X, y, Predictor, input_shape = data_processing(data_file)

param_grid = {'alpha': (0.15, 0.2, 0.25, 0.3, 0.35)}
print(param_grid)

cv = KFold(n_splits=10, random_state=45, shuffle=True)

for i, (train_index, test_index) in enumerate(cv.split(X)):
    model = Lasso()
    grid  = GridSearchCV(model, param_grid, scoring='neg_mean_absolute_error', refit=True)

    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    grid_result = grid.fit(X_train, np.ravel(y_train))

    best_parameters = grid_result.best_params_
    best_score      = grid_result.best_score_
    best_lasso      = Lasso(alpha=best_parameters["alpha"], max_iter=100000)
    clf             = best_lasso.fit(X_train, np.ravel(y_train))

    print('Grid best parameter (lowest error): ', best_parameters)
    print('Grid best score (lowest error): ', best_score)

    Predictions       = clf.predict(X_test)
    train_predictions = clf.predict(X_train)
    train_score       = metrics.mean_absolute_error(np.ravel(y_train), train_predictions)
    test_score        = metrics.mean_absolute_error(np.ravel(y_test),  Predictions)
    print('Test score',  test_score)
    print('Train score', train_score)

    # Spearman correlation between actual and predicted NPI-Q (reported in paper Table 2)
    corr, pval = spearmanr(np.ravel(y_test), Predictions)
    print(f'Spearman correlation: {corr:.3f}  p-value: {pval:.2e}')
    print()
