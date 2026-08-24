import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn import metrics
from scipy.stats import spearmanr

from DataProcessing_NPIQ import data_processing

# ── Column mapping vs. original paper code ────────────────────────────────────
# Training on semi-simulated data; NPI-Q column is 'NPI-Q Total Score' (handled
# inside DataProcessing.py). Everything else is identical to the revised code.

data_file = 'semi_simulated_data_npiq.csv'

X, y, Predictor, input_shape = data_processing(data_file)

epsilon_range = np.arange(-7, 1)
c_range       = np.arange(-1, 4, 1)
gamma_range   = np.arange(-12, -2, 1)

gamma_grid   = [2**int(g) for g in gamma_range[1:]]
epsilon_grid = [2**int(e) for e in epsilon_range]
c_grid       = [2]

print('gamma_grid:',   gamma_grid)
print('epsilon_grid:', epsilon_grid)
print('c_grid:',       c_grid)

param_grid = {'C': c_grid, 'gamma': gamma_grid, 'epsilon': epsilon_grid}
print(param_grid)

cv = KFold(n_splits=10, random_state=45, shuffle=True)

# BUG FIX (from revised code): initialise score lists before the loop
train_scores = []
test_scores  = []

for i, (train_index, test_index) in enumerate(cv.split(X)):
    model = SVR(kernel='rbf')

    # BUG FIX (from revised code): metrics.SCORERS removed in sklearn >= 1.2
    print(metrics.get_scorer_names())

    grid = GridSearchCV(model, param_grid, scoring='neg_mean_absolute_error', refit=True)

    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    grid_result = grid.fit(X_train, np.ravel(y_train))

    best_parameters = grid_result.best_params_
    best_score      = grid_result.best_score_
    best_svr        = SVR(kernel='rbf',
                          C=best_parameters["C"],
                          gamma=best_parameters["gamma"],
                          epsilon=best_parameters['epsilon'])
    clf = best_svr.fit(X_train, np.ravel(y_train))

    print('Grid best parameter (lowest error): ', best_parameters)
    print('Grid best score (lowest error): ', best_score)

    Predictions       = clf.predict(X_test)
    train_predictions = clf.predict(X_train)
    train_score       = metrics.mean_absolute_error(np.ravel(y_train), train_predictions)
    test_score        = metrics.mean_absolute_error(np.ravel(y_test),  Predictions)
    train_scores.append(train_score)
    test_scores.append(test_score)
    print('Test score',  test_score)
    print('Train score', train_score)

    # Spearman correlation between actual and predicted NPI-Q (reported in paper Table 2)
    corr, pval = spearmanr(np.ravel(y_test), Predictions)
    print(f'Spearman correlation: {corr:.3f}  p-value: {pval:.2e}')
    print()
