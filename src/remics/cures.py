__author__ = "Aritra Bose"
__copyright__ = "Copyright 2023, IBM Research"
__version__ = "0.3"
__maintainer__ = "Aritra Bose"
__email__ = "a.bose@ibm.com"
__status__ = "Development"

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
sns.set(color_codes=True)

from sklearn.preprocessing import StandardScaler, normalize
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.model_selection import RepeatedKFold
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score
from sklearn.metrics import ConfusionMatrixDisplay as CMD
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, make_scorer
from sklearn.utils._testing import ignore_warnings
from sklearn.exceptions import ConvergenceWarning

import statsmodels.api as sm

import warnings
from warnings import simplefilter
from sklearn.exceptions import ConvergenceWarning
simplefilter("ignore", category=ConvergenceWarning)

# warnings.simplefilter('ignore')
import sys, os, time

N_JOBS = -1   # GridSearchCV workers; lower it on shared nodes


def _drop_index(df):
    """Copy of df without a stray 'index' column (v0.1 dropped it in place, mutating the input)."""
    if isinstance(df, pd.DataFrame) and 'index' in df.columns:
        return df.drop(columns=['index'])
    return df


def split_df(df, pheno, seed=0, test_size=0.3):
    """Stratified train/test split, scaled with the training-set scaler (seeded: v0.1 was not)."""
    x_tr, x_te, y_tr, y_te = train_test_split(df, pheno, stratify=pheno, test_size=test_size,
                                              random_state=seed)
    scaler = StandardScaler().fit(x_tr)
    return scaler.transform(x_tr), scaler.transform(x_te), y_tr, y_te


def _param_grid(multi_class=False):
    grid = [{'penalty': ['l1', 'l2'], 'C': np.logspace(-3, 3, 7), 'max_iter': [1000],
             'solver': ['liblinear']}]
    grid.append({'penalty': ['l2'], 'C': np.logspace(-3, 3, 7), 'max_iter': [500],
                 'solver': ['newton-cg']})
    return grid


def _tune_fit(x_tr, y_tr, multi_class=False, seed=0, n_jobs=None):
    """Logistic regression tuned by stratified 3-fold CV on (x_tr, y_tr).  multi_class:
    one-vs-rest (explicit OneVsRestClassifier; scikit-learn >= 1.8 removed the implicit one)."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.multiclass import OneVsRestClassifier
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    grid, est = _param_grid(multi_class), LR()
    if multi_class:
        grid = [{f'estimator__{k}': v for k, v in g.items()} for g in grid]
        est = OneVsRestClassifier(LR())
    search = GridSearchCV(est, param_grid=grid, scoring='f1_weighted',
                          n_jobs=N_JOBS if n_jobs is None else n_jobs, cv=cv)
    best = search.fit(x_tr, y_tr).best_params_
    if multi_class:
        mdl = OneVsRestClassifier(LR(**{k.split('__', 1)[1]: v for k, v in best.items()}))
    else:
        mdl = LR(**best)
    return mdl.fit(x_tr, y_tr), best


def _coef(mdl):
    """Coefficient matrix (rows: 1 for binary, one per class for one-vs-rest)."""
    if hasattr(mdl, 'estimators_'):
        return np.vstack([e.coef_ for e in mdl.estimators_])
    return mdl.coef_


def _decision(mdl, X):
    """Linear predictor X @ coef + intercept as an [n, rows] array (rows as in _coef).
    The intercept matters for out-of-fold scores: each fold's model has its own, and pooling
    X @ coef alone shifts the folds against each other."""
    d = np.asarray(mdl.decision_function(X), dtype=float)
    return d[:, None] if d.ndim == 1 else d


def _check_xy(df, y, n_splits):
    """Feature matrix and labels as arrays, aligned and validated for (nested) stratified CV.
    pheno given as a pandas Series is aligned to df's index when both carry the same labels."""
    df = _drop_index(df)
    if isinstance(y, pd.Series) and isinstance(df, pd.DataFrame) and not y.index.equals(df.index):
        if len(y) == len(df) and set(y.index) == set(df.index):
            y = y.reindex(df.index)
    X = np.asarray(df, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError(f'df has {len(X)} rows but pheno has {len(y)} labels')
    if not np.isfinite(X).all():
        raise ValueError('df contains NaN/inf; impute or drop them before computing CuReS')
    if pd.isna(pd.Series(y)).any():
        raise ValueError('pheno contains missing labels')
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError('pheno has a single class')
    if n_splits and n_splits >= 2:
        # outer stratified n_splits folds, then a stratified 3-fold search inside each training fold
        need = max(n_splits, int(np.ceil(3 * n_splits / (n_splits - 1))))
        small = {c: int(k) for c, k in zip(classes, counts) if k < need}
        if small:
            raise ValueError(f'classes {small} have fewer than {need} samples, too few for '
                             f'{n_splits}-fold CV with a nested 3-fold search; lower cv/n_splits '
                             'or merge rare classes')
    return X, y


def fit_model(x_tr, y_tr, seed=0, n_jobs=None):
    return _tune_fit(x_tr, y_tr, False, seed, n_jobs)


def fit_mc_model(x_tr, y_tr, seed=0, n_jobs=None):
    """One-vs-rest multi-class logistic regression (liblinear), tuned by 3-fold CV."""
    return _tune_fit(x_tr, y_tr, True, seed, n_jobs)


def _scores(y, proba, classes):
    """Metrics from (out-of-fold) class probabilities."""
    y = np.asarray(y)
    y_hat = classes[np.argmax(proba, axis=1)]
    res = {'confusion matrix': confusion_matrix(y, y_hat, labels=classes),
           'f1': f1_score(y, y_hat, average='weighted'),
           'accuracy': float(np.mean(y_hat == y))}
    if len(classes) == 2:
        res['ROC AUC'] = roc_auc_score(y == classes[1], proba[:, 1])
    else:
        res['ROC AUC'] = roc_auc_score(y, proba, multi_class='ovr', labels=classes)
    return res


def cross_fit(df, y, multi_class=None, n_splits=5, seed=0, n_jobs=None):
    """Out-of-fold logistic regression: scaling, the hyper-parameter search and the fit all
    happen inside each training fold; every sample is scored by a model that never saw it.

    Returns (oof decision scores [n, n_coef_rows], oof class probabilities [n, n_classes],
    classes, list of per-fold best parameters)."""
    from sklearn.model_selection import StratifiedKFold
    X, y = _check_xy(df, y, n_splits)
    classes = np.unique(y)
    if multi_class is None:
        multi_class = len(classes) > 2
    rows = 1 if len(classes) == 2 else len(classes)
    score = np.zeros((len(y), rows))
    proba = np.zeros((len(y), len(classes)))
    params = []
    for f, (tr, te) in enumerate(StratifiedKFold(n_splits, shuffle=True,
                                                 random_state=seed).split(X, y)):
        sc = StandardScaler().fit(X[tr])
        mdl, best = _tune_fit(sc.transform(X[tr]), y[tr], multi_class, seed + f, n_jobs)
        assert (mdl.classes_ == classes).all()
        Xte = sc.transform(X[te])
        score[te] = _decision(mdl, Xte)
        proba[te] = mdl.predict_proba(Xte)
        params.append(best)
    return score, proba, classes, params


def get_prediction(df, y, verbose=0, cross_val=False, multi_class=False, seed=0, n_jobs=None):
    """Held-out prediction of y from df: 5-fold out-of-fold (cross_val=True) or one seeded
    70/30 split."""
    df, y = _check_xy(df, y, 5 if cross_val else 0)
    if cross_val:
        _, proba, classes, _ = cross_fit(df, y, multi_class or None, seed=seed, n_jobs=n_jobs)
        res = _scores(y, proba, classes)
    else:
        x_tr, x_te, y_tr, y_te = split_df(df, y, seed=seed)
        model, best_params = _tune_fit(x_tr, y_tr, multi_class, seed, n_jobs)
        if verbose == 1:
            print("Best performing logistic regression model on training data: ", best_params)
        res = _scores(y_te, model.predict_proba(x_te), model.classes_)
    if verbose == 1:
        print("**************************************")
        print("Prediction statistics (held out)")
        print_scores(res, multi_class)
        print("**************************************")
    return res


def accuracy_stats(x_te, y_te, y_pred, model, multi_class=False):
    """Metrics of a fitted model on (x_te, y_te).  Only meaningful if x_te was held out."""
    res = {'confusion matrix': confusion_matrix(y_te, y_pred),
           'f1': f1_score(y_te, y_pred, average='weighted')}
    if multi_class == False:
        res['ROC AUC'] = roc_auc_score(y_te, model.predict_proba(x_te)[:, 1])
    return res


def print_scores(res, multi_class=False):
        print("-------------------------------------")
        print("Model fitting complete")
        print("-------------------------------------")
        
        if multi_class == False:
            TN, FP, FN, TP = res['confusion matrix'].ravel()
            print('True Positive(TP)  = ', TP)
            print('False Positive(FP) = ', FP)
            print('True Negative(TN)  = ', TN)
            print('False Negative(FN) = ', FN)
            print("-------------------------------------")
        
            print("ROC AUC score of fitted model on test data: ", res['ROC AUC'])
            print("-------------------------------------")
        
        print("F1 score of fitted model on test data: ", res['f1'])
        print("-------------------------------------")
        

def resDF(lRes):
    
    res = pd.DataFrame(np.exp(lRes.params), columns = ['OR'])
    
    #ci_vec = [x for sublist in lRes.conf_int() for x in sublist]
    ci = np.asarray(lRes.conf_int())
    res['95CI-'] = np.exp(ci[:,0])
    res['95CI+'] = np.exp(ci[:,1])
    res['P-val'] = lRes.pvalues
    
    return '%s(%s):'%(lRes.model.endog_names, ', '.join(lRes.model.exog_names)), res
                                                        
def fit_logit(X,y):
    
    glm = sm.Logit(y, sm.add_constant(X), missing='drop').fit()

    return glm

def get_cures(df, pheno, verbose=0, multi_class=False, cv=5, seed=0, n_jobs=None):
    """Cumulant-based risk scores (CuReS) and their predictive accuracy.

    df: individuals x redescription-group vectors (e.g. vec_df.set_index('k').T); pheno: labels.

    CuReS are the linear predictors X @ coef + intercept of a tuned logistic regression on the
    group vectors (v0.1 omitted the intercept, a constant shift for a single model).  pheno may
    be a list, array or Series (a Series is aligned to df's index).  Raises ValueError for
    NaN features, mismatched lengths or classes too small for the folds.  v0.1 tuned, fitted and scored on the SAME individuals, so the reported F1/AUC were
    in-sample (optimistic, ~1 when groups >> individuals) and the scores were fitted values.
    Now (cv >= 2) every individual's score and prediction comes from a model fitted on the other
    folds (scaling, hyper-parameter search and fit inside the fold), and the metrics are
    out-of-fold.  The full-data model, for scoring new individuals, is returned in res['model']
    together with its scaler; res['in_sample'] keeps the old optimistic metrics for comparison.

    Note: the groups themselves must have been chosen without pheno (REMICS cumulant screens
    are unsupervised); groups chosen with pheno must be re-selected inside each fold.

    Returns (cures [n, 1 or n_classes], res)."""
    X, y = _check_xy(df, pheno, cv)
    classes = np.unique(y)
    mc = multi_class or len(classes) > 2
    sc = StandardScaler().fit(X)
    model, best = _tune_fit(sc.transform(X), y, mc, seed, n_jobs)
    full = _decision(model, sc.transform(X))
    in_sample = _scores(y, model.predict_proba(sc.transform(X)), model.classes_)
    if cv and cv >= 2:
        cures, proba, classes, params = cross_fit(X, y, mc, cv, seed, n_jobs)
        res = _scores(y, proba, classes)
        res['fold_params'] = params
        res['oof_proba'] = proba
    else:
        cures, res = full, dict(in_sample)
    res.update(model=model, scaler=sc, best_params=best, in_sample=in_sample,
               cures_full=full, classes=classes, cv=cv)
    if verbose == 1:
        print("**************************************")
        print(f"CuReS prediction statistics ({'%d-fold out-of-fold' % cv if cv and cv >= 2 else 'IN-SAMPLE'})")
        print("**************************************")
        print_scores(res, mc)
        print(f"(in-sample F1 for comparison: {in_sample['f1']:.3f})")
        print("**************************************")
    return cures, res

def get_cures_old(df, 
            pheno,
            verbose=0, 
            fit_cures=False,
            append = False, 
            multi_class=False,
            get_distance=False):
    
    """Legacy v0.1 CuReS (kept for reproducibility).  Its 'final_res' is IN-SAMPLE when
    append=False; use get_cures."""
    df = _drop_index(df).copy()
    x_tr, x_te, y_tr, y_te = split_df(df,pheno)
    if verbose == 1:
        print("Number of cases in training: ", y_tr.count(1))
        print("Number of cases in test: ", y_te.count(1))
        
    if multi_class == False:
        model, best_params = fit_model(x_tr, y_tr)
    else:
        model, best_params = fit_mc_model(x_tr, y_tr)
    
    if verbose == 1:
            print("Best performing logistic regression model on training data: ", best_params)
            
    y_pred = model.predict(x_te)
    
    res = accuracy_stats(x_te, y_te, y_pred, model, multi_class)
    
    if verbose == 1:
        print_scores(res, multi_class)

    logreg = LR()
    logreg.set_params(**best_params)
    scaler = StandardScaler()
    X = scaler.fit_transform(df)
    model = logreg.fit(X, pheno)
    coefs = model.coef_
    
    if verbose == 1: 
        print("\n**************************************")
        print("Computing CuReS")
        print("**************************************")
    
    cures = np.matmul(X, coefs.T)
    #cures = np.matmul(x_te, coefs.T)
    cures_res = None
    res_df = None
    
    if fit_cures == True:
        
        if verbose == 1: 
            print("Fitting logistic regression after train-test split")
            
        #cures_model, best_params = fit_model(cures, y_te)
    if append:
        df['cures'] = cures
        x_tr, x_te, y_tr, y_te = split_df(df,pheno)
        if multi_class == False:
            appended_model, best_params = fit_model(x_tr, y_tr)
        else:
            appended_model, best_params = fit_mc_model(x_tr, y_tr)
        appended_y_pred = appended_model.predict(x_te)
        final_res = accuracy_stats(x_te, y_te, appended_y_pred, appended_model, multi_class)
        
    else:
        if multi_class == False:
            cures_model, best_params = fit_model(cures, pheno)
        else:
            cures_model, best_params = fit_mc_model(cures, pheno)
        
        if verbose == 1:
            print("Best performing logistic regression model on training data: ", best_params)
            
        cures_y_pred = cures_model.predict(cures)
        final_res = accuracy_stats(cures, pheno, cures_y_pred, cures_model)

        if verbose == 1:
            print("CuReS prediction statistics")
            print("**************************************")
            print_scores(final_res)

        if verbose == 1: 
            print("\n**************************************")
            print("Associating CuReS with phenotype")
            print("**************************************")

    
        logreg = fit_logit(cures, pheno)
        mdl, res_df = resDF(logreg)
        
    if get_distance:
        D = x_tr @ x_tr.T
        D = normalize(D, axis=1, norm='l2')
        return cures, final_res, res_df, D, y_te

    return cures, final_res, res_df, y_te

def assoc_cures(df, 
                pheno,
                verbose):
    
    df = _drop_index(df)
    x_tr, x_te, y_tr, y_te = split_df(df,pheno)

    train_model = fit_logit(x_tr, y_tr)
    coefs_ = train_model.params
    
    cures = np.matmul(x_te, coefs_.T)
    
    logreg = fit_logit(cures, y_te)
    mdl, res_df = resDF(logreg)
    
    return cures, res_df
    
    
    