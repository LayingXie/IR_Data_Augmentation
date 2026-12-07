"""Demographic-only patient LOPO for supplementary Table S7."""
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

from Function.data_loading import PROJECT, sub

# Table S7 lists leukemia, lymphoma and RMS in this order.
TABLE_CLASS_ORDER = (2, 1, 5)


def demographic_only():
    """Fit age, sex and combined least-squares LDA on one row per patient."""
    sheet = pd.read_excel(PROJECT / "data.xlsx", sheet_name="Sheet1").dropna(subset=["Index"])
    data = pd.read_pickle(sub("data") / "preprocessed_from_pixel.pkl")
    truth = data.groupby("patient")["group"].first()
    keys = sheet["Index"].astype(int).map("Patient#{}".format)
    y = truth.loc[keys].to_numpy(int)
    assert len(sheet) == len(set(keys)) == 31
    rng = np.random.default_rng(42)
    classes = {label:np.flatnonzero(y == label) for label in TABLE_CLASS_ORDER}
    draws = {label:rng.choice(idx, size=(10000,len(idx)),replace=True) for label,idx in classes.items()}
    results = []
    for label, columns in (("Age only",["age"]),("Sex only",["gender"]),("Age and sex",["age","gender"])):
        X = sheet[columns].to_numpy(float)
        predicted = np.empty_like(y)
        for train, test in LeaveOneOut().split(X):
            scaler = StandardScaler().fit(X[train])
            clf = LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto")
            clf.fit(scaler.transform(X[train]), y[train])
            predicted[test] = clf.predict(scaler.transform(X[test]))
        correct = predicted == y
        by_class = {f"sensitivity_{c}":float(correct[idx].mean()) for c,idx in classes.items()}
        bootstrap = np.mean([correct[draw].mean(axis=1) for draw in draws.values()],axis=0)
        lo,hi = np.quantile(bootstrap,[.025,.975])
        results.append(dict(predictors=label, BA=np.mean(list(by_class.values())), ci_low=lo, ci_high=hi,**by_class))
    table = pd.DataFrame(results)
    table.to_csv(sub("tables") / "Table_S7_demographic_only.csv",index=False)
    return table
