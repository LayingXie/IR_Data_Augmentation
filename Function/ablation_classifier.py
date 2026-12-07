import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
LABELS = (1,2,5)

def _fit_predict_original_cv(A,ya,B,n_pc,seed,fold):
    """Exact ModelEvaluator preprocessing: train-only StandardScaler -> PCA -> LDA.

    Original ModelEvaluator used PCA(random_state=random_seed+fold), which is
    essential when sklearn PCA(auto) selects randomized SVD for larger arrays.
    """
    scaler=StandardScaler()
    z=scaler.fit_transform(np.asarray(A,dtype=np.float32))
    t=scaler.transform(np.asarray(B,dtype=np.float32))
    npc=min(int(n_pc),len(z)-1,z.shape[1])
    pca=PCA(n_components=npc,random_state=int(seed+fold))
    z=pca.fit_transform(z);t=pca.transform(t)
    classifier=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
    classifier.fit(z,np.asarray(ya,dtype=int))
    label_pred=classifier.predict(t)
    voted=int(pd.Series(label_pred).value_counts().idxmax())
    means=classifier.predict_proba(t).mean(axis=0)
    probs=np.zeros(3,float)
    for c,pr in zip(classifier.classes_,means):
        probs[LABELS.index(int(c))]=pr
    return voted,probs
