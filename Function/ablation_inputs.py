import numpy as np
import pandas as pd

def _as_common(Xtr,ytr,ptr,Xte,pte,features,seed,fold):
    return dict(X_train=pd.DataFrame(Xtr,columns=features),
        y_train=pd.Series(ytr), train_index=np.arange(len(Xtr)),
        X_test=pd.DataFrame(Xte,columns=features),
        y_test=pd.Series(np.zeros(len(Xte),dtype=int)),
        test_patients=pd.Series(pte),
        df=pd.DataFrame({'patient':ptr,'group':ytr}),
        num_augmented_per_group=16,num_patients_per_mix=2,
        dirichlet_alpha=.6,pooling_size=16,num_local_prototypes=16,
        random_seed=int(seed+fold),include_real=True)
