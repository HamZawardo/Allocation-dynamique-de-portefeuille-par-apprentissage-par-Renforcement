import pandas as pd
from sklearn.decomposition import PCA


def apply_pca_to_splits(F_train: pd.DataFrame, F_val: pd.DataFrame, F_test: pd.DataFrame, n_components=0.85):
    """
    Fit la PCA uniquement sur F_train (1926-1989) pour éviter toute fuite de données,
    puis applique la transformation sur F_val et F_test.
    """
    pca = PCA(n_components=n_components)
    X_train = pca.fit_transform(F_train.values)
    X_val = pca.transform(F_val.values)
    X_test = pca.transform(F_test.values)

    cols = [f"PC{i + 1}" for i in range(X_train.shape[1])]
    var_expl = float(pca.explained_variance_ratio_.sum())
    print(f"[PCA] {len(cols)} composantes gardées | variance expliquée sur train : {var_expl:.1%}")

    return (
        pd.DataFrame(X_train, index=F_train.index, columns=cols),
        pd.DataFrame(X_val, index=F_val.index, columns=cols),
        pd.DataFrame(X_test, index=F_test.index, columns=cols),
        pca,
    )