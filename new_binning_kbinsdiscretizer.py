import pandas as pd
from pandas.core.dtypes import dtypes
from sklearn.preprocessing import KBinsDiscretizer
import support_functions as sf
import config as c

def new_kbins_discretizer_strategy_quantile(info_dataset: c.DatasetInfo,
                                        sep: str = ",",
                                        has_header: bool = False,
                                        col_name: list = None,
                                        na_values = None,
                                        ):
    """
    Per adesso carico il file csv e scelgo solo le colonne con valori numerici
    Devo chiedere se trasformare le altre informazioni in valori numerici per poter fare
    """
    df = sf.load_dataset(info_dataset.path,
                         sep=sep,
                         has_header=has_header,
                         col_name=col_name,
                         na_values=na_values)
    """
     KBDiscretizer non accetta valori NaN nel metodo non supervisionato, quindi modifico
     Il mio dataset per adesso eliminando le righe che presentano valori NaN
    """
    X_clean = sf.opt_clean_dataset(df, info_dataset.tipo,
                                   target=info_dataset.target,
                                   drop_feature_na=True)

    X_noT = X_clean.drop(columns=[info_dataset.target])

    # Utilizzo KBinsDiscretizer con strategia "quantile" e n_bins=7 come consigliati
    est = KBinsDiscretizer(n_bins=7, encode="ordinal", strategy="quantile")
    est.set_output(transform="pandas")
    X_tf = est.fit_transform(X_noT).astype(int)

    # Dato che dataset come studendt depression ha molte colonne con valori discreti
    # qui stampo quanti bin effettivamente kbinsdiscretizer ha effettivamente creato

    print(f'Per il dataset {info_dataset.name}, utilizzando la strategia quantile:\n')

    for col, n in zip(X_noT.columns, est.n_bins_):
        print(f"{col}: {n} bin effettivi")

#   Qui raccolgo gli intervalli di binning tramite un dizionario
    intervalli_binning = {
        col: [
            f"[{edges[i]:.4f}, {edges[i + 1]:.4f})" if i < len(edges) - 2 else f"[{edges[i]:.4f}, {edges[i + 1]:.4f}]"
            for i in range(len(edges) - 1)
        ]
        for col, edges in zip(X_noT.columns, est.bin_edges_)
    }

#   Qui riattacco la colonna target precedentemente droppata per evitare che sia categorizzata
    X_tf[info_dataset.target] = X_clean[info_dataset.target]


    sf.stampa_range_bin(est,X_noT.columns)

    return X_clean, X_tf, intervalli_binning

    """
    # Dato che questo dataset ha molti valori che vanno da 1-5 provo anche con n_bins = 5
    est2 = KBinsDiscretizer(n_bins=5,encode="ordinal" ,strategy="quantile")
    est2.fit(X_clean2)
    X_tf2 = est2.transform(X_clean2)
    """

def new_kbins_discretizer_strategy_kmeans(info_dataset: c.DatasetInfo,
                                      sep: str = ",",
                                      has_header: bool = False,
                                      col_name: list = None,
                                      na_values = None,
                                      ):
    ds = sf.load_dataset(info_dataset.path,
                         sep=sep,
                         has_header=has_header,
                         col_name=col_name,
                         na_values=na_values)

    X_clean = sf.opt_clean_dataset(ds, info_dataset.tipo,
                                   target=info_dataset.target,
                                   drop_feature_na=True)

    if X_clean is None:
        raise ValueError("dataset non riconosciuto")

    X_noT = X_clean.drop(columns=[info_dataset.target])
    est = KBinsDiscretizer(n_bins=7, encode="ordinal", strategy="kmeans", random_state=42)
    est.set_output(transform="pandas")
    X_tf = est.fit_transform(X_noT).astype(int)

#   Qui raccolgo gli intervalli di binning tramite un dizionario
    intervalli_binning = {
        col: [
            f"[{edges[i]:.4f}, {edges[i + 1]:.4f})" if i < len(
                edges) - 2 else f"[{edges[i]:.4f}, {edges[i + 1]:.4f}]"
            for i in range(len(edges) - 1)
        ]
        for col, edges in zip(X_noT.columns, est.bin_edges_)
    }

#   Qui riattacco la colonna target precedentemente droppata per evitare che sia categorizzata
    X_tf[info_dataset.target] = X_clean[info_dataset.target]

    print(f'Per il dataset {info_dataset.name}, utilizzando la strategia kmeans:\n')
    for col, n in zip(X_noT.columns, est.n_bins_):
        print(f"{col}: {n} bin effettivi")

    print("**************************************************************************")
    sf.stampa_range_bin(est,X_noT.columns)

    return X_clean, X_tf, intervalli_binning
