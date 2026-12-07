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
                                            n_bins: int = c.DEFAULT_N_BINS,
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
    X_clean = sf.clean_dataset_nan(dataset=df,
                                   info_df=info_dataset,
                                   drop_feature_na=True)

    col_cont = info_dataset.col_cont
    if not col_cont:
        return X_clean, {}

    # Utilizzo KBinsDiscretizer con strategia "quantile" e n_bins=7 come consigliati
    est = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile")
    est.set_output(transform="pandas")
    X_clean[col_cont] = est.fit_transform(X_clean[col_cont]).astype(int)

    # Dato che dataset come studendt depression ha molte colonne con valori discreti
    # qui stampo quanti bin effettivamente kbinsdiscretizer ha effettivamente creato

#   Qui raccolgo gli intervalli di binning tramite un dizionario
    intervalli_binning = {
        col: [
            f"[{edges[i]:.4f}, {edges[i + 1]:.4f})" if i < len(edges) - 2 else f"[{edges[i]:.4f}, {edges[i + 1]:.4f}]"
            for i in range(len(edges) - 1)
        ]
        for col, edges in zip(X_clean[col_cont].columns, est.bin_edges_)
    }

    return X_clean, intervalli_binning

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
                                      n_bins: int = c.DEFAULT_N_BINS,
                                      ):
    df = sf.load_dataset(info_dataset.path,
                         sep=sep,
                         has_header=has_header,
                         col_name=col_name,
                         na_values=na_values)

    X_clean = sf.clean_dataset_nan(dataset=df,
                                   info_df=info_dataset,
                                   drop_feature_na=True)

    col_cont = info_dataset.col_cont

    if not col_cont:
        return X_clean, {}

    if X_clean is None:
        raise ValueError("dataset non riconosciuto")


    est = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="kmeans", random_state=42)
    est.set_output(transform="pandas")

    X_clean[col_cont] = est.fit_transform(X_clean[col_cont]).astype(int)

#   Qui raccolgo gli intervalli di binning tramite un dizionario
    intervalli_binning = {
        col: [
            f"[{edges[i]:.4f}, {edges[i + 1]:.4f})" if i < len(
                edges) - 2 else f"[{edges[i]:.4f}, {edges[i + 1]:.4f}]"
            for i in range(len(edges) - 1)
        ]
        for col, edges in zip(X_clean[col_cont].columns, est.bin_edges_)
    }

    return X_clean, intervalli_binning
