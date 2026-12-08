from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from narwhals import DataFrame
from config import DATASET_CONFIG as c
import config as cfg
from sklearn.preprocessing import OneHotEncoder as OneHotEncoder


def info_dataset(datapath):
    df = pd.read_csv(datapath)
    df.info()


def load_dataset(filepath: str | Path,
                 #target_col: str,   per adesso non mi serve prepararli per un modello quindi la colonna target la ignoro per adesso
                 sep: str | None = None,
                 has_header: bool = False,
                 col_name: list = None,
                 na_values=None,
                ):
    if na_values is None:
        na_values = ["?", ",", ";", "nan", ""]

    header_arg = 0 if has_header else None
    ds = pd.read_csv(filepath,
                     sep=sep,
                     engine="python" if sep is None else "c",
                     header = header_arg,
                     names = col_name if not has_header else None,
                     na_values=na_values,
                     skipinitialspace=True)

    return ds

def clean_dataset(dataset, tipo):
    colonne_continue = []
    df = DataFrame

    if tipo == c.DEPRESSION.tipo:

        colonne_continue = c.DEPRESSION.col_cont

    elif tipo == c.ADULT.tipo:

        colonne_continue = c.ADULT.col_cont

        # Il binning mi risulta inutile la feature presenta solo valore 0 o 1, seleziono per adesso
        # solo le colonne con valori interessanti
    elif tipo == c.DIABETE_3.tipo:
        #Le colonne continue sono uguali (quelle scelte) per tutti e tre i dataset diabete quindi utilizzo un unica funzione if
        colonne_continue = c.DIABETE_3.col_cont

    elif tipo == c.IRRIGATION.tipo:
        colonne_continue = c.IRRIGATION.col_cont

    else:
        raise ValueError("Tipologia di dataset inserita non valida")

    if (dataset is not None) and (colonne_continue is not None):
        df = dataset[colonne_continue].copy()
        df = df.dropna()


    return df



def plot_binning_comparison(X_before, X_after, column, strategy_name="Quantile"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 1. PRIMA: Istogramma della variabile originale
    sns.histplot(X_before[column], kde=True, ax=axes[0], color="steelblue")
    axes[0].set_title(f"{column} - Originale")
    axes[0].set_xlabel("Valore originale")
    axes[0].set_ylabel("Frequenza")

    # 2. DOPO: Conteggio per ciascun bin creato
    # Ordiniamo gli indici dei bin (0, 1, 2, ...) sull'asse X
    bin_counts = X_after[column].value_counts().sort_index()
    sns.barplot(x=bin_counts.index.astype(int), y=bin_counts.values, ax=axes[1], color="darkorange")
    axes[1].set_title(f"{column} - Dopo Binning ({strategy_name})")
    axes[1].set_xlabel("Indice del Bin")
    axes[1].set_ylabel("Numero di osservazioni")

    plt.tight_layout()
    plt.show()

def stampa_range_bin(est, nomi_colonne):
    """
    Stampa gli intervalli [min, max) di ciascun bin creato da KBinsDiscretizer.
    """
    for col, edges in zip(nomi_colonne, est.bin_edges_):
        print(f"\n--- Colonna: {col} ({len(edges) - 1} bin effettivi) ---")
        for i in range(len(edges) - 1):
            inf = edges[i]
            sup = edges[i + 1]
            chiusura = "]" if i == len(edges) - 2 else ")"
            print(f"  Bin {i}: [{inf:.3f}, {sup:.3f}{chiusura}")

"""
A differenza di clean_dataset questo metodo ritorna anche la colonna della variabile target
"""
def opt_clean_dataset(dataset,
                      tipo: str,
                      target: str = "",
                      drop_feature_na: bool = True):

    global df
    colonne_continue = []
    #df = None
    #In questo caso mi conviene pulire il dataset caso per caso dato che ho bisogno di trasformare la  colonna della variabile target

    if tipo == c.DEPRESSION.tipo:
        colonne_continue = c.DEPRESSION.col_cont

        df = dataset[colonne_continue + [target]].copy()
        df = df.dropna(subset=[target])

    elif tipo == c.ADULT.tipo:
        colonne_continue = c.ADULT.col_cont
        df = dataset[colonne_continue + [target]].copy()
        df = df.dropna(subset=[target])

        #Trasformo la variabile target con 0 e 1. 1 = >50k e 0 = <= 50k
        mappa_adult = {
            ">50K": 1,
            "<=50K": 0,
        }
        df[target] = df[target].str.strip().map(mappa_adult)

    elif tipo == c.DIABETE_3.tipo:
        colonne_continue = c.DIABETE_3.col_cont
        df = dataset[colonne_continue + [target]].copy()
        df = df.dropna(subset=[target])


    elif tipo == c.IRRIGATION.tipo:
        colonne_continue = c.IRRIGATION.col_cont
        df = dataset[colonne_continue + [target]].copy()
        df = df.dropna(subset=[target])
        mappa = {
            "Low": 0,
            "Medium": 1,
            "High": 2
        }
        df[target] = df[target].str.strip().map(mappa)
    else:
        raise ValueError(f"Tipo {tipo} is not valid")

    # optbinning funziona anche con variabili nulle all'interno delle variabili non target
    # tuttavia dato che kbinsdiscretizer non le accetta aggiungo la possibilità di eliminare
    # i valori nan anche in questo caso
    if drop_feature_na and df is not None:
        df = df.dropna().reset_index(drop=True)


    return df


def salva_dataset(df_tf: pd.DataFrame,
                  informazioni_dataset: cfg.DatasetInfo,
                  metodo: str,
                  output_dir: str,
                  sep: str = ";") -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    file_dest = out_path / f"{informazioni_dataset.name}_{metodo}.csv"

    df_tf.to_csv(file_dest, index=False, sep = sep, encoding="utf-8")

    print(f"Dataset salvato correttamente in: {file_dest}")

    return file_dest


def clean_dataset_nan(dataset: pd.DataFrame,
                      info_df: cfg.DatasetInfo,
                      drop_feature_na: bool = True):

    target = info_df.target
    tipo = info_df.tipo
    df = dataset.copy()

    if tipo == c.ADULT.tipo:
        #Trasformo la variabile target con 0 e 1. 1 = >50k e 0 = <= 50k
        mappa_adult = {
            ">50K": 1,
            "<=50K": 0,
        }
        df[target] = df[target].str.strip().map(mappa_adult)
    elif tipo == c.IRRIGATION.tipo:
        mappa = {
            "Low": 0,
            "Medium": 1,
            "High": 2
        }
        df[target] = df[target].str.strip().map(mappa)

    df = df.dropna(subset=[target])

    # optbinning funziona anche con variabili nulle all'interno delle variabili non target
    # tuttavia dato che kbinsdiscretizer non le accetta aggiungo la possibilità di eliminare
    # i valori nan anche in questo caso
    if drop_feature_na and df is not None:
        df = df.dropna().reset_index(drop=True)


    return df


def applica_one_hot_encoding(
        df: pd.DataFrame,
        info_dataset: c.DatasetInfo,
        drop_first: bool = False,
        encoder: OneHotEncoder | None = None,
) -> tuple[pd.DataFrame, OneHotEncoder]:

    target = info_dataset.target
    if target not in df.columns:
        raise ValueError(f"Colonna target '{target}' non trovata nel DataFrame.")

    # Esclude il target ed eventuali colonne identificative (case-insensitive)
    colonne_da_escludere = {target.lower(), "id", "index"}
    feature_cols = [col for col in df.columns if col.lower() not in colonne_da_escludere]

    X = df[feature_cols]
    y = df[target]

    # Se non viene passato un encoder già addestrato, ne creiamo e addestriamo uno nuovo
    # Utile averne uno già addestrato per quando farò la differenzazione tra train e test split
    if encoder is None:
        encoder = OneHotEncoder(
            drop="first" if drop_first else None,
            sparse_output=False,
            handle_unknown="ignore",  # Se nel test set appare una categoria nuova, mette tutti 0 senza crashare
            dtype=int,
        )
        X_encoded = encoder.fit_transform(X)
    else:
        X_encoded = encoder.transform(X)

    # Recupera i nomi parlanti delle nuove colonne
    nomi_colonne_ohe = encoder.get_feature_names_out(feature_cols)

    # Ricostruisco il dataframe con i nuovi nome delle colonne e riaggiungo il target
    df_ohe = pd.DataFrame(X_encoded, columns=nomi_colonne_ohe, index=df.index)
    df_ohe[target] = y

    return df_ohe, encoder