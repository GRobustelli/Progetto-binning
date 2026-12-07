#%%
import pandas as pd
from optbinning import BinningProcess
import support_functions as sf
from optbinning import MulticlassOptimalBinning
import config as c
max_n_bins = c.DEFAULT_N_BINS
from optbinning import OptimalBinning
import config as c
"""
Funzione che utilizzo per adesso per applicare optbinning sui miei dataset
:param datapath: è il path dove si trova il dataset 
:param dataset_tipo: è il nome del dataset
:param sep: specifica quale valore viene utilizzato come separatore (, ; ecc.)
:param has_header: specifica se il dataset ha un header 
:param col_name: il nome delle colonne 
:param na_values: specifica quale valore viene utilizzato per specificare i valori mancanti
:return: df_clean:dataframe =  dataset clean prima di essere binnato
         df_ft:dataframe = dataset dopo essere stato binnanto (forse perché opt binning non accetta l'intero dataset)       
"""
def new_opt_binning(info_dataset: c.DatasetInfo,
                    sep: str = ",",
                    has_header: bool = False,
                    col_name: list = None,
                    na_values = None,
                    is_multiclass: bool | None = None,
                    max_bins: int = c.DEFAULT_N_BINS):

    df = sf.load_dataset(info_dataset.path,
                         sep=sep,
                         has_header=has_header,
                         col_name=col_name,
                         na_values=na_values)


    X_clean = sf.clean_dataset_nan( dataset=df,
                                    info_df=info_dataset,
                                    drop_feature_na=True)

    col_cont = info_dataset.col_cont
    if X_clean is None or not col_cont:
        raise ValueError("dataset non riconosciuto")

    X_tf = X_clean.copy()
    y = X_clean[info_dataset.target].copy()

    if is_multiclass is None:
        is_multiclass = y.nunique(dropna=True) > 2

    variables = X_clean[col_cont].columns

    print(f"columns : {variables}")

#   Nel caso volessi passare anche il modello
#   binning_models = {}

    intervalli_binning = {}


    for var in variables:
        if is_multiclass:
            optb = MulticlassOptimalBinning(name = var,
                                            solver = "cp",
                                            max_n_bins=max_bins)
        else:
            optb = OptimalBinning(name=var,
                                  dtype="numerical",
                                  solver="cp",
                                  max_n_bins=max_bins)
        optb.fit(X_clean[var], y)

        X_tf[var] = optb.transform(X_clean[var].values, metric="indices")

        df_bt = optb.binning_table.build()
        bins_validi = df_bt[~df_bt["Bin"].isin(["Special", "Missing", "Totals"])]["Bin"].tolist()
        intervalli_binning[var] = bins_validi

    return X_tf, intervalli_binning


