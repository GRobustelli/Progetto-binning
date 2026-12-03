#%%
import pandas as pd
from optbinning import BinningProcess
import support_functions as sf
from optbinning import MulticlassOptimalBinning
import config as c
max_n_bins = c.DEFAULT_N_BINS
from optbinning import OptimalBinning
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
def new_opt_binning(datapath,
                    dataset_tipo: str,
                    sep: str = ",",
                    has_header: bool = False,
                    col_name: list = None,
                    na_values = None,
                    target: str = None,
                    is_multiclass: bool = False):

    df = sf.load_dataset(datapath,
                         sep=sep,
                         has_header=has_header,
                         col_name=col_name,
                         na_values=na_values)

    if target is not None:
        df_clean = sf.opt_clean_dataset(dataset=df,
                                        tipo=dataset_tipo,
                                        target=target,
                                        drop_feature_na=True)
    else:
        raise ValueError("Colonna target mancante, va specificata")

    if df_clean is None:
        raise ValueError("dataset non riconosciuto")

    X = df_clean.drop(columns=[target]).copy()
    y = df_clean[target].copy()

    variables = X.columns

    print(f"columns : {variables}")

    X_tf = pd.DataFrame(index=X.index)

#Nel caso volessi passare anche il modello
#binning_models = {}

    intervalli_binning = {}

    if is_multiclass:
        for var in variables:
            optb = MulticlassOptimalBinning(name = var,
                                            solver = "cp",
                                            max_n_bins=max_n_bins)
            optb.fit(X[var], y)

            print("optimalbinning status = ", optb.status)
            print(f"\n--- split per la colonna {var} --- \n"
                  f"Numero effettivo: {len(optb.splits) + 1}\n"
                  f"Soglie: {optb.splits}\n")
            X_tf[var] = optb.transform(X[var].values, metric="indices")

            df_bt = optb.binning_table.build()
            bins_validi = df_bt[~df_bt["Bin"].isin(["Special", "Missing", "Totals"])]["Bin"].tolist()

            intervalli_binning[var] = bins_validi

    else:
        for var in variables:
            optb = OptimalBinning(name=var,
                                  dtype="numerical",
                                  solver="cp",
                                  max_n_bins=max_n_bins)
            optb.fit(X[var], y)

            print("optimalbinning status = ", optb.status)
            X_tf[var] = optb.transform(X[var].values, metric="indices")

            df_bt = optb.binning_table.build()
            bins_validi = df_bt[~df_bt["Bin"].isin(["Special", "Missing", "Totals"])]["Bin"].tolist()

            intervalli_binning[var] = bins_validi

    X_tf[target] = y

    return X, X_tf, intervalli_binning


