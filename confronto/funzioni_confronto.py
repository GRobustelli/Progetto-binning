import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import mutual_info_score
from optbinning import OptimalBinning, MulticlassOptimalBinning
import os
from pathlib import Path
import config as cfg

def confronto_metodi_tabella(X: pd.DataFrame, y: pd.Series, n_bins: int = 7)->pd.DataFrame:
    risultati = []
    is_multiclass = y.nunique() > 2

    for col in X.columns:
        x_col = X[[col]].values
        x_1d = X[col].values

        #1. EqualFrequency kbinsdiscretizer
        kbd_q = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile')
        bins_q = kbd_q.fit_transform(x_col).ravel().astype(int)
        splits_q = np.round(kbd_q.bin_edges_[0][1:-1], 2).tolist()

        #2 kmeans kbinsdiscretizer
        kbd_km = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='kmeans')
        bins_km = kbd_km.fit_transform(x_col).ravel().astype(int)
        splits_km = np.round(kbd_km.bin_edges_[0][1:-1], 2).tolist()

        #3 optimalbinning supervisionato
        if is_multiclass:
            optb = MulticlassOptimalBinning(name=col,max_n_bins=n_bins)
        else:
            optb = OptimalBinning(name=col,dtype="numerical", max_n_bins=n_bins)

        optb.fit(x_1d,y.values)
        bins_opt = optb.transform(x_1d, metric="indices").astype(int)
        splits_opt = np.round(optb.splits, 2).tolist()

        #Raccolta metriche
        metodi = [
            ("KBinsDiscretizer - equal frequency (quantile)", bins_q, splits_q),
            ("KbinsDiscretizer - k-means (kmeans)", bins_km, splits_km),
            ("OptimalBinning - approccio supervisionato", bins_opt, splits_opt)
        ]

        for metodo, bin_array, split in metodi:
            bin_effettivi = len(np.unique(bin_array))
            mi = mutual_info_score(y.values, bin_array)

            risultati.append({
                "Feature": col,
                "Metodo": metodo,
                "Bin richiesti": n_bins,
                "Bin effettivi": bin_effettivi,
                "Mutual information VS Target": mi,
                "Splits": str(split),
            }
            )

    return pd.DataFrame(risultati)

def esporta_info_dataset(
        df: pd.DataFrame,
        nome_dataset: str,
        target_col: str | None = None,
        col_cont: list[str] | None = None,
        output_dir: str | Path = "info_dataset",
        formato: str = "excel",
        intervalli_binning: dict[str, list] | None = None,
) -> Path:
    """
    funzione che mi permette di inviare un dataset e stampare in locale le informazioni del
    dataset
    :param intervalli_binning: intervalli dei bin nel caso venga inviato un dataset categorizzato
    :param df: dataset da stampare
    :param nome_dataset: il nome con cui vogliamo salvare il dataset
    :param target_col: la colonna target
    :param col_cont: le colonne che possono essere discretizzate
    :param output_dir: la directory dove verrà salvato il file (valore base: info_dataset)
    :param formato: il formato con cui vogliamo salvare il file (valore base: excel)
    :return: il path dove è stata salvato il file
    """

    out_path = output_dir
    out_path.mkdir(parents=True, exist_ok=True)

    #identifichiamo prima di tutto le colonne categoriche
    feature_cols = [c for c in df.columns if c != target_col]

    #num_col sono colonne numeriche
    #cat_col sono colonne categoriche
    if col_cont is not None and len(col_cont) > 0:
        num_col = [c for c in col_cont if c in feature_cols]
    else:
        num_col = [
            c for c in feature_cols
            if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > cfg.DEFAULT_N_BINS
        ]

    # cat_col sono colonne categoriche
    cat_col = [c for c in feature_cols if c not in num_col]

    # --- FOGLIO 1: INFO SULL'INTERNO DATASET
    n_sample, n_cols = df.shape

    # il primo sum somma le righe e il secondo le colonne
    tot_nan = int(df.isna().sum().sum())

    righe_con_nan = int(df.isna().any(axis=1).astype(int).sum())
    righe_duplicate = int(df.duplicated().sum())

    info_data = [
        ("Nome Dataset", nome_dataset),
        ("Numero di Sample (righe)", n_sample),
        ("Numero di colonne totali", n_cols),
        ("Numero di feature (escluso Target)",len(feature_cols)),
        ("Feature Numeriche", len(num_col)),
        ("Feature Categoriche / Discrete",len(cat_col)),
        ("Valori NaN totali", tot_nan),
        ("% Celle NaN sul totale", round((tot_nan / (n_sample * n_cols)) * 100, 2) if n_sample*n_cols > 0 else 0),
        ("Righe con almeno un NaN", righe_con_nan),
        ("% Righe con almeno un NaN", round(righe_con_nan/n_sample * 100, 2) if n_sample > 0 else 0),
        ("Numero di righe duplicate", righe_duplicate),
        ("Colonna Target", target_col if target_col else "Non specificata"),
        ("Numero di valori classe Target", int(df[target_col].nunique(dropna=True)) if target_col and target_col in df.columns else 0),
    ]

    df_riepilogo = pd.DataFrame(info_data, columns=["Metrica", "Valore"])


    # --- SECONDO FOGLIO: ANALISI DELLE SINGOLE FEATURE ---

    dettagli_colonne = []
    for col in df.columns:
        single_col = df[col]
        n_nan = int(single_col.isna().astype(int).sum())
        percentage_nan = round((n_nan / n_sample) * 100, 2) if n_sample > 0 else 0
        valori_unici = int(single_col.nunique(dropna=True))

        tipo = "Target" if  col == target_col else ("Continua" if col in num_col else "Categorica")

    # statistiche delle colonne nello specifico

        if pd.api.types.is_numeric_dtype(single_col) and col != target_col:
            min_val = round(float(single_col.min()), 4) if single_col.notna().any() else None
            max_val = round(float(single_col.max()), 4) if single_col.notna().any() else None
            media_val = round(float(single_col.mean()), 4) if single_col.notna().any() else None
            mediana_val = round(float(single_col.median()),4) if single_col.notna().any() else None
            std_val = round(float(single_col.std()),4) if single_col.notna().any() else None
            moda_val = single_col.mode().iloc[0] if not single_col.mode().empty else None
        else:
            min_val = max_val = media_val = mediana_val = std_val = None
            moda_val = single_col.mode().iloc[0] if not single_col.mode().empty else None

        dettagli_colonne.append(
            {
                "Colonna": col,
                "Tipo": tipo,
                "Tipo dato (dtype)": str(single_col.dtype),
                "Valori non nulli": n_sample - n_nan,
                "Valori NaN": n_nan,
                "% valori NaN": percentage_nan,
                "Valori unici": valori_unici,
                "Valore minimo": min_val,
                "Valore massimo": max_val,
                "Media valori": media_val,
                "Mediana valori": mediana_val,
                "Deviazione Standard": std_val,
                "Moda": moda_val,
            }
        )

    df_colonne = pd.DataFrame(dettagli_colonne)

# --- STATISTICHE COLONNA TARGET ---

    if target_col and target_col in df.columns:
        value_count = df[target_col].value_counts(dropna=False)
        percentuale = df[target_col].value_counts(dropna=False, normalize=True) * 100
        df_target = pd.DataFrame(
            {
                "Classe target": value_count.index.astype(str),
                "Conteggio": value_count.values,
                "Percentuale (%)": np.round(percentuale, 2)
            })
    else:
        df_target = pd.DataFrame(columns=["Classe target", "Conteggio", "Percentuale (%)"])

# --- STATISTICHE BINNING (SE SPECIFICATO)

    if intervalli_binning:
        righe_intervalli = []
        for col, bins in intervalli_binning.items():
            for index, intervallo in enumerate(bins):
                righe_intervalli.append({
                    "Colonna": col,
                    "Indice bim": index,
                    "Intervallo": str(intervallo),
                    "Conteggio": int((df[col] == index).astype(int).sum()) if col in df.columns else None,
                }
                )
        df_intervalli = pd.DataFrame(righe_intervalli)
    else:
        df_intervalli = pd.DataFrame()

# --- ESPORTAZIONE DEI DATI APPENA CALCOLATI E FORMATTATI ---

    if formato.lower() == "excel":
        file_dest = out_path / f"info_{nome_dataset}_riepilogo.xlsx"
        with pd.ExcelWriter(file_dest, engine="openpyxl") as writer:
            df_riepilogo.to_excel(writer, sheet_name="riepilogo_generale", index=False)
            df_colonne.to_excel(writer, sheet_name="riepilogo_colonne_singole", index=False)
            if not df_target.empty:
                df_target.to_excel(writer, sheet_name="riepilogo_target", index=False)
            if not df_intervalli.empty:
                df_intervalli.to_excel(writer, sheet_name="riepilogo_intervalli", index=False)
        print(f"Report Excel salvato in {file_dest}")
        return file_dest
    elif formato.lower() == "csv":
        file_riep = out_path / f"info_{nome_dataset}_riepilogo.csv"
        file_col = out_path / f"info_{nome_dataset}_colonne.csv"
        df_riepilogo.to_csv(file_riep, index=False, sep=';')
        df_colonne.to_csv(file_col, index=False, sep=';')
        if not df_target.empty:
            file_target = out_path / f"info_{nome_dataset}_riepilogo_target.csv"
            df_target.to_csv(file_target, index=False, sep=';')
        if not df_intervalli.empty:
            file_intervalli = out_path / f"info_{nome_dataset}_intervalli.csv"
            df_intervalli.to_csv(file_intervalli, index=False, sep=';')
        print(f"Report CSV salvato in {out_path}")
        return file_riep
    else:
        raise ValueError("Il parametro 'formato' deve essere 'excel' oppure 'csv'.")

