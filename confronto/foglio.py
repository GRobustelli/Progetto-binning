#%% (1) student depression
from pathlib import Path

import pandas as pd
import numpy as np
import support_functions as sf
import config as cfg
from config import DATASET_CONFIG as c

config_per_nome = {
    info.name.lower(): info
    for info in [c.DEPRESSION,c.ADULT,c.DIABETE_2_BL,c.DIABETE_2_NB,c.DIABETE_3,c.IRRIGATION]
}

outpath = cfg.OUTPUT_DIR
cartella = Path(cfg.OUTPUT_CAT_FULL)

if not cartella.exists():
    raise FileNotFoundError(f"Cartella di cartella {cartella}")


for file_csv in sorted(cartella.glob("*.csv")):
    stem_lower = file_csv.stem.lower()
    info_trovato = None
    metodo = ""

    for nome_ds, info in config_per_nome.items():
        prefisso = f"{nome_ds}_"

        if stem_lower.startswith(prefisso):
            info_trovato = info
            metodo = stem_lower[len(prefisso):]
            break #fermo così non ciclo inutilmente

    if info_trovato is None:
        print(f"[SALTATO] nessuna configurazione per {file_csv.name}")

    df = sf.load_dataset(file_csv,sep=";",has_header=True)

    df_ohe, encoder = sf.applica_one_hot_encoding(df = df,info_dataset=info_trovato)

    sf.salva_dataset(df_tf=df_ohe,informazioni_dataset=info_trovato,metodo=f"{metodo}_ohe",output_dir=outpath)
