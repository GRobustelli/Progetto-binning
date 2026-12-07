# %%  1 setup
import os
from pathlib import Path
import numpy as np
import pandas as pd
from dotenv import load_dotenv
import support_functions as sf
import new_binning_kbinsdiscretizer as bk
import new_opb_binning as ob
from config import DATASET_CONFIG as c
import config as cfg
import confronto.funzioni_confronto as cf
from typing import TypedDict
#1) bin con i nuovi metodi
#2) stampare info
#3) salvare il dataset

outpath = cfg.OUTPUT_DIR
salva_qui = cfg.OUTPUT_CAT_FULL

METODI_BINNING = {
    "quantile": bk.new_kbins_discretizer_strategy_quantile,
    "kmeans": bk.new_kbins_discretizer_strategy_kmeans,
    "optbinning": ob.new_opt_binning
}

class EsperimentoConfig(TypedDict):
    info: cfg.DatasetInfo
    has_header: bool
    na_values: str | None

#Solo per i dataset con header perché li chiamo tutti allo stesso modo
esperimenti: list [EsperimentoConfig]= [
    {"info": c.DEPRESSION, "has_header": True, "na_values": None},
    {"info": c.IRRIGATION, "has_header": True, "na_values": None},
    {"info": c.DIABETE_3, "has_header": True, "na_values": None},
    {"info": c.DIABETE_2_NB, "has_header": True, "na_values": None},
    {"info": c.DIABETE_2_BL, "has_header": True, "na_values": None},
]

for exp in esperimenti:
    info = exp["info"]
    for nome_metodo, funzione_binning in METODI_BINNING.items():
        X_clean, intervalli_binning = funzione_binning(
            info_dataset=info,
            has_header=exp["has_header"],
            na_values=exp["na_values"],
        )
        cf.esporta_info_dataset(df=X_clean,
                                nome_dataset=f"{info.name}_{nome_metodo}",
                                target_col=info.target,
                                col_cont=None,
                                output_dir=outpath,
                                formato="excel",
                                intervalli_binning=intervalli_binning)
        sf.salva_dataset(df_tf=X_clean,
                         informazioni_dataset=info,
                         metodo=nome_metodo,
                         output_dir=salva_qui,
                         sep=";")




#%% student_depression

info = c.ADULT

X_clean, intervalli_binning = bk.new_kbins_discretizer_strategy_quantile(info_dataset=info,
                                                                         has_header=False,
                                                                         col_name=info.colonne,
                                                                         sep=",",
                                                                         na_values="?")

cf.esporta_info_dataset(df=X_clean,
                        nome_dataset=f"{info.name}_quantile",
                        target_col=info.target,
                        col_cont=None,
                        output_dir=outpath,
                        formato="excel",
                        intervalli_binning=intervalli_binning)

sf.salva_dataset(df_tf=X_clean,
                 informazioni_dataset=info,
                 metodo="quantile",
                 output_dir=salva_qui,
                 sep=";")


X_clean, intervalli_binning = bk.new_kbins_discretizer_strategy_kmeans(info_dataset=info,
                                                                         has_header=False,
                                                                         col_name=info.colonne,
                                                                         sep=",",
                                                                         na_values="?")

cf.esporta_info_dataset(df=X_clean,
                        nome_dataset=f"{info.name}_kmeans",
                        target_col=info.target,
                        col_cont=None,
                        output_dir=outpath,
                        formato="excel",
                        intervalli_binning=intervalli_binning)

sf.salva_dataset(df_tf=X_clean,
                 informazioni_dataset=info,
                 metodo="kmeans",
                 output_dir=salva_qui,
                 sep=";")

X_clean, intervalli_binning = ob.new_opt_binning(info_dataset=info,
                                                 has_header=False,
                                                 col_name=info.colonne,
                                                 na_values="?",
                                                 sep=",",
                                                 is_multiclass=False)

cf.esporta_info_dataset(df=X_clean,
                        nome_dataset=f"{info.name}_optimalbinning",
                        target_col=info.target,
                        col_cont=None,
                        output_dir=outpath,
                        formato="excel",
                        intervalli_binning=intervalli_binning)

sf.salva_dataset(df_tf=X_clean,
                 informazioni_dataset=info,
                 metodo="optimalbinning",
                 output_dir=salva_qui,
                 sep=";")