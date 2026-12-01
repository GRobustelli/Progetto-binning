#%%
from pathlib import Path

from yaml import add_multi_constructor

import config as c
import pandas as pd
import numpy as np
import support_functions as sf
import funzioni_confronto as cf

info_student = c.DATASET_CONFIG.DEPRESSION
output_dir = Path(c.OUTPUT_DIR)

student_depression = sf.load_dataset(
        info_student.path,
        has_header=True,)


cf.esporta_info_dataset(df=student_depression,
                        nome_dataset=info_student.name,
                        target_col=info_student.target,
                        col_cont=info_student.col_cont,
                        output_dir=output_dir,
                        formato="excel",
                        )

#%%

info_adult = c.DATASET_CONFIG.ADULT

adult_ds = sf.load_dataset(info_adult.path,
                           has_header=False,
                           col_name=info_adult.colonne,
                           na_values=",")

cf.esporta_info_dataset(df = adult_ds,
                        nome_dataset=info_adult.name,
                        target_col=info_adult.target,
                        col_cont=info_adult.col_cont,
                        output_dir=output_dir,
                        formato="excel",)

#%%

info_diabete_3 = c.DATASET_CONFIG.DIABETE_3

diabete3_ds = sf.load_dataset(info_diabete_3.path,
                              has_header=True)

cf.esporta_info_dataset(df = diabete3_ds,
                        nome_dataset=info_diabete_3.name,
                        target_col=info_diabete_3.target,
                        col_cont=info_diabete_3.col_cont,
                        output_dir=output_dir,
                        formato="excel",)
#%%

info_diabete_2_NB = c.DATASET_CONFIG.DIABETE_2_NB

diabete2_NB = sf.load_dataset(info_diabete_2_NB.path,
                              has_header=True)
cf.esporta_info_dataset(df = diabete2_NB,
                        nome_dataset=info_diabete_2_NB.name,
                        target_col=info_diabete_2_NB.target,
                        col_cont=info_diabete_2_NB.col_cont,
                        output_dir=output_dir,
                        formato="excel",)

#%%
info_diabete_2_BL = c.DATASET_CONFIG.DIABETE_2_BL

diabete2_BL = sf.load_dataset(info_diabete_2_BL.path,
                              has_header=True)

cf.esporta_info_dataset(df = diabete2_BL,
                        nome_dataset=info_diabete_2_BL.name,
                        target_col=info_diabete_2_BL.target,
                        col_cont=info_diabete_2_BL.col_cont,
                        output_dir=output_dir,
                        formato= "excel",)

#%%

info_irrigation = c.DATASET_CONFIG.IRRIGATION

irrigation_ds = sf.load_dataset(info_irrigation.path,
                                has_header=True,)
cf.esporta_info_dataset(df = irrigation_ds,
                        nome_dataset=info_irrigation.name,
                        target_col=info_irrigation.target,
                        col_cont=info_irrigation.col_cont,
                        output_dir=output_dir,
                        formato= "excel",)
