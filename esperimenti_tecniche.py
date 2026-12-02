# %%  1 setup
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import support_functions as sf
import binning_kbinsdiscretizer as bk
import binning_opt_binning as ob
from config import DATASET_CONFIG as c
"""
load_dotenv()

def get_path(env_var: str) -> Path:
    val = os.getenv(env_var)
    if not val:
        raise EnvironmentError(f"Variabile '{env_var}' non trovata nel file .env!")
    return Path(val)
"""

# %% 2 Student

sf.info_dataset(c.DEPRESSION.path)
student_clean, student_tf = bk.kbins_discretizer_strategy_quantile(c.DEPRESSION.path,
                                                                   c.DEPRESSION.tipo,
                                                                   has_header = True)

student_clean_km, student_tf_km = bk.kbins_discretizer_strategy_kmeans(c.DEPRESSION.path,
                                                                    c.DEPRESSION.name,
                                                                       has_header = True)

#%% 3 adult
adult_clean, adult_tf = bk.kbins_discretizer_strategy_quantile(c.ADULT.path,
                                                               c.ADULT.tipo,
                                                               has_header=False,
                                                               sep=",",
                                                               col_name=c.ADULT.colonne,
                                                               na_values='?'
                                                               )

adult_clean_km, adult_tf_km = bk.kbins_discretizer_strategy_kmeans(c.ADULT.path,
                                                               c.ADULT.tipo,
                                                               has_header=False,
                                                               sep=",",
                                                               col_name=c.ADULT.colonne,
                                                               na_values='?')

#%% 4 irrigation
irrigation_clean, irrigation_tf = bk.kbins_discretizer_strategy_quantile(c.IRRIGATION.path,
                                                                         c.IRRIGATION.tipo,
                                                                         has_header=True)

irrigation_clean_km, irrigation_tf_km = bk.kbins_discretizer_strategy_kmeans(c.IRRIGATION.path,
                                                                             c.IRRIGATION.tipo,
                                                                             has_header=True)

#%% 5 diabete 3 classi non bilanciato

sf.info_dataset(c.IRRIGATION.path)

diabetes_1_clean, diabetes_1_tf = bk.kbins_discretizer_strategy_quantile(c.DIABETE_3.path,
                                                                        c.DIABETE_3.tipo,
                                                                        has_header=True)

diabetes_1_clean_km, diabetes_1_tf_km = bk.kbins_discretizer_strategy_kmeans(c.DIABETE_3.path,
                                                                             c.DIABETE_3.tipo,
                                                                             has_header=True)
print("Database pre e post fit e transform strategia QUANTILE \n")
print(diabetes_1_clean[:10])
print(diabetes_1_tf[:10])

print("\n****************************************************************\n")

print("Database pre e post fit e transform strategia K-means \n")
print(diabetes_1_clean_km[:10])
print(diabetes_1_tf_km[:10])

#%% 6 diabete 2 classi bilanciato

sf.info_dataset(c.DIABETE_2_BL)

diabetes_2_clean, diabetes_2_tf = bk.kbins_discretizer_strategy_quantile(c.DIABETE_2_BL.path,
                                                                         c.DIABETE_2_BL.tipo,
                                                                         has_header=True)
diabetes_2_clean_km, diabetes_2_tf_km = bk.kbins_discretizer_strategy_kmeans(c.DIABETE_2_BL.path,
                                                                         c.DIABETE_2_BL.tipo,
                                                                         has_header=True)

print(f"Database {c.DIABETE_2_BL.name} pre e post fit e transform strategia QUANTILE \n")
print(diabetes_2_clean[:10])
print(diabetes_2_tf[:10])

print("\n****************************************************************\n")

print(f"Database {c.DIABETE_2_BL.name} pre e post fit e transform strategia K-means \n")
print(diabetes_2_clean_km[:10])
print(diabetes_2_tf_km[:10])


#%% 7 diabete 2 classi non bilanciato

sf.info_dataset(c.DIABETE_2_NB.path)

diabetes_3_clean, diabetes_3_tf = bk.kbins_discretizer_strategy_quantile(c.DIABETE_2_NB.path,
                                                                         c.DIABETE_2_NB.tipo,
                                                                         has_header=True)
diabetes_3_clean_km, diabetes_3_tf_km = bk.kbins_discretizer_strategy_kmeans(c.DIABETE_2_NB.path,
                                                                         c.DIABETE_2_NB.tipo,
                                                                         has_header=True)

print(f"Database {c.DIABETE_2_NB.name} pre e post fit e transform strategia QUANTILE \n")
print(diabetes_3_clean[:10])
print(diabetes_3_tf[:10])

print("\n****************************************************************\n")

print(f"Database {c.DIABETE_2_NB.name} pre e post fit e transform strategia K-means \n")
print(diabetes_3_clean_km[:10])
print(diabetes_3_tf_km[:10])


#%% 8 INIZIA QUI OPTBINNING - student depression

sf.info_dataset(c.DEPRESSION.path)

student_clean_ob, student_tf_ob = ob.opt_binning(c.DEPRESSION.path,
                                           c.DEPRESSION.tipo,
                                           has_header=True,
                                           target=c.DEPRESSION.target)

print(student_clean_ob[:10])
print(student_tf_ob[:10])

#%% 9 adult

sf.info_dataset(c.ADULT.path)


adult_clean_ob, adult_tf_ob = ob.opt_binning(c.ADULT.path,
                                               c.ADULT.tipo,
                                               sep = ",",
                                               has_header=False,
                                               col_name=c.ADULT.colonne,
                                               na_values='?',
                                               target = c.ADULT.target,
                                               is_multiclass = False
                                               )
adult_clean_ob.info()
print(adult_clean_ob[:10])
print(adult_tf_ob[:10])

#%% 10 irrigation

sf.info_dataset(c.IRRIGATION.path)


irrigation_clean_ob, irrigation_tf_ob = ob.opt_binning(c.IRRIGATION.path,
                                                       c.IRRIGATION.tipo,
                                                       has_header=True,
                                                       is_multiclass=True,
                                                       target = c.IRRIGATION.target)
print(irrigation_clean_ob[:10])
print(irrigation_tf_ob[:10])

#%% 11 diabete 3 classi non bilanciato

sf.info_dataset(c.DIABETE_3.path)


diabetes_1_clean_ob, diabetes_1_tf_ob = ob.opt_binning(c.DIABETE_3.path,
                                                       c.DIABETE_3.tipo,
                                                       has_header=True,
                                                       is_multiclass=True,
                                                       target = c.DIABETE_3.target)
print(diabetes_1_clean_ob[:10])
print(diabetes_1_tf_ob[:10])

#%% 12 diabete 2 classi bilanciato

sf.info_dataset(c.DIABETE_2_BL.path)

diabetes_2_clean_ob, diabetes_2_tf_ob = ob.opt_binning(c.DIABETE_2_BL.path,
                                                       c.DIABETE_2_BL.tipo,
                                                       has_header=True,
                                                       is_multiclass=False,
                                                       target = c.DIABETE_2_BL.target)
print(diabetes_2_clean_ob[:10])
print(diabetes_2_tf_ob[:10])

#%% 13 diabete 2 classi non bilanciato

sf.info_dataset(c.DIABETE_2_NB.path)
target_col_diabetes_2class = "Diabetes_binary"

diabetes_3_clean_ob, diabetes_3_tf_ob = ob.opt_binning(c.DIABETE_2_NB.path,
                                                       c.DIABETE_2_NB.tipo,
                                                       has_header=True,
                                                       is_multiclass=False,
                                                       target = c.DIABETE_2_NB.target)
print(diabetes_3_clean_ob[:10])
print(diabetes_3_tf_ob[:10])

