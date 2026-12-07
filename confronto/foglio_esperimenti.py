#%%
from os.path import sep
from pathlib import Path
from config import DATASET_CONFIG as c
import config as conf
import pandas as pd
import numpy as np
import support_functions as sf
import funzioni_confronto as fc
import new_binning_kbinsdiscretizer as nk
import new_opb_binning as opb

output_dir = Path(conf.OUTPUT_DIR_BINNED)
output_per_dataset = conf.OUTPUT_CAT_DATASET

if  not output_dir.exists():
    raise ValueError("La directory non esiste")

#%% Student depression

info_studenti = c.DEPRESSION
stud_quant, stud_tf_quant, stud_bins =  nk.new_kbins_discretizer_strategy_quantile(info_studenti,
                                                                                   has_header=True)

fc.esporta_info_dataset(df = stud_tf_quant,
                        nome_dataset=info_studenti.name +"_binned_quantile",
                        target_col=info_studenti.target,
                        col_cont=None, #None perchè qui devo indicare le colonne continue e
                                       # in un dataset categorizzato non ce ne sono
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=stud_bins)

stud_km, stud_tf_km, stud_bins_km = nk.new_kbins_discretizer_strategy_kmeans(info_studenti,
                                                                             has_header=True)

fc.esporta_info_dataset(df = stud_tf_km,
                        nome_dataset=info_studenti.name +"_binned_kmeans",
                        target_col=info_studenti.target,
                        col_cont=None, #None perchè qui devo indicare le colonne continue e
                                       # in un dataset categorizzato non ce ne sono
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=stud_bins_km)

stud_opb, stud_tf_opb, stud_bins_opb =  opb.new_opt_binning(datapath=info_studenti.path,
                                           dataset_tipo=c.DEPRESSION.tipo,
                                           is_multiclass=False,
                                           has_header=True,
                                           target=info_studenti.target)

fc.esporta_info_dataset(df = stud_tf_opb,
                        nome_dataset=info_studenti.name +"_binned_optimalbinning",
                        target_col=info_studenti.target,
                        col_cont=None, #None perchè qui devo indicare le colonne continue e
                                       # in un dataset categorizzato non ce ne sono
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=stud_bins_opb)

#%% Adult

info_adult = c.ADULT

adult_quant, adult_tf_quant, adult_bins = nk.new_kbins_discretizer_strategy_quantile(info_dataset=info_adult,
                                                                                     has_header=False,
                                                                                     col_name=info_adult.colonne,
                                                                                     sep=",",
                                                                                     na_values="?")
fc.esporta_info_dataset(df=adult_tf_quant,
                        nome_dataset=info_adult.name +"_binned_quantile",
                        target_col=info_adult.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=adult_bins)

adult_km, adult_tf_km, adult_bins_km = nk.new_kbins_discretizer_strategy_kmeans(info_dataset=info_adult,
                                                                                has_header=False,
                                                                                col_name=info_adult.colonne,
                                                                                sep=",",
                                                                                na_values="?")

fc.esporta_info_dataset(df=adult_tf_km,
                        nome_dataset=info_adult.name +"_binned_kmeans",
                        target_col=info_adult.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=adult_bins_km)

adult_opb, adult_tf_opb, adult_bins_opb = opb.new_opt_binning(datapath=info_adult.path,
                                                              dataset_tipo=info_adult.tipo,
                                                              is_multiclass=False,
                                                              has_header=False,
                                                              col_name=info_adult.colonne,
                                                              sep=",",
                                                              na_values="?",
                                                              target=info_adult.target
                                                              )

fc.esporta_info_dataset(df=adult_tf_opb,
                        nome_dataset=info_adult.name +"_binned_optimalbinning",
                        target_col=info_adult.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=adult_bins_opb)

#%% Irrigation

info_irrigation = c.IRRIGATION

irrigation_quant, irrigation_tf_quant, irrigation_bins = nk.new_kbins_discretizer_strategy_quantile(info_irrigation,
                                                                                                    has_header=True)

fc.esporta_info_dataset(df=irrigation_tf_quant,
                        nome_dataset=info_irrigation.name +"_binned_quantile",
                        target_col=info_irrigation.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=irrigation_bins)

irrigation_km, irrigation_tf_km, irrigation_bins_km = nk.new_kbins_discretizer_strategy_kmeans(info_irrigation,
                                                                                               has_header=True)

fc.esporta_info_dataset(df=irrigation_tf_km,
                        nome_dataset=info_irrigation.name +"_binned_kmeans",
                        target_col=info_irrigation.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=irrigation_bins_km)

irrigation_opb, irrigation_tf_opb, irrigation_bins_opb = opb.new_opt_binning(datapath=info_irrigation.path,
                                                                             dataset_tipo=info_irrigation.tipo,
                                                                             is_multiclass=True,
                                                                             has_header=True,
                                                                             target=info_irrigation.target)


fc.esporta_info_dataset(df=irrigation_tf_opb,
                        nome_dataset=info_irrigation.name +"_binned_optimalbinning",
                        target_col=info_irrigation.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=irrigation_bins_opb)

#%% Diabete 3 classi

info_diabete_3classi = c.DIABETE_3

diabete3_quant, diabete3_tf_quant, diabete3_bins = nk.new_kbins_discretizer_strategy_quantile(info_diabete_3classi,
                                                                                              has_header=True)
fc.esporta_info_dataset(df=diabete3_tf_quant,
                        nome_dataset=info_diabete_3classi.name +"_binned_quantile",
                        target_col=info_diabete_3classi.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=diabete3_bins)

diabete3_km, diabete3_tf_km, diabete3_bins_km = nk.new_kbins_discretizer_strategy_kmeans(info_diabete_3classi,
                                                                                         has_header=True)
fc.esporta_info_dataset(df=diabete3_tf_km,
                        nome_dataset=info_diabete_3classi.name +"_binned_kmeans",
                        target_col=info_diabete_3classi.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=diabete3_bins_km)

diabete3_opb, diabete3_tf_opb, diabete3_bins_opb = opb.new_opt_binning(datapath=info_diabete_3classi.path,
                                                                       dataset_tipo=info_diabete_3classi.tipo,
                                                                       is_multiclass=True,
                                                                       has_header=True,
                                                                       target=info_diabete_3classi.target)
fc.esporta_info_dataset(df=diabete3_tf_opb,
                        nome_dataset=info_diabete_3classi.name +"_binned_optimalbinning",
                        target_col=info_diabete_3classi.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=diabete3_bins_opb)

#%% diabete 2 classi non bilanciato

info_diabete_2classiNB = c.DIABETE_2_NB

diabete2NB_quant, diabete2NB_tf_quant, diabete2NB_bins = nk.new_kbins_discretizer_strategy_quantile(info_diabete_2classiNB,
                                                                                              has_header=True)
fc.esporta_info_dataset(df=diabete2NB_tf_quant,
                        nome_dataset=info_diabete_2classiNB.name +"_binned_quantile",
                        target_col=info_diabete_2classiNB.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=diabete2NB_bins)

diabete2NB_km, diabete2NB_tf_km, diabete2NB_bins_km = nk.new_kbins_discretizer_strategy_kmeans(info_diabete_2classiNB,
                                                                                               has_header=True)

fc.esporta_info_dataset(df=diabete2NB_tf_km,
                        nome_dataset=info_diabete_2classiNB.name +"_binned_kmeans",
                        target_col=info_diabete_2classiNB.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=diabete2NB_bins_km)

diabete2NB_opb, diabete2NB_tf_opb, diabete2NB_bins_opb = opb.new_opt_binning(datapath=info_diabete_2classiNB.path,
                                                                             dataset_tipo=info_diabete_2classiNB.tipo,
                                                                             has_header=True,
                                                                             is_multiclass=False,
                                                                             target=info_diabete_2classiNB.target)

fc.esporta_info_dataset(df=diabete2NB_tf_opb,
                        nome_dataset=info_diabete_2classiNB.name +"_binned_optimalbinning",
                        target_col=info_diabete_2classiNB.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=diabete2NB_bins_opb)

#%% diabete 2 classi bilanciato

info_diabete_2classiBL = c.DIABETE_2_BL

diabete2BL_quant, diabete2BL_tf_quant, diabete2BL_bins = nk.new_kbins_discretizer_strategy_quantile(info_diabete_2classiBL,
                                                                                              has_header=True)
fc.esporta_info_dataset(df=diabete2BL_tf_quant,
                        nome_dataset=info_diabete_2classiBL.name +"_binned_quantile",
                        target_col=info_diabete_2classiBL.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=diabete2BL_bins)

diabete2BL_km, diabete2BL_tf_km, diabete2BL_bins_km = nk.new_kbins_discretizer_strategy_kmeans(info_diabete_2classiBL,
                                                                                               has_header=True)

fc.esporta_info_dataset(df=diabete2BL_tf_km,
                        nome_dataset=info_diabete_2classiBL.name +"_binned_kmeans",
                        target_col=info_diabete_2classiBL.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=diabete2BL_bins_km)

diabete2BL_opb, diabete2BL_tf_opb, diabete2BL_bins_opb = opb.new_opt_binning(datapath=info_diabete_2classiBL.path,
                                                                             dataset_tipo=info_diabete_2classiBL.tipo,
                                                                             has_header=True,
                                                                             is_multiclass=False,
                                                                             target=info_diabete_2classiBL.target)

fc.esporta_info_dataset(df=diabete2BL_tf_opb,
                        nome_dataset=info_diabete_2classiBL.name +"_binned_optimalbinning",
                        target_col=info_diabete_2classiBL.target,
                        col_cont=None,
                        output_dir=output_dir,
                        formato="excel",
                        intervalli_binning=diabete2BL_bins_opb)
