#%% (1) student depression
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from requests.packages import target

import support_functions as sf
import config as c
from funzioni_confronto import confronto_metodi_tabella
load_dotenv()

#%% prova one-hot encoding

student_dataset = sf.load_dataset("C:\\Users\\giova\\PycharmProjects\\Binning\\dataset-postbinning\\student_depression\\student_depression_kmeans.csv",
                                  has_header=True,
                                  sep=";")



