import os
from pathlib import Path
from dotenv import load_dotenv
from dataclasses import dataclass

from pandas import DataFrame

# 1. Qui trovo e carico automaticamente .env dalla stessa cartella di config.py
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)

def get_path(env_var: str) -> Path:
    val = os.getenv(env_var)
    if not val:
        raise EnvironmentError(f"Variabile '{env_var}' non trovata in config.env!")
    return Path(val)

# --- CLASSE PER CONSERVARE INFORMAZIONI ---
@dataclass(frozen=True)
class DatasetInfo:
    name: str
    path: Path
    target: str
    tipo: str
    col_cont: list[str]
    colonne: list[str]

@dataclass(frozen=True)
class DatasetConfig:
    DEPRESSION: DatasetInfo
    ADULT: DatasetInfo
    IRRIGATION: DatasetInfo
    DIABETE_3: DatasetInfo
    DIABETE_2_NB: DatasetInfo
    DIABETE_2_BL: DatasetInfo

# --- PERCORSI PRIVATI (letti da config.env) ---
DEPRESSION_DATASET = get_path("DEPRESSION_DATASET")
ADULT_DATASET = get_path("ADULT_DATASET")
IRRIGATION_DATASET = get_path("IRRIGATION_DATASET")
DIABETE_3_CLASSI = get_path("DIABETE_3_CLASSI")
DIABETE_2_CLASSI_NONBILANCIATO = get_path("DIABETE_2_CLASSI_NONBILANCIATO")
DIABETE_2_CLASSI_BILANCIATO = get_path("DIABETE_2_CLASSI_BILANCIATO")


# --- PARAMETRI GLOBALI CONDIVISI ---
DEFAULT_N_BINS = 7
MIN_BIN_SIZE = 0.05
OUTPUT_DIR = get_path("OUTPUT_DIR")
OUTPUT_DIR_BINNED = get_path("OUTPUT_DIR_BINNED")
OUTPUT_CAT_DATASET = get_path("OUTPUT_CAT_DATASET")
OUTPUT_CAT_FULL = get_path("OUTPUT_CAT_FULL")
#Termini per dizionario
DEPRESSION = "depression"
ADULT = "adult"
IRRIGATION = "irrigation"
DIABETE_3 = "diabete_3"
DIABETE_2_NB = "diabete_2_nb"
DIABETE_2_BL = "diabete_2_bl"
# --- ISTANZIAZIONE CLASSE DATASET INFO ---
DATASET_CONFIG = DatasetConfig(
    DEPRESSION = DatasetInfo(
        name="student_depression",
        path=DEPRESSION_DATASET,
        target="Depression",
        tipo="depression",
        colonne=[],
        col_cont= ['Age', 'CGPA', 'Work/Study Hours']
    ),
    ADULT= DatasetInfo(
        name= "adult",
        path = ADULT_DATASET,
        target= "Salary",
        tipo = "adult",
        colonne=["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
                    "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "Salary"],
        col_cont=["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
    ),
    IRRIGATION= DatasetInfo(
        name= "irrigation",
        path = IRRIGATION_DATASET,
        target= "Irrigation_Need",
        tipo = "irrigation",
        colonne=[],
        col_cont=["Soil_pH","Soil_Moisture","Organic_Carbon","Electrical_Conductivity","Temperature_C","Humidity","Rainfall_mm","Sunlight_Hours",
                  "Wind_Speed_kmh", "Field_Area_hectare", "Previous_Irrigation_mm"],
    ),
    DIABETE_3= DatasetInfo(
        name= "diabete_3_non_bilanciato",
        path = DIABETE_3_CLASSI,
        target = "Diabetes_012",
        tipo="diabetes",
        colonne=[],
        col_cont=["BMI","MentHlth","PhysHlth"]
    ),
    DIABETE_2_NB= DatasetInfo(
        name="diabete_2_nonbilanciato",
        path=DIABETE_2_CLASSI_NONBILANCIATO,
        target="Diabetes_binary",
        tipo="diabetes",
        colonne=[],
        col_cont=["BMI","MentHlth","PhysHlth"]
    ),
    DIABETE_2_BL= DatasetInfo(
        name="diabete_2_bilanciato",
        path=DIABETE_2_CLASSI_BILANCIATO,
        target="Diabetes_binary",
        tipo="diabetes",
        colonne=[],
        col_cont=["BMI","MentHlth","PhysHlth"]
    )
)
"""
DATASETS_CONFIG = {
    DEPRESSION: {
        "name": "student_depression",
        "path": DEPRESSION_DATASET,
        "target": "Depression",
        "tipo": "student_depression"
    },
    ADULT: {
        "name": "adult",
        "path": ADULT_DATASET,
        "target": "Salary",
        "tipo": "adult",
        "colonne": ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
                    "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "Salary"]
    },
    IRRIGATION: {
        "name": "irrigation",
        "path": IRRIGATION_DATASET,
        "target": "Irrigation_Need",
        "tipo": "irrigation"
    },
    DIABETE_3: {
        "name": "diabete_3_nonbilanciato",
        "path": DIABETE_3_CLASSI,
        "target": "Diabetes_012",
        "tipo": "diabetes"
    },
    DIABETE_2_NB: {
        "name": "diabete_2_nonbilanciato",
        "path": DIABETE_2_CLASSI_NONBILANCIATO,
        "target": "Diabetes_binary",
        "tipo": "diabetes"
    },
    DIABETE_2_BL:{
        "name": "diabete_2_bilanciato",
        "path": DIABETE_2_CLASSI_BILANCIATO,
        "target": "Diabetes_binary",
        "tipo": "diabetes"
    }
}
"""

