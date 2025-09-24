import os
from dataclasses import dataclass

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

@dataclass
class Paths:
    base_dir: str = BASE_DIR
    data_dir: str = DATA_DIR
    models_dir: str = MODELS_DIR
