from pathlib import Path
import torch

BASE = Path("data_folder")
TRAIN_DIR = BASE / "train"
TEST_DIR = BASE / "test_final"

VAL_ROOT = Path("val")
VAL_TIF_DIR = VAL_ROOT / "val" / "Tif_files"
VAL_XML_DIR = VAL_ROOT / "val" / "Xml_files"
VAL_TRUTH_CSV = VAL_ROOT / "val" / "val_truth.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_TO_ID = {
    "Epithelial": 1,
    "Lymphocyte": 2,
    "Neutrophil": 3,
    "Macrophage": 4,
}

ID_TO_CLASS = {v: k for k, v in CLASS_TO_ID.items()}
CLASS_NAMES = ["Epithelial", "Lymphocyte", "Neutrophil", "Macrophage"]