from pathlib import Path


TAG2ID = {
    "O": 0,
    "B": 1,
    "I": 2
}

ID2LABEL = {
    0: "O",
    1: "B-SKILL",
    2: "I-SKILL"
}

MODEL_NAME = "FacebookAI/roberta-base"
NUM_LABELS = 3
MAX_LENGTH = 256

OUTPUT_DIR = Path(
    "data/processed/skillspan_roberta_base"
)

DATASET_DIR = OUTPUT_DIR / "dataset"
TOKENIZER_DIR = OUTPUT_DIR / "tokenizer"

FORCE_REPROCESS = False