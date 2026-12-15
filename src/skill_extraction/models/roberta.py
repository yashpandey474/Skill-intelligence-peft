from transformers import AutoModelForTokenClassification

from src.skill_extraction.models.constants import ID2LABEL, MODEL_NAME, NUM_LABELS, TAG2ID

import logging

from utils.logging import configure_logging
from utils.inference import select_device

configure_logging()


logger = logging.getLogger(__name__)


if __name__ == "__main__":
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=TAG2ID
    )

    logger.info(model.num_parameters())
    logger.info(model.named_parameters())
    selected_device = select_device()
    model.to(selected_device)
    logger.info(f"model moved to: {selected_device}")