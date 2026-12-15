import json

from transformers import AutoTokenizer
from src.skill_extraction.data.utils import load_skill_dataset
from src.skill_extraction.models.constants import DATASET_DIR, FORCE_REPROCESS, MAX_LENGTH, MODEL_NAME, OUTPUT_DIR, TAG2ID, TOKENIZER_DIR
import logging
from datasets import load_from_disk
from src.skill_extraction.data.constants import dataset_name, dataset_revision
from importlib.metadata import version

logger = logging.getLogger(__name__)

def tokenize_and_align_labels(
    examples,
    tokenizer: AutoTokenizer,
    max_length: int = 256,
    tag2id: dict = TAG2ID,
    debug: bool = False
):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length
    )

    all_labels = []
    all_word_ids = []
    for batch_idx, tags in enumerate(examples["tags_skill"]):
        word_ids = tokenized_inputs.word_ids(
            batch_index=batch_idx
        )

        labels = []
        previous_word_idx = None
        for word_idx in word_ids:
            if word_idx is None: # special tokens
                labels.append(-100)
            elif word_idx != previous_word_idx: # first subword
                labels.append(tag2id[tags[word_idx]])
            else:
                labels.append(-100) # continuation subword
            previous_word_idx = word_idx

        all_word_ids.append([
            wid if wid is not None else -1
            for wid in word_ids
        ])


        if debug and batch_idx == 1:
            subword_tokens = tokenizer.convert_ids_to_tokens(tokenized_inputs["input_ids"][batch_idx])
            for subword, wid, label in zip(subword_tokens, word_ids, labels):
                print(f"Subword: {subword} - Word ID: {wid} - Label: {label}")

        all_labels.append(labels)

    tokenized_inputs["labels"] = all_labels
    tokenized_inputs["word_ids"] = all_word_ids

    return tokenized_inputs

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
        add_prefix_space=True
    )
    assert tokenizer.is_fast
    logger.info(f"Loaded auto tokenizer")


    if DATASET_DIR.exists() and not FORCE_REPROCESS:

        logger.info("Loading previously tokenized dataset...")

        tokenized_dataset = load_from_disk(
            str(DATASET_DIR)
        )

        logger.info("Loaded tokenized dataset")
    else:
        dataset = load_skill_dataset()

        tokenized_dataset = dataset.map(
            lambda examples: tokenize_and_align_labels(
                examples,
                tokenizer,
                max_length=MAX_LENGTH
            ),
            batched=True,
            desc="Tokenizing and aligning BIO labels"
        )

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        tokenized_dataset.save_to_disk(
            str(DATASET_DIR)
        )

        tokenizer.save_pretrained(
            str(TOKENIZER_DIR)
        )

        logger.info("Tokenized dataset saved.")

        metadata = {
            "dataset_name": dataset_name,
            "dataset_revision": dataset_revision,
            "model_name": MODEL_NAME,
            "max_length": MAX_LENGTH,
            "alignment_strategy": "first_subword",
            "tokenizer_add_prefix_space": True,
            "tag2id": TAG2ID,
            "transformers_version": version("transformers"),
            "datasets_version": version("datasets"),
            "torch_version": version("torch"),
        }

        with open(
            OUTPUT_DIR / "preprocessing_metadata.json",
            "w"
        ) as f:
            json.dump(metadata, f, indent=4)
            