from transformers import AutoTokenizer
from src.skill_extraction.data.utils import load_skill_dataset
from src.skill_extraction.models.constants import TAG2ID
def tokenize_and_align_labels(
    examples,
    tokenizer: AutoTokenizer,
    max_length: int = 256,
    tag2id: dict = TAG2ID
):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length
    )

    all_labels = []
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


        subword_tokens = tokenizer.convert_ids_to_tokens(tokenized_inputs["input_ids"][batch_idx])
        for subword, wid, label in zip(subword_tokens, word_ids, labels):
            print(f"Subword: {subword} - Word ID: {wid} - Label: {label}")

        all_labels.append(labels)
        break

    tokenized_inputs["labels"] = all_labels
    return tokenized_inputs

if __name__ == "__main__":
    MODEL_NAME = "FacebookAI/roberta-base"

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
        add_prefix_space=True
    )
    dataset = load_skill_dataset()
    tokenize_and_align_labels(
        examples=dataset["train"],
        tokenizer=tokenizer,
        max_length=256
    )