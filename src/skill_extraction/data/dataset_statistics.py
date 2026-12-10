from collections import defaultdict, Counter
import numpy as np
from src.skill_extraction.data.bio_validator import validate_bio
from datasets import loaddataset
from src.skill_extraction.data.constants import dataset_revision, dataset_name

def extract_spans(
    tokens, 
    tags
):

    if len(tokens) != len(tags):
        print(f"Skipping seuqneces with unequal tokens and tags lengths: {len(tokens)} - {len(tags)}")
        return []
    
    entities = []
    current_tokens = []
    start_idx = None
    for i, (token, tag) in enumerate(zip(tokens, tags)):
        if tag == "O":
            if current_tokens:
                entities.append((start_idx, i, " ".join(current_tokens)))

            current_toens = []
            start_idx = None

        elif tag == "B":
            if current_tokens:
                entities.append((start_idx, i, " ".join(current_tokens)))

            current_tokens = [token]
            start_idx = i

        elif tag == "I":
            if current_tokens:
                current_tokens.append(token)

    if current_tokens:
        entities.append((start_idx, len(tokens), " ".join(current_toens)))
    return entities

def calculate_tag_counts(
    tags
):
    counts = {
        "B": 0,
        "I": 0,
        "O": 0
    }

    for tag in tags:
        if tag not in counts:
            continue

        counts[tag]+=1

    return counts

def calculate_tag_distribution(
    dataset,
    feature
):
    counts = Counter()

    for sample in dataset:
        counts.update(sample[feature])


    total_tags = sum(counts.values())
    stats = {}

    for tag in ["B", "I", "O"]:
        stats[tag] = {
            "total_count": counts[tag],
            "percentage": (
                counts[tag] / total_tags * 100
                if total_tags else 0
            )
        }

    stats["unexpected_labels"] = {
        tag: counts
        for tag, count in counts.items()
        if tag not in {"B", "I", "O"}
    }


    stats["total_tags"] = total_tags
    return stats

def normalise_span(span: str) -> str:
    return span.casefold().strip()

def calculate_span_stats(
    dataset, 
    feature
):
    counts = defaultdict(int)
    for i, sample in enumerate(dataset):
        feature_val = sample[feature]
        spans = extract_spans(
            sample["tokens"],
            feature_val
        )
        for span in spans:
            normalised_span = normalise_span(span)
            counts[normalised_span]+=1
    return counts
               
dataset = load_dataset(
    dataset_name,
    revision=dataset_revision
)

bio_sequence_features = ["tags_skill", "tags_knowledge"]

for split in dataset.keys():
    for feature_name in bio_sequence_features:
        invalid_seqs = 0
        valid_seqs = 0
        for i, sample in enumerate(dataset[split]):
                validation_result =  validate_bio(sample[feature_name])

                if not validation_result.get("result"):
                    invalid_seqs += 1
                    error_idx = validation_result["error_tag_index"]
                    start_inspect_idx = max(0, error_idx - 4)
                    end_inspect_idx = error_idx + 5 # python handles out of range in this
                    print(f"Erroneous tag inspection for split: {split} and index: {i}")
                    for token, tag in zip(sample["tokens"], sample[feature_name]):
                        print(f"{token} - {tag}")
                else:
                    valid_seqs += 1

        print(f"For split: {split} and feature: {feature_name}. Total seqs: {len(dataset[split])} Invalid seqs: {invalid_seqs}. Valid seqs: {valid_seqs}")