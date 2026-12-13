from collections import defaultdict, Counter
import numpy as np
from src.skill_extraction.data.models import Span
from src.skill_extraction.data.bio_validator import validate_bio
from datasets import load_dataset
from src.skill_extraction.data.constants import dataset_revision, dataset_name
import logging

logger = logging.getLogger(__name__)
def extract_spans(
    tokens, 
    tags
) -> list[Span]:
    if len(tokens) != len(tags):
        logger.info(f"Skipping seuqneces with unequal tokens and tags lengths: {len(tokens)} - {len(tags)}")
        return []
    
    entities = []
    current_tokens = []
    start_idx = None
    for i, (token, tag) in enumerate(zip(tokens, tags)):
        if tag == "O":
            if current_tokens:
                entities.append(
                    Span(
                        start_index=start_idx,
                        end_index=i, 
                        entity_string=" ".join(current_tokens)
                    )
                )

            current_tokens = []
            start_idx = None

        elif tag == "B":
            if current_tokens:
                entities.append(
                    Span(
                        start_index=start_idx, 
                        end_index=i, 
                        entity_string=" ".join(current_tokens)
                    )
                )

            current_tokens = [token]
            start_idx = i

        elif tag == "I":
            if current_tokens:
                current_tokens.append(token)

    if current_tokens:
        entities.append(
            Span(
                start_index=start_idx,
                end_index=len(tokens), 
                entity_string=" ".join(current_tokens)
            )
        )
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
        spans: list[Span] = extract_spans(
            sample["tokens"],
            feature_val
        )
        for span in spans:
            normalised_span = normalise_span(span.entity_string)
            counts[normalised_span]+=1
    return counts

def calculate_sentence_stats(dataset):
    sentence_lengths = np.array([
        len(sample["tokens"])
        for sample in dataset
    ])    

    return {
        "total_sentences": len(sentence_lengths),
        "mean": float(np.mean(sentence_lengths)),
        "median": float(np.median(sentence_lengths)),
        "p90": float(np.percentile(sentence_lengths, 90)),
        "p95": float(np.percentile(sentence_lengths, 95)),
        "max": int(np.max(sentence_lengths))
    }   

def calculate_source_stats(dataset, feature):

    source_stats = defaultdict(
        lambda: {
            "sentences": 0,
            "spans": 0
        }
    )

    for sample in dataset:
        source = sample["source"]
        source_stats[source]["sentences"] += 1
        spans = extract_spans(
            sample["tokens"],
            sample[feature]
        )
        source_stats[source]["spans"] += len(spans)
    return dict(source_stats)