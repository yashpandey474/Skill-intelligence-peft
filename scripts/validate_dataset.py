from src.skill_extraction.data.bio_validator import validate_bio
from datasets import load_dataset
from src.skill_extraction.data.constants import dataset_revision, dataset_name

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