from datasets import load_dataset
from src.skill_extraction.data.dataset_statistics import calculate_sentence_stats, calculate_source_stats, calculate_span_stats, calculate_tag_distribution
from src.skill_extraction.data.constants import dataset_name, dataset_revision

dataset = load_dataset(
    dataset_name,
    revision=dataset_revision,
)

for split_name in dataset:
    split_data = dataset[split_name]

    print(f"SPLIT: {split_name}")

    sentence_stats = calculate_sentence_stats(
        split_data
    )

    print(f"Sentence statistics: ", sentence_stats)

    for feature in ["tags_skill", "tags_knowledge"]:
        print(f"FEATURE: {feature}")

        print(
            "Tag distribution:",
            calculate_tag_distribution(split_data, feature)
        )

        print(
            "Span statistics:",
            calculate_span_stats(split_data, feature)
        )

        print(
            "Source statistics:",
            calculate_source_stats(split_data, feature)
        )