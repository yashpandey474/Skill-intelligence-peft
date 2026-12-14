from datasets import load_dataset
from src.skill_extraction.data.constants import dataset_name, dataset_revision

def load_skill_dataset():
    dataset = load_dataset(
        dataset_name,
        revision=dataset_revision,
    )
    return dataset
