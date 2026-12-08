from datasets import load_dataset

# pinned so that newer versions dont change the results we get
dataset_revision = "33062e6bd0e03a5e01ae299ce0518f4613ef4298"
dataset_name = "jjzha/skillspan"


dataset = load_dataset(
    dataset_name,
    revision=dataset_revision,
)

# Overall summary of the dataset
print(dataset)

non_o_tags = ["B", "I"]
all_tags = ["O"] + non_o_tags

split_names = dataset.keys()
for split in split_names:
    print(f"Split: {split}, Number of samples: {len(dataset[split])}")


# Training features
print(f"Training features: {dataset['train'].features}")
# inspect a few samples from the training dataset
total_samples_processed = 0
for i, sample in enumerate(dataset["train"]):
    current_skill = None
    if "B" not in sample["tags_skill"]:
        continue

    for token, tag in zip(sample["tokens"], sample["tags_skill"]):
        if tag in non_o_tags:
            if tag == "B":
                if current_skill is not None:
                    print(f"Sample {i}, Current skill: {current_skill}")
                current_skill = token
            elif tag == "I":
                if current_skill is None:
                    print(f"Sample {i}, Found 'I' tag without a preceding 'B' tag for token: {token}")
                current_skill += " " + token
        else:
            if current_skill is not None:
                print(f"Sample {i}, Current skill: {current_skill}")
                current_skill = None

    if current_skill is not None:
        print(f"Sample {i}, Current skill: {current_skill}")

    # for feature_name, value in sample.items():
    #     print(f"Sample {i}, Feature: {feature_name}, Value: {value}")
    
    total_samples_processed += 1
    if total_samples_processed >= 5:
        break

# Validate the dataset structure, len(tokens) == len(tags_skill) == len(tags_knowledge)
for split_name in split_names:
    violations = 0
    for i, sample in enumerate(dataset[split_name]):
        if not (len(sample["tokens"]) == len(sample["tags_skill"]) == len(sample["tags_knowledge"])):
            print(f"Length mismatch in split '{split_name}', sample index {i}")
            violations += 1

    print(f"Total violations in split '{split_name}': {violations}")