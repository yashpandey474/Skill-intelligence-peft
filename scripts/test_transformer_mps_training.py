import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
import torch.optim as optim
from datasets import Dataset

model_name = "distilbert-base-uncased"
texts = [
    "Experience with Python and machine learning.",
    "Experience with SQL and cloud computing."
]
labels = [0, 1]

data = {
    "text": texts, 
    "label": labels
}
dataset = Dataset.from_dict(data)

def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def move_inputs_to_device(inputs, device):
    return {k: v.to(device) for k, v in inputs.items()}

def tokenize_fn(
    batch,
    device=select_device()
):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=128,
    )

selected_device = select_device()

model = AutoModelForSequenceClassification.from_pretrained(
    model_name, 
    num_labels=2
)
model.to(selected_device)
optimizer = optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-2
)
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="no",
    save_strategy="no",
    learning_rate=2e-5,
    per_device_train_batch_size=2,
    num_train_epochs=3,
    weight_decay=0.01,
    optim="adamw_torch",
    seed=42,
    report_to="none",
    dataloader_pin_memory=False,
)

tokenizer = AutoTokenizer.from_pretrained(model_name)

tokenized_ds = dataset.map(
    tokenize_fn,
    batched=True
)


labels = torch.tensor([0, 1])
labels = labels.to(selected_device)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds
)
trainer.train()