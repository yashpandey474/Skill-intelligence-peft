import torch
from transformers import AutoModel, AutoTokenizer

def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    else:
        return torch.device("cpu")

selected_device = select_device()
model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# model.eval() # by default, it is in training mode
model.to(selected_device)
text = "Experience with Python, machine learning, SQL and cloud computing"

inputs = tokenizer(
    text,
    return_tensors="pt",
    padding=True,
    truncation=True,
)
inputs = {k: v.to(selected_device) for k, v in inputs.items()}

with torch.inference_mode():
    outputs = model(**inputs)
if selected_device.type == "mps":
    torch.mps.synchronize()

print(f"Selected device: {selected_device}\nOutput shape: {outputs.last_hidden_state.shape}\nOutput device: {outputs.last_hidden_state.device}\nPyTorch version: {torch.__version__}")
print("Model device:", next(model.parameters()).device)
print("Input device:", inputs["input_ids"].device)
print("Output device:", outputs.last_hidden_state.device)