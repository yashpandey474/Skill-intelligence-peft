import torch

cuda_available = torch.cuda.is_available()
mps_available = torch.backends.mps.is_available()
mps_built = torch.backends.mps.is_built()

# selected_device = torch.device()
def select_device():
    cuda_available = torch.cuda.is_available()
    mps_available = torch.backends.mps.is_available()
    mps_built = torch.backends.mps.is_built()
    if cuda_available:
        return torch.device("cuda")
    elif mps_available and mps_built:
        return torch.device("mps")
    else:
        return torch.device("cpu")
    
selected_device = select_device()
print(f"CUDA available: {cuda_available}\nMPS available: {mps_available}\nMPS built: {mps_built}\nSelected device: {selected_device}")

# Check that the selected device actually accelerates GPU operations

x = torch.randn(512, 512, device=selected_device)
y = torch.randn(512, 512, device=selected_device)

z = x @ y  # Matrix multiplication

if selected_device.type == "mps":
    # For MPS, we need to synchronize the device to ensure that the operation has completed
    torch.mps.synchronize()

print(f"Output shape: {z.shape}")
print(f"Output device: {z.device}")
print(f"PyTorch version: {torch.__version__}")