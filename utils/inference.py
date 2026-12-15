import torch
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