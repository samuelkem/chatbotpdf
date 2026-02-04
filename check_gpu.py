import torch

print("--- GPU Detection ---")
print(f"CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print("PyTorch is still using the CPU-only build.")
    # This prints where the current torch is actually located
    import torch
    print(f"Torch Path: {torch.__file__}")