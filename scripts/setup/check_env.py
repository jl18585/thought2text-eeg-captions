#!/usr/bin/env python
"""Print environment info: package versions, CUDA/GPU, paths and free disk space."""
import importlib
import os
import shutil
import sys

print(f"python      {sys.version.split()[0]}  ({sys.executable})")
for mod in ("numpy", "pandas", "yaml", "PIL", "transformers", "huggingface_hub", "torch", "torchvision"):
    try:
        m = importlib.import_module(mod)
        print(f"{mod:<12}{getattr(m, '__version__', '?')}")
    except ImportError:
        print(f"{mod:<12}MISSING")

try:
    import torch

    print(f"cuda        available={torch.cuda.is_available()} build={torch.version.cuda}")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"gpu[{i}]      {p.name}  {p.total_memory / 2**30:.1f} GiB")
except ImportError:
    pass

root = os.environ.get("B2L_ROOT")
print(f"B2L_ROOT    {root}")
if root and os.path.exists(root):
    du = shutil.disk_usage(root)
    print(f"disk        free {du.free / 2**30:.1f} GiB / total {du.total / 2**30:.1f} GiB")
print(f"HF_HOME     {os.environ.get('HF_HOME')}")
