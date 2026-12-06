import gc
import os
import pytest

# Restrict threading pools to avoid OpenBLAS Windows memory exhaustion during multiprocessing DataLoader spawning
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch

@pytest.fixture(autouse=True)
def cleanup_memory_after_test():
    """Autouse fixture to clean up PyTorch CUDA cache and run garbage collection after each test."""
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
