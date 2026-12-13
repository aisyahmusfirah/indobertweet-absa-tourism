import os
import random
import numpy as np
import torch
from transformers import set_seed
from typing import List

def setup_environment(seed: int = 42, output_dirs: List[str] = None) -> None:
    """
    Mengunci random seed pada seluruh library komputasi untuk menjamin determinisme 
    dan reproducibility eksperimen, serta membuat folder output yang dibutuhkan.
    
    Args:
        seed (int): Nilai acak pengunci (default: 42).
        output_dirs (List[str]): Daftar path direktori yang akan dibuat.
    """
    if output_dirs is None:
        output_dirs = [
            "data/processed",
            "models/indobert",
            "models/indobertweet",
            "results",
            "checkpoints"
        ]
        
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)
    
    # Memastikan eksekusi CUDA bersifat deterministik (jika menggunakan GPU)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    for directory in output_dirs:
        os.makedirs(directory, exist_ok=True)
        
    print(f"[UTILS] Seed terkunci pada nilai: {seed}")
    print(f"[UTILS] Direktori kerja berhasil disiapkan: {output_dirs}")