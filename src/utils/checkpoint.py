import os
import shutil
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn

def save_checkpoint(
    state: Dict[str, Any],
    filepath: str,
    is_best: bool = False,
    best_filepath: Optional[str] = None,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    torch.save(state, filepath)

    if is_best and best_filepath:
        best_dir = os.path.dirname(os.path.abspath(best_filepath))
        os.makedirs(best_dir, exist_ok=True)
        tmp_best = f"{best_filepath}.tmp"
        shutil.copyfile(filepath, tmp_best)
        os.replace(tmp_best, best_filepath)

    return filepath

def load_checkpoint(
    filepath: str,
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Không tìm thấy file checkpoint: '{filepath}'")

    try:
        checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    except TypeError:
        # Fallback cho các phiên bản PyTorch cũ chưa có tham số weights_only
        checkpoint = torch.load(filepath, map_location=device)

    if model is not None:
        model_state = checkpoint.get("model_state", checkpoint)

        cleaned_state = {}
        for k, v in model_state.items():
            if k.startswith("module."):
                cleaned_state[k[7:]] = v
            else:
                cleaned_state[k] = v
        model.load_state_dict(cleaned_state)

    if optimizer is not None and "optimizer_state" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        except Exception as e:
            print(f"[Cảnh báo] Không thể nạp optimizer_state: {e}")

    if scheduler is not None and "scheduler_state" in checkpoint:
        try:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        except Exception as e:
            print(f"[Cảnh báo] Không thể nạp scheduler_state: {e}")

    if scaler is not None and "scaler_state" in checkpoint:
        try:
            scaler.load_state_dict(checkpoint["scaler_state"])
        except Exception as e:
            print(f"[Cảnh báo] Không thể nạp scaler_state: {e}")

    return checkpoint
