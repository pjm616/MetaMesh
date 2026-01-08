from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .meta_decoder import MetaMeshConfig, prepare_meta_mesh, train_model, evaluate_model

base_path_for_AI = ""


def _normalize_base_path(base_path: Optional[str]) -> str:
    if base_path is None:
        return base_path_for_AI or ""
    return base_path


def _apply_config_overrides(cfg: MetaMeshConfig, overrides: Optional[Dict[str, Any]]) -> MetaMeshConfig:
    if not overrides:
        return cfg
    for key, value in overrides.items():
        if hasattr(cfg, key) and value is not None:
            setattr(cfg, key, value)
    return cfg


def meta_mesh_train_and_test(
    train: bool = True,
    test: bool = True,
    base_path: Optional[str] = None,
    device: Optional[str] = None,
    checkpoint: Optional[str] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """面向 AI4Sci 智能体规范的默认入口函数。"""

    resolved_base = _normalize_base_path(base_path)
    cfg = MetaMeshConfig(base_path=resolved_base)
    cfg = _apply_config_overrides(cfg, config_overrides)

    torch_device = torch.device(device) if device else None

    model, exp_map, dataset_tuple, log_dir, torch_device, model_tag = prepare_meta_mesh(cfg, torch_device)

    results: Dict[str, Any] = {
        "train_result": None,
        "evaluate_result": None,
        "extra_info": {
            "log_dir": str(log_dir),
            "model_tag": model_tag,
            "config": cfg.__dict__.copy(),
        },
    }

    if train:
        train_message, summary = train_model(
            model=model,
            exp_map=exp_map,
            dataset_tuple=dataset_tuple,
            log_dir=log_dir,
            cfg=cfg,
            device=torch_device,
        )
        results["train_result"] = train_message
        results["extra_info"]["train_summary"] = summary
        epochs = summary.get("epochs") or 0
        if epochs > 0:
            results["extra_info"]["latest_checkpoint"] = str(log_dir / f"{epochs - 1}_model_full.pth")

    if test:
        checkpoint_path = None
        if checkpoint:
            checkpoint_path = Path(checkpoint)
            if not checkpoint_path.is_absolute():
                checkpoint_path = Path(resolved_base or ".").resolve() / checkpoint_path
        eval_message = evaluate_model(
            model=model,
            exp_map=exp_map,
            dataset_tuple=dataset_tuple,
            device=torch_device,
            input_size=cfg.input_size,
            checkpoint_path=checkpoint_path,
        )
        results["evaluate_result"] = eval_message

    return results
