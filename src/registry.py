from __future__ import annotations

from typing import Any, Dict, List, Type

from src.models.retamamba import ReTAMamba

ModelType = Type[Any]

MODEL_REGISTRY: Dict[str, ModelType] = {
    "retamamba": ReTAMamba,
}


def available_models() -> List[str]:
    return sorted(MODEL_REGISTRY.keys())


def get_model_class(name: str, *, verbose: bool = False) -> ModelType:
    key = name.lower().strip()
    if key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model name: {key}. Available: {available_models()}")

    cls = MODEL_REGISTRY[key]
    if verbose:
        print(f"[MODEL_REGISTRY] name={key} class={cls.__name__} module={cls.__module__}")
    return cls
