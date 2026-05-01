from __future__ import annotations

from functools import lru_cache
import io
from pathlib import Path
from typing import Any, Literal, TypedDict

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .model import BaselineCNN, ImprovedCNN, build_pretrained_resnet18
from .groq_client import GroqDisabled, generate_alert_text

ModelName = Literal["baseline", "improved", "pretrained"]


CLASSES: list[str] = [
    "00001",
    "00002",
    "00003",
    "00004",
    "00005",
    "00007",
    "00009",
    "00010",
    "00012",
    "00013",
    "00025",
    "00038",
]

LABEL_TO_MESSAGE: dict[str, str] = {
    "00001": "Speed limit (30km/h)",
    "00002": "Speed limit (50km/h)",
    "00003": "Speed limit (60km/h)",
    "00004": "Speed limit (70km/h)",
    "00005": "Speed limit (80km/h)",
    "00007": "Speed limit (100km/h)",
    "00009": "No passing",
    "00010": "No passing for vehicles over 3.5 metric tons",
    "00012": "Priority road",
    "00013": "Yield",
    "00025": "Road work",
    "00038": "Keep right",
}


class Prediction(TypedDict):
    label: str
    message: str
    confidence: float
    index: int
    alert: str


def _models_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "saved_models"


def _checkpoint_path(model_name: ModelName) -> Path:
    name_to_file = {
        "baseline": "baseline.pth",
        "improved": "improved.pth",
        "pretrained": "pretrained.pth",
    }
    path = _models_dir() / name_to_file[model_name]
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    return path


def _make_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ]
    )


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return _make_transform()(image).unsqueeze(0)


def _instantiate_model(model_name: ModelName) -> torch.nn.Module:
    num_classes = len(CLASSES)
    if model_name == "baseline":
        return BaselineCNN(num_classes)
    if model_name == "improved":
        return ImprovedCNN(num_classes)
    return build_pretrained_resnet18(num_classes)


@lru_cache(maxsize=3)
def get_model(model_name: ModelName = "improved") -> torch.nn.Module:
    model = _instantiate_model(model_name)
    state: Any = torch.load(_checkpoint_path(model_name), map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


@torch.inference_mode()
def predict(image_bytes: bytes, model_name: ModelName = "improved") -> Prediction:
    model = get_model(model_name)
    x = preprocess_image(image_bytes)
    logits = model(x)
    probs = F.softmax(logits, dim=1)[0]
    confidence_tensor, idx_tensor = torch.max(probs, dim=0)
    index = int(idx_tensor.item())
    confidence = float(confidence_tensor.item())
    label = CLASSES[index] if 0 <= index < len(CLASSES) else str(index)
    message = LABEL_TO_MESSAGE.get(label, label)
    alert = default_alert(label=label, message=message)
    return {
        "label": label,
        "message": message,
        "confidence": confidence,
        "index": index,
        "alert": alert,
    }


def default_alert(*, label: str, message: str) -> str:
    if label in {"00001", "00002", "00003", "00004", "00005", "00007"}:
        # Extract number if present, but keep safe fallback.
        return f"{message}. Adjust speed now."
    if label == "00013":
        return "Yield ahead. Slow down and prepare to stop."
    if label == "00012":
        return "Priority road. Proceed with caution."
    if label == "00025":
        return "Road work ahead. Slow down and watch for workers."
    if label == "00038":
        return "Keep right. Move to the right lane."
    if label in {"00009", "00010"}:
        return "No passing zone. Do not overtake."
    return message


@lru_cache(maxsize=64)
def _alert_cache_key(label: str, message: str) -> str:
    return f"{label}|{message}"


_ALERT_CACHE: dict[str, str] = {}


async def enrich_with_groq_alert(result: Prediction) -> Prediction:
    """
    Adds/overrides `alert` with a Groq-generated version when configured.
    Falls back to the default alert when GROQ_API_KEY is missing or request fails.
    """

    cache_key = _alert_cache_key(result["label"], result["message"])
    if cache_key in _ALERT_CACHE:
        result["alert"] = _ALERT_CACHE[cache_key]
        return result

    try:
        alert = await generate_alert_text(
            label=result["label"],
            message=result["message"],
            confidence=result["confidence"],
        )
        print(alert)
    except GroqDisabled:
        return result
    except Exception:
        return result

    if alert:
        _ALERT_CACHE[cache_key] = alert
        result["alert"] = alert
    return result
