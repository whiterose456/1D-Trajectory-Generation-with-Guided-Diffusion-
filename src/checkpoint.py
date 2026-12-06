"""Checkpoint loading helpers with backwards compatibility for weights-only files."""
import torch


def load_model_checkpoint(model, checkpoint_path, device):
    """Load either a legacy state_dict or the richer training checkpoint format."""
    payload = torch.load(checkpoint_path, map_location=device)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        model.load_state_dict(payload["model_state_dict"])
        return payload
    if isinstance(payload, dict) and "state_dict" in payload:
        model.load_state_dict(payload["state_dict"])
        return payload
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a model state_dict.")
    model.load_state_dict(payload)
    return None
