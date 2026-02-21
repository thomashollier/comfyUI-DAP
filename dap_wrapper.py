import os
import sys
import torch
import torch.nn as nn

# Absolute paths for DAP internals
DAP_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dap")
DINOV3_REPO_DIR = os.path.join(
    DAP_ROOT, "depth_anything_v2_metric", "depth_anything_v2", "dinov3"
)


def _ensure_dap_importable():
    """Add DAP root to sys.path so its internal imports resolve."""
    if DAP_ROOT not in sys.path:
        sys.path.insert(0, DAP_ROOT)


def _get_dinov3_arch(encoder: str) -> str:
    mapping = {
        "vits": "dinov3_vits16",
        "vitb": "dinov3_vitb16",
        "vitl": "dinov3_vitl16",
    }
    return mapping[encoder]


def _get_model_config(encoder: str) -> dict:
    configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    }
    return configs[encoder]


def build_dap_model(encoder: str = "vitl") -> nn.Module:
    """Build a DAP model with correct absolute paths for DINOv3."""
    _ensure_dap_importable()

    from depth_anything_v2_metric.depth_anything_v2.dpt import DepthAnythingV2

    config = _get_model_config(encoder)
    dinov3_arch = _get_dinov3_arch(encoder)

    model = DepthAnythingV2(
        **{**config, "max_depth": 1.0},
        dinov3_repo_dir=DINOV3_REPO_DIR,
        dinov3_arch=dinov3_arch,
        dinov3_weight="",
    )
    return model


class DAPModel(nn.Module):
    """Wrapper matching the original DAP forward() contract."""

    def __init__(self, encoder: str = "vitl"):
        super().__init__()
        self.max_depth = 1.0
        self.core = build_dap_model(encoder)
        self.patch_size = self.core.patch_size

    def forward(self, image):
        if image.dim() == 3:
            image = image.unsqueeze(0)
        erp_pred, mask_pred = self.core(image)
        erp_pred = erp_pred.unsqueeze(1)
        erp_pred[erp_pred < 0] = 0
        mask_pred = mask_pred.unsqueeze(1)
        return {
            "pred_depth": erp_pred * self.max_depth,
            "pred_mask": mask_pred,
        }


def download_dap_weights(models_dir: str) -> str:
    """Download DAP weights from HuggingFace to models_dir/dap/model.pth."""
    from huggingface_hub import hf_hub_download

    dap_dir = os.path.join(models_dir, "dap")
    os.makedirs(dap_dir, exist_ok=True)

    weight_path = os.path.join(dap_dir, "model.pth")
    if os.path.isfile(weight_path):
        return weight_path

    downloaded = hf_hub_download(
        repo_id="Insta360-Research/DAP-weights",
        filename="model.pth",
        local_dir=dap_dir,
    )
    return downloaded


def load_dap_weights(model: nn.Module, weight_path: str) -> nn.Module:
    """Load state dict, stripping DataParallel 'module.' prefix if present."""
    state = torch.load(weight_path, map_location="cpu", weights_only=False)

    if "model" in state:
        state = state["model"]

    # Strip 'module.' prefix from DataParallel training
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.removeprefix("module."): v for k, v in state.items()}

    model.load_state_dict(state, strict=False)
    return model
