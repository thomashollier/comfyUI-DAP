import os
import sys
import torch
import torch.nn as nn

PANDA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "panda_repo")

MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}

WEIGHT_FILENAMES = {
    "vits": "panda_small.pth",
    "vitb": "panda_base.pth",
    "vitl": "panda_large.pth",
}

# Prefixes that collide between DAP and PanDA sys.modules entries
_CONFLICTING_PREFIXES = (
    "depth_anything_v2_metric",
    "depth_anything_v2",
    "depth_anything_utils",
    "networks",
)


def _module_conflicts(key):
    """Return True if *key* belongs to a namespace shared by DAP and PanDA."""
    for prefix in _CONFLICTING_PREFIXES:
        if key == prefix or key.startswith(prefix + "."):
            return True
    return False


def build_panda_model(encoder="vitl"):
    """Build a PanDA DepthAnythingV2 + LoRA model.

    Temporarily isolates sys.modules / sys.path so that PanDA's
    ``depth_anything_v2_metric`` package does not collide with DAP's
    identically-named package.
    """
    # 1. Snapshot and remove conflicting cached modules
    saved_modules = {}
    for key in list(sys.modules.keys()):
        if _module_conflicts(key):
            saved_modules[key] = sys.modules.pop(key)

    saved_path = list(sys.path)
    sys.path.insert(0, PANDA_ROOT)

    try:
        # 2. Import PanDA's copies (now the only ones on sys.path)
        from depth_anything_v2_metric.depth_anything_v2.dpt import DepthAnythingV2
        from networks.utils import LoRA_Depth_Anything_v2

        # 3. Build model
        config = MODEL_CONFIGS[encoder]
        model = DepthAnythingV2(**{**config, "max_depth": 1.0})
        LoRA_Depth_Anything_v2(model, r=4)  # modifies model in-place

        return model
    finally:
        # 4. Remove PanDA modules from the cache
        for key in list(sys.modules.keys()):
            if _module_conflicts(key):
                del sys.modules[key]

        # 5. Restore previously cached DAP modules
        sys.modules.update(saved_modules)

        # 6. Restore sys.path
        sys.path[:] = saved_path


class PanDAModel(nn.Module):
    """Thin wrapper that presents the same dict-based interface as DAPModel."""

    def __init__(self, encoder="vitl"):
        super().__init__()
        self.core = build_panda_model(encoder)

    def forward(self, image):
        if image.dim() == 3:
            image = image.unsqueeze(0)
        # DepthAnythingV2.forward returns [B, H, W] (already * max_depth)
        depth = self.core(image)
        return {"pred_depth": depth.unsqueeze(1)}  # [B, 1, H, W]


def download_panda_weights(models_dir, encoder):
    """Download PanDA weights from HuggingFace to models_dir/panda/<file>."""
    from huggingface_hub import hf_hub_download

    panda_dir = os.path.join(models_dir, "panda")
    os.makedirs(panda_dir, exist_ok=True)

    filename = WEIGHT_FILENAMES[encoder]
    weight_path = os.path.join(panda_dir, filename)
    if os.path.isfile(weight_path):
        return weight_path

    downloaded = hf_hub_download(
        repo_id="ZidongC/PanDA",
        filename=filename,
        local_dir=panda_dir,
    )
    return downloaded


def load_panda_weights(model, weight_path):
    """Load a PanDA checkpoint into *model* (a PanDAModel instance).

    Handles two common prefix patterns found in released checkpoints:
    ``module.``  (DataParallel) and ``core.`` / ``depth_anything.``
    (PanDA class attribute name).
    """
    state = torch.load(weight_path, map_location="cpu", weights_only=False)

    # Strip DataParallel prefix
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.removeprefix("module."): v for k, v in state.items()}

    # Strip PanDA wrapper prefix so keys align with bare DepthAnythingV2
    cleaned = {}
    for k, v in state.items():
        for prefix in ("core.", "depth_anything."):
            if k.startswith(prefix):
                k = k[len(prefix):]
                break
        cleaned[k] = v

    result = model.core.load_state_dict(cleaned, strict=False)
    if result.missing_keys:
        print(f"[PanDA] WARNING — missing keys ({len(result.missing_keys)}):")
        for k in result.missing_keys[:20]:
            print(f"  {k}")
        if len(result.missing_keys) > 20:
            print(f"  ... and {len(result.missing_keys) - 20} more")
    if result.unexpected_keys:
        print(f"[PanDA] unexpected keys ({len(result.unexpected_keys)}):")
        for k in result.unexpected_keys[:10]:
            print(f"  {k}")
    return model
