import os
import sys
import torch
import torch.nn as nn

# Add da2_repo/src to sys.path so `from da2.model.spherevit import SphereViT` works
DA2_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "da2_repo", "src")
if DA2_SRC not in sys.path:
    sys.path.insert(0, DA2_SRC)

# Hardcoded config matching the pretrained DA-2 weights (from configs/infer.json)
DA2_CONFIG = {
    "inference": {
        "min_pixels": 580000,
        "max_pixels": 620000,
    },
    "spherevit": {
        "vit_w_esphere": {
            "input_dims": [1024, 1024, 1024, 1024],
            "hidden_dim": 512,
            "num_heads": 8,
            "expansion": 4,
            "num_layers_head": [2, 2, 2],
            "dropout": 0.0,
            "layer_scale": 0.0001,
            "out_dim": 64,
            "kernel_size": 3,
            "num_prompt_blocks": 1,
            "use_norm": False,
        },
        "sphere": {
            "width": 1092,
            "height": 546,
            "hfov": 6.2832,
            "vfov": 3.1416,
        },
    },
}


class DA2Model(nn.Module):
    """Wrapper around DA-2 SphereViT for ComfyUI integration."""

    def __init__(self):
        super().__init__()
        from da2.model.spherevit import SphereViT

        self.core = SphereViT.from_pretrained("haodongli/DA-2", config=DA2_CONFIG)

    def to(self, *args, **kwargs):
        # SphereViT.to() sets self.device from args[0], used to place sphere
        # direction tensors on the correct device during forward(). nn.Module.to()
        # only calls _apply() on children (moving parameters) but never calls
        # their .to(), so we must invoke it explicitly.
        self.core.to(*args, **kwargs)
        return super().to(*args, **kwargs)

    def forward(self, image):
        """
        Args:
            image: [B, C, H, W] float tensor in [0, 1]
        Returns:
            dict with "pred_distance": [B, H, W] float tensor
        """
        distance = self.core(image)  # [B, H, W]
        return {"pred_distance": distance}
