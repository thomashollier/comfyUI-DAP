import os
import math
import struct
import torch
import torch.nn.functional as F
import numpy as np
import comfy.model_management as mm
import comfy.utils
import folder_paths

from .dap_wrapper import DAPModel, download_dap_weights, load_dap_weights
from .da2_wrapper import DA2Model
from .panda_wrapper import PanDAModel, download_panda_weights, load_panda_weights

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DAPModelLoader:
    _model_cache = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "encoder": (["vitl", "vitb", "vits"], {"default": "vitl"}),
            },
        }

    RETURN_TYPES = ("DAP_MODEL",)
    RETURN_NAMES = ("dap_model",)
    FUNCTION = "load_model"
    CATEGORY = "depth/DAP"
    DESCRIPTION = (
        "Load the DAP (Depth Any Panoramas) model.\n"
        "Downloads weights (~1.46 GB) on first use."
    )

    def load_model(self, encoder):
        if encoder in self._model_cache:
            return (self._model_cache[encoder],)

        models_dir = folder_paths.models_dir
        weight_path = download_dap_weights(models_dir)

        model = DAPModel(encoder=encoder)
        model = load_dap_weights(model, weight_path)
        model.eval()

        self._model_cache[encoder] = model
        return (model,)


class DAPDepthEstimation:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "dap_model": ("DAP_MODEL",),
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("depth", "mask", "masked_depth")
    FUNCTION = "estimate"
    CATEGORY = "depth/DAP"
    DESCRIPTION = (
        "Run DAP depth estimation on an input image.\n"
        "Outputs: depth map, validity mask, and masked depth."
    )

    def estimate(self, dap_model, image):
        device = mm.get_torch_device()
        dap_model.to(device)

        B, H, W, C = image.shape
        patch_size = int(dap_model.patch_size)

        # Pad to multiples of patch_size
        pad_h = (patch_size - H % patch_size) % patch_size
        pad_w = (patch_size - W % patch_size) % patch_size

        # ComfyUI [B,H,W,C] float [0,1] -> [B,C,H,W]
        # No ImageNet normalization — matches DAP's official infer_raw() path
        img_tensor = image.permute(0, 3, 1, 2).to(device)
        if pad_h > 0 or pad_w > 0:
            img_tensor = F.pad(img_tensor, (0, pad_w, 0, pad_h), mode="reflect")

        depth_out = []
        mask_out = []
        masked_depth_out = []

        pbar = comfy.utils.ProgressBar(B)

        with torch.no_grad():
            for i in range(B):
                frame = img_tensor[i:i+1]
                outputs = dap_model(frame)

                pred_depth = outputs["pred_depth"]  # [1,1,H_pad,W_pad]
                pred_mask = outputs["pred_mask"]    # [1,1,H_pad,W_pad]

                # Crop back to original size
                pred_depth = pred_depth[:, :, :H, :W]
                pred_mask = pred_mask[:, :, :H, :W]

                # Squeeze to [H, W]
                pred_depth = pred_depth[0, 0]
                pred_mask = pred_mask[0, 0]

                # Valid mask: regions where (1 - pred_mask) > 0.5
                valid_mask = (1 - pred_mask) > 0.5
                valid_mask_float = valid_mask.float()

                # Masked depth: invalid regions set to 1.0
                masked_depth = pred_depth.clone()
                masked_depth[~valid_mask] = 1.0

                # Clamp to [0, 1]
                depth_norm = torch.clamp(pred_depth, 0.0, 1.0)
                masked_depth_norm = torch.clamp(masked_depth, 0.0, 1.0)

                # To [H, W, 3] for ComfyUI
                depth_3ch = depth_norm.unsqueeze(-1).repeat(1, 1, 3)
                mask_3ch = valid_mask_float.unsqueeze(-1).repeat(1, 1, 3)
                masked_depth_3ch = masked_depth_norm.unsqueeze(-1).repeat(1, 1, 3)

                depth_out.append(depth_3ch.cpu())
                mask_out.append(mask_3ch.cpu())
                masked_depth_out.append(masked_depth_3ch.cpu())

                pbar.update(1)

        # Offload model
        offload_device = mm.unet_offload_device()
        dap_model.to(offload_device)
        mm.soft_empty_cache()

        return (
            torch.stack(depth_out),
            torch.stack(mask_out),
            torch.stack(masked_depth_out),
        )


class DAPDepthVisualize:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "depth": ("IMAGE",),
                "colormap": (
                    ["Spectral", "turbo", "viridis", "plasma", "inferno", "magma", "cividis"],
                    {"default": "Spectral"},
                ),
                "vis_range": (["100m", "10m"], {"default": "100m"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("colored_depth",)
    FUNCTION = "visualize"
    CATEGORY = "depth/DAP"
    DESCRIPTION = (
        "Colorize a depth map using matplotlib colormaps.\n"
        "vis_range controls clipping: 100m uses full [0,1], 10m clips to [0, 0.1]."
    )

    def visualize(self, depth, colormap, vis_range):
        import matplotlib

        B, H, W, C = depth.shape
        results = []

        for i in range(B):
            d = depth[i, :, :, 0].numpy()

            if vis_range == "10m":
                d_clip = np.clip(d, 0.0, 0.1)
                d_norm = d_clip * 10.0
            else:
                d_norm = np.clip(d, 0.0, 1.0)

            colored = matplotlib.colormaps[colormap](d_norm)[..., :3]
            results.append(torch.from_numpy(colored.astype(np.float32)))

        return (torch.stack(results),)


class DAPPointCloudExport:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "depth": ("IMAGE",),
                "image": ("IMAGE",),
                "mask": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "dap_pointcloud"}),
                "downsample": ("INT", {"default": 4, "min": 1, "max": 16}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file_path",)
    FUNCTION = "export"
    OUTPUT_NODE = True
    CATEGORY = "depth/DAP"
    DESCRIPTION = (
        "Export ERP depth map to a colored .ply point cloud.\n"
        "Uses spherical unprojection (equirectangular).\n"
        "Connect file_path to DA3 Preview Point Cloud to view."
    )

    def export(self, depth, image, mask, filename_prefix, downsample):
        output_dir = folder_paths.get_output_directory()

        # Find next available index
        existing = [
            f for f in os.listdir(output_dir)
            if f.startswith(filename_prefix) and f.endswith(".ply")
        ]
        idx = len(existing)
        filename = f"{filename_prefix}_{idx:04d}.ply"
        filepath = os.path.join(output_dir, filename)

        # Use first frame
        d = depth[0, :, :, 0].numpy()        # [H, W]
        img = image[0].numpy()                # [H, W, 3]
        m = mask[0, :, :, 0].numpy() > 0.5   # [H, W] bool

        H, W = d.shape

        # Downsample
        d = d[::downsample, ::downsample]
        img = img[::downsample, ::downsample]
        m = m[::downsample, ::downsample]
        h, w = d.shape

        # Generate UV coordinates [0, 1]
        u = np.linspace(0.5 / w, 1.0 - 0.5 / w, w)
        v = np.linspace(0.5 / h, 1.0 - 0.5 / h, h)
        uu, vv = np.meshgrid(u, v)

        # Spherical unprojection (ERP -> 3D)
        theta = (1.0 - uu) * 2.0 * np.pi  # longitude
        phi = vv * np.pi                    # latitude
        x = d * np.sin(phi) * np.cos(theta)
        y = d * np.cos(phi)
        z = d * np.sin(phi) * np.sin(theta)

        points = np.stack([x, y, z], axis=-1)  # [h, w, 3]
        colors = np.clip(img * 255, 0, 255).astype(np.uint8)

        # Apply mask and flatten
        valid = m & (d > 0)
        pts = points[valid]     # [N, 3]
        cols = colors[valid]    # [N, 3]

        # Write binary PLY
        N = pts.shape[0]
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {N}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )
        with open(filepath, "wb") as f:
            f.write(header.encode("ascii"))
            for i in range(N):
                f.write(struct.pack("<fff", pts[i, 0], pts[i, 1], pts[i, 2]))
                f.write(struct.pack("<BBB", cols[i, 0], cols[i, 1], cols[i, 2]))

        return (filepath,)


class DA2ModelLoader:
    _model_cache = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("DA2_MODEL",)
    RETURN_NAMES = ("da2_model",)
    FUNCTION = "load_model"
    CATEGORY = "depth/DA2"
    DESCRIPTION = (
        "Load the DA-2 (Depth Anything in Any Direction) model.\n"
        "Downloads weights (~1.38 GB) on first use from HuggingFace."
    )

    def load_model(self):
        if "da2" in self._model_cache:
            return (self._model_cache["da2"],)

        model = DA2Model()
        model.eval()

        self._model_cache["da2"] = model
        return (model,)


class DA2DepthEstimation:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "da2_model": ("DA2_MODEL",),
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("depth", "mask")
    FUNCTION = "estimate"
    CATEGORY = "depth/DA2"
    DESCRIPTION = (
        "Run DA-2 depth estimation on an equirectangular input image.\n"
        "Outputs: depth map and an all-ones mask (for compatibility with DAP nodes)."
    )

    def estimate(self, da2_model, image):
        device = mm.get_torch_device()
        da2_model.to(device)

        B, H, W, C = image.shape

        # ComfyUI [B,H,W,C] float [0,1] -> [B,C,H,W]
        img_tensor = image.permute(0, 3, 1, 2).to(device)

        depth_out = []
        mask_out = []

        pbar = comfy.utils.ProgressBar(B)

        with torch.no_grad():
            for i in range(B):
                frame = img_tensor[i : i + 1]
                outputs = da2_model(frame)

                pred_distance = outputs["pred_distance"]  # [1, H, W]
                pred_distance = pred_distance[0]  # [H, W]

                # Clamp to [0, 1] (already 98th-percentile normalized)
                depth_norm = torch.clamp(pred_distance, 0.0, 1.0)

                # All-ones mask (DA-2 has no mask concept)
                valid_mask = torch.ones_like(depth_norm)

                # To [H, W, 3] for ComfyUI
                depth_3ch = depth_norm.unsqueeze(-1).repeat(1, 1, 3)
                mask_3ch = valid_mask.unsqueeze(-1).repeat(1, 1, 3)

                depth_out.append(depth_3ch.cpu())
                mask_out.append(mask_3ch.cpu())

                pbar.update(1)

        # Offload model
        offload_device = mm.unet_offload_device()
        da2_model.to(offload_device)
        mm.soft_empty_cache()

        return (
            torch.stack(depth_out),
            torch.stack(mask_out),
        )


class DepthToNormals:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "depth": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("normals",)
    FUNCTION = "compute"
    CATEGORY = "depth/DAP"
    DESCRIPTION = (
        "Compute surface normals from an equirectangular depth map.\n"
        "Works with DAP, DA-2, and PanDA depth output.\n"
        "Output is RGB-encoded normals: (normal + 1) / 2."
    )

    def compute(self, depth):
        B, H, W, C = depth.shape
        results = []

        for b in range(B):
            d = depth[b, :, :, 0].numpy()  # [H, W]

            # Generate UV coordinates (pixel centers)
            u = np.linspace(0.5 / W, 1.0 - 0.5 / W, W)
            v = np.linspace(0.5 / H, 1.0 - 0.5 / H, H)
            uu, vv = np.meshgrid(u, v)

            # ERP -> 3D points
            theta = (1.0 - uu) * 2.0 * np.pi  # longitude
            phi = vv * np.pi                    # latitude
            x = d * np.sin(phi) * np.cos(theta)
            y = d * np.cos(phi)
            z = d * np.sin(phi) * np.sin(theta)
            points = np.stack([x, y, z], axis=-1)  # [H, W, 3]

            # Finite-difference tangent vectors (wrap horizontally for ERP)
            dp_du = np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)
            dp_dv = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
            # Don't wrap vertically — zero out pole boundaries
            dp_dv[0] = dp_dv[1]
            dp_dv[-1] = dp_dv[-2]

            # Normal = cross(dp_du, dp_dv)
            normal = np.cross(dp_du, dp_dv)
            norm = np.linalg.norm(normal, axis=-1, keepdims=True)
            norm = np.maximum(norm, 1e-8)
            normal = normal / norm

            # Encode as RGB: [-1, 1] -> [0, 1]
            normal_rgb = (normal + 1.0) * 0.5
            results.append(torch.from_numpy(normal_rgb.astype(np.float32)))

        return (torch.stack(results),)


class DepthGamma:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "depth": ("IMAGE",),
                "gamma": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("depth",)
    FUNCTION = "apply_gamma"
    CATEGORY = "depth/DAP"
    DESCRIPTION = (
        "Apply a gamma (power) curve to a depth map.\n"
        "gamma < 1 expands near values (brightens darks).\n"
        "gamma > 1 compresses near values (darkens darks).\n"
        "Works with any depth source (DAP, DA-2, PanDA)."
    )

    def apply_gamma(self, depth, gamma):
        return (torch.clamp(depth, 0.0, 1.0).pow(gamma),)


class PanDAModelLoader:
    _model_cache = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "encoder": (["vitl", "vitb", "vits"], {"default": "vitl"}),
            },
        }

    RETURN_TYPES = ("PANDA_MODEL",)
    RETURN_NAMES = ("panda_model",)
    FUNCTION = "load_model"
    CATEGORY = "depth/PanDA"
    DESCRIPTION = (
        "Load the PanDA (Panoramic Depth Anything) model.\n"
        "Downloads weights on first use from HuggingFace.\n"
        "Available encoders: vits (Small), vitb (Base), vitl (Large)."
    )

    def load_model(self, encoder):
        if encoder in self._model_cache:
            return (self._model_cache[encoder],)

        models_dir = folder_paths.models_dir
        weight_path = download_panda_weights(models_dir, encoder)

        model = PanDAModel(encoder=encoder)
        model = load_panda_weights(model, weight_path)
        model.eval()

        self._model_cache[encoder] = model
        return (model,)


class PanDADepthEstimation:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "panda_model": ("PANDA_MODEL",),
                "image": ("IMAGE",),
                "depth_mapping": (["none", "log", "inverse"], {"default": "none"}),
                "depth_min": ("FLOAT", {"default": 0.1, "min": 0.001, "max": 10.0, "step": 0.01}),
                "depth_max": ("FLOAT", {"default": 100.0, "min": 1.0, "max": 1000.0, "step": 1.0}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("depth", "mask")
    FUNCTION = "estimate"
    CATEGORY = "depth/PanDA"
    DESCRIPTION = (
        "Run PanDA depth estimation on an equirectangular input image.\n"
        "Outputs: depth map and an all-ones mask (for compatibility with DAP nodes).\n\n"
        "depth_mapping controls how PanDA's sigmoid output is converted to depth:\n"
        "  none — raw sigmoid output (same as DAP/DA-2 handling)\n"
        "  log — exponential mapping for linearizing log-depth\n"
        "  inverse — disparity-to-depth mapping\n"
        "depth_min / depth_max set the depth range for log and inverse modes."
    )

    def estimate(self, panda_model, image, depth_mapping, depth_min, depth_max):
        device = mm.get_torch_device()
        panda_model.to(device)

        B, H, W, C = image.shape

        # ComfyUI [B,H,W,C] float [0,1] -> [B,C,H,W]
        img_tensor = image.permute(0, 3, 1, 2).to(device)

        # Resize to 518x1036 (PanDA's official 2:1 ERP size, multiple of 14)
        target_h, target_w = 518, 1036
        img_tensor = F.interpolate(
            img_tensor, size=(target_h, target_w),
            mode="bilinear", align_corners=False,
        )

        # Apply ImageNet normalization (DINOv2 backbone expects it)
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        img_tensor = (img_tensor - mean) / std

        depth_out = []
        mask_out = []

        pbar = comfy.utils.ProgressBar(B)

        with torch.no_grad():
            for i in range(B):
                frame = img_tensor[i : i + 1]
                outputs = panda_model(frame)

                pred_depth = outputs["pred_depth"]  # [1, 1, H_out, W_out]

                # Interpolate back to original resolution
                pred_depth = F.interpolate(
                    pred_depth, size=(H, W),
                    mode="bilinear", align_corners=False,
                )

                pred_depth = pred_depth[0, 0]  # [H, W]

                depth_clamped = torch.clamp(pred_depth, 0.0, 1.0)

                if depth_mapping == "log":
                    # Exponential mapping: linearizes log-depth space
                    log_min = math.log(depth_min)
                    log_max = math.log(depth_max)
                    depth_mapped = torch.exp(
                        log_min + depth_clamped * (log_max - log_min)
                    )
                elif depth_mapping == "inverse":
                    # Disparity-to-depth mapping
                    inv_max = 1.0 / depth_min
                    inv_min = 1.0 / depth_max
                    inv_depth = inv_max - depth_clamped * (inv_max - inv_min)
                    depth_mapped = 1.0 / torch.clamp(inv_depth, min=1e-6)
                else:
                    # "none" — raw sigmoid, same handling as DAP/DA-2
                    depth_mapped = depth_clamped

                # Normalize to [0, 1] by dividing by 98th percentile
                # (preserves proportionality — no min subtraction)
                p98 = torch.quantile(depth_mapped, 0.98)
                if p98 > 0:
                    depth_norm = torch.clamp(depth_mapped / p98, 0.0, 1.0)
                else:
                    depth_norm = torch.zeros_like(depth_mapped)

                # All-ones mask (PanDA has no validity mask)
                valid_mask = torch.ones_like(depth_norm)

                # To [H, W, 3] for ComfyUI
                depth_3ch = depth_norm.unsqueeze(-1).repeat(1, 1, 3)
                mask_3ch = valid_mask.unsqueeze(-1).repeat(1, 1, 3)

                depth_out.append(depth_3ch.cpu())
                mask_out.append(mask_3ch.cpu())

                pbar.update(1)

        # Offload model
        offload_device = mm.unet_offload_device()
        panda_model.to(offload_device)
        mm.soft_empty_cache()

        return (
            torch.stack(depth_out),
            torch.stack(mask_out),
        )


NODE_CLASS_MAPPINGS = {
    "DAPModelLoader": DAPModelLoader,
    "DAPDepthEstimation": DAPDepthEstimation,
    "DAPDepthVisualize": DAPDepthVisualize,
    "DAPPointCloudExport": DAPPointCloudExport,
    "DA2ModelLoader": DA2ModelLoader,
    "DA2DepthEstimation": DA2DepthEstimation,
    "DepthToNormals": DepthToNormals,
    "DepthGamma": DepthGamma,
    "PanDAModelLoader": PanDAModelLoader,
    "PanDADepthEstimation": PanDADepthEstimation,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DAPModelLoader": "DAP Model Loader",
    "DAPDepthEstimation": "DAP Depth Estimation",
    "DAPDepthVisualize": "DAP Depth Visualize",
    "DAPPointCloudExport": "DAP Point Cloud Export",
    "DA2ModelLoader": "DA-2 Model Loader",
    "DA2DepthEstimation": "DA-2 Depth Estimation",
    "DepthToNormals": "Depth to Normals (ERP)",
    "DepthGamma": "Depth Gamma",
    "PanDAModelLoader": "PanDA Model Loader",
    "PanDADepthEstimation": "PanDA Depth Estimation",
}
