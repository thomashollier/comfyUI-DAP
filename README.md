# ComfyUI-DAP

ComfyUI nodes for panoramic depth estimation using [DAP (Depth Any Panoramas)](https://github.com/Insta360-Research-Team/DAP), [DA-2 (Depth Anything in Any Direction)](https://github.com/EnVision-Research/DA-2), and [PanDA (Panoramic Depth Anything)](https://github.com/caozidong/PanDA).

All three models take equirectangular panorama images as input and produce depth maps. The nodes share common visualization and export utilities.

## Nodes

| Node | Category | Description |
|------|----------|-------------|
| **DAP Model Loader** | depth/DAP | Load the DAP model (vitl/vitb/vits encoder). Downloads ~1.46 GB on first use. |
| **DAP Depth Estimation** | depth/DAP | Run DAP depth estimation. Outputs depth, validity mask, and masked depth. |
| **DA-2 Model Loader** | depth/DA2 | Load the DA-2 SphereViT model. Downloads ~1.38 GB on first use from HuggingFace. |
| **DA-2 Depth Estimation** | depth/DA2 | Run DA-2 depth estimation. Outputs depth and an all-ones mask. |
| **PanDA Model Loader** | depth/PanDA | Load the PanDA model (vitl/vitb/vits encoder). Downloads weights on first use. |
| **PanDA Depth Estimation** | depth/PanDA | Run PanDA depth estimation. Outputs depth and an all-ones mask. |
| **DAP Depth Visualize** | depth/DAP | Colorize a depth map using matplotlib colormaps (Spectral, turbo, etc.). |
| **DAP Point Cloud Export** | depth/DAP | Export equirectangular depth to a colored .ply point cloud. |
| **Depth to Normals (ERP)** | depth/DAP | Compute surface normals from equirectangular depth. Works with all three models. |

## Installation

Clone this repository into your ComfyUI `custom_nodes` directory. The `--recursive` flag is **required** — the DAP, DA-2, and PanDA model architectures live in git submodules (`dap/`, `da2_repo/`, and `panda_repo/`) and the nodes will fail to load without them.

```bash
cd ComfyUI/custom_nodes
git clone --recursive https://github.com/thomashollier/comfyUI-DAP.git
```

If you already cloned without `--recursive`, initialize the submodules manually:

```bash
cd comfyUI-DAP
git submodule update --init --recursive
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Restart ComfyUI. Model weights are downloaded automatically on first use — DAP weights go to ComfyUI's `models/dap/` directory, PanDA weights go to `models/panda/`, and DA-2 weights are cached by HuggingFace Hub.

## Example Workflows

Example workflow JSON files are included in the `examples/` directory. Drag and drop them into ComfyUI to load:

- **`examples/DAP.json`** — DAP depth estimation with colorized visualization, normals, and point cloud export
- **`examples/DA-2.json`** — DA-2 depth estimation with colorized visualization, normals, and point cloud export
- **`examples/PanDA.json`** — PanDA depth estimation with colorized visualization, normals, and point cloud export

## Requirements

- ComfyUI
- PyTorch >= 2.0.0
- See `requirements.txt` for full list

## Credits

- [DAP (Depth Any Panoramas)](https://github.com/Insta360-Research-Team/DAP) by Insta360 Research
- [DA-2 (Depth Anything in Any Direction)](https://github.com/EnVision-Research/DA-2) by EnVision Research
- [PanDA (Panoramic Depth Anything)](https://github.com/caozidong/PanDA) by Zidong Cao et al.
