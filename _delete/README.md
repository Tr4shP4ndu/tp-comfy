# Parked for deletion

Kept for reference while we decide what is worth bringing back. Nothing here is installed or read by the tooling.

| File | What it was |
|---|---|
| `nodes.yaml` | The 60 custom nodes `make download-nodes` used to clone. Only LTXVideo, KJNodes and VideoHelperSuite were ever installed on the GPU machine. |
| `models.yaml` | ~60 general models: SD1.5/SDXL/FLUX checkpoints, ControlNet, upscalers, SUPIR, SAM2, YOLO, embeddings. |
| `Image Generation.json` | SDXL text-to-image + UltimateSDUpscale with an image picker. |
| `pyproject.toml` | ~130 Python packages installed into the venv. ComfyUI and each custom node install what they need, so none of these are required. |
| `What_Is_ComfyUI.md` | A generic intro to models, VAEs, samplers and prompts. |

To bring something back, make it a workflow folder: e.g. Image Generation becomes `workflows/image-gen/` with this `deps.yaml`:

```yaml
workflows: [Image Generation.json]
nodes:
  - https://github.com/ssitu/ComfyUI_UltimateSDUpscale
  - https://github.com/chrisgoringe/cg-image-picker
models:
  checkpoints:
    - url: https://huggingface.co/SG161222/RealVisXL_V4.0/resolve/main/RealVisXL_V4.0.safetensors
      name: RealVisXL_V4.0.safetensors
  upscale_models:
    - url: https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth
      name: 4x-UltraSharp.pth
```
