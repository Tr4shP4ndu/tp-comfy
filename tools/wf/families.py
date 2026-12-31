"""Where every model file lives: ComfyUI's type folder, then a family subfolder.

    data/models/diffusion_models/flux/flux3-image-klein-bf16.safetensors
    data/models/text_encoders/flux/qwen3.5_9b_flux3_prompt_upsampler_bf16.safetensors
    data/models/vae/flux/flux2-vae.safetensors

ComfyUI lists files in subfolders as `flux/flux3-image-klein-bf16.safetensors`, so the dropdowns group by family
and the disk reads the same way. One rule set serves the builder (loader widgets and the models each node offers to
download), the deps.yaml check, and tools/wf/organize_models.py (which moves the files on the GPU box).

Rules, in order, first match wins:
- A file made for one model family goes with that family (the FLUX prompt writer is in text_encoders/flux/).
- A general model that several families share goes in a folder named after itself (Qwen3-VL 4B is the text encoder
  of FLUX 3 Klein and Krea 2: text_encoders/qwen3-vl/).
- Small single-purpose folders (background_removal, detection, geometry_estimation, clip_vision, depthpro2 …) stay
  flat: their folder name already says what is inside.
"""
import re

# ComfyUI type folders that get family subfolders
SUBFOLDER_TYPES = {"diffusion_models", "text_encoders", "vae", "loras", "checkpoints", "latent_upscale_models",
                   "model_patches", "embeddings"}

# Loader nodes whose model widgets read one of those folders
LOADERS = {"UNETLoader": "diffusion_models", "CLIPLoader": "text_encoders", "DualCLIPLoader": "text_encoders",
           "VAELoader": "vae", "LoraLoader": "loras", "LoraLoaderModelOnly": "loras", "LTXICLoRALoaderModelOnly": "loras",
           "CheckpointLoaderSimple": "checkpoints", "LatentUpscaleModelLoader": "latent_upscale_models",
           "ModelPatchLoader": "model_patches", "ConditioningLoader": "embeddings", "LTXVLoadConditioning": "embeddings"}
MODEL_FILE = re.compile(r"\.(safetensors|pt|pth|ckpt|gguf)$")

# (pattern on the file name, family): first match wins
RULES = [
    (r"ideogram", "ideogram"),               # before qwen3-vl: the Magic Prompt LoRA is named qwen3vl_8b_ideogram…
    (r"^flux|_flux3_|^ultratex_flux2", "flux"),  # FLUX 3 Klein, the FLUX 2 VAE, the FLUX prompt writer, UltraTex (on FLUX.2 Klein)
    (r"^t5xxl_|^clip_l\.|^ae\.safetensors$", "flux"),  # FLUX.1's T5-XXL, CLIP-L and VAE (2-edit/studio-light)
    (r"^krea", "krea"),
    (r"^pixal3d|^trellis_2", "trellis"),      # Pixal3D runs on TRELLIS.2 and its shape VAE (11-3d)
    (r"^direct3d", "direct3d"),
    (r"^moss", "moss"),
    (r"^ming", "ming"),
    (r"^anima|^qwen_3_06b", "anima"),         # Anima and its Qwen 3 0.6B text encoder
    (r"ltx", "ltx"),                          # LTX-2.5 and its IC-LoRAs, VAEs, upscaler, Gemma 4 encoder
    (r"minimax|^pika_h3", "minimax-h3"),     # MiniMax H3, its LoRAs (Pika H3 Flex, H3 Ripple)
    (r"(?i)^qwen[_-]image|qwen_image_2\.1_pe|^qwen_2\.5_vl", "qwen-image"),  # Qwen Image 2.1, Edit 2511, Layered
    (r"^qwen3vl_(4b|8b)_(bf16|int8|fp8|w4a8)", "qwen3-vl"),                  # shared text encoders
    (r"^qwen3\.5_9b_(bf16|int8)", "qwen3.5"),                                 # MOSS's encoder and the Qwen helper
    (r"seedvr2", "seedvr2"),
    (r"(?i)^kandinsky", "kandinsky"),
    (r"relayvsr", "relayvsr"),
    (r"(?i)^wan|scail|lightx2v|umt5|bernini", "wan"),                         # SCAIL-2, Bernini-R and their parts
    (r"marigold|^comfy_tatami", "marigold"),   # Marigold v2 and Comfy Tatami, trained from it
    (r"^sam3", "sam"),
    (r"sdpose|rt_detr", "sdpose"),            # SDPose and the RT-DETR person finder it uses
]


def family(name: str) -> str:
    for pattern, fam in RULES:
        if re.search(pattern, name):
            return fam
    raise KeyError(f"no model family for {name}: add a rule to tools/wf/families.py")


def place(name: str, directory: str) -> str:
    """The name ComfyUI shows for a model file in `directory`: `family/name` in the subfolder types, else as is."""
    if directory not in SUBFOLDER_TYPES or "/" in name:
        return name
    return f"{family(name)}/{name}"
