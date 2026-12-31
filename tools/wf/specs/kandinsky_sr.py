"""7-finish/restore-image, second file: Kandinsky ImageSR 2.0 (4B, bf16), one step, no prompt, with SeedVR2 beside it to compare.
After ComfyUI's template utility_kandinsky_imagesr_2_0_upscale_image."""
from blocks import body_step, house_workflow, models_hood, seedvr2_loaders, upscale_step
from wf import G_RESULT, WORKFLOWS, hf

KAN = "kandinskylab/Kandinsky-ImageSR-2.0"
KAN_FILE = "kandinsky_imagesr_2.0_bf16.safetensors"


def loaders(g, x, y):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", KAN_FILE), ("weight_dtype", "default")], what="loads Kandinsky ImageSR 2.0 (4B, bf16)",
                  models=[{"name": KAN_FILE, "url": f"https://huggingface.co/{KAN}/resolve/main/transformer/diffusion_pytorch_model.safetensors", "directory": "diffusion_models"}])
    vae = g.node("VAELoader", (x, y + 140), (440, 60), [("vae_name", "ae.safetensors")], what="loads the FLUX.1 VAE it works with",
                 models=hf("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", "vae"))
    out = [unet, vae, g.set_("KANDINSKY", unet, 0, (x + 470, y + 10)), g.set_("KANDINSKY_VAE", vae, 0, (x + 470, y + 150))]
    return out + seedvr2_loaders(g, x + 760, y)


def kandinsky_body(g, x, y, gets):
    big = g.node("ImageScaleBy", (x, y), (360, 100), [("upscale_method", "bicubic"), ("scale_by", 2.0)], what="enlarges by SIZE")
    fit = g.node("ResizeImageMaskNode", (x, y + 580), (360, 130), [("resize_type", "stretch to multiple"), ("resize_type.multiple", 16), ("scale_method", "lanczos")],
                 what="sides divisible by 16, or the last rows go dark")
    size = g.node("GetImageSize", (x, y + 150), (360, 100), [], what="the final size")
    split = g.node("SplitImageToTileList", (x, y + 300), (360, 130), [("tile_width", 1024), ("tile_height", 1024), ("overlap", 256)], what="cuts it into overlapping tiles")
    enc = g.node("VAEEncode", (x, y + 480), (360, 50), [], what="pixels → latent, tile by tile")
    cond = g.node("ConditioningEmpty", (x + 410, y), (360, 40), [], what="no prompt: it only looks at the picture")
    guide = g.node("BasicGuider", (x + 410, y + 90), (360, 60), [], what="Kandinsky, unguided")
    noise = g.node("DisableNoise", (x + 410, y + 200), (360, 40), [], what="no randomness")
    sel = g.node("KSamplerSelect", (x + 410, y + 290), (360, 60), [("sampler_name", "euler")], what="euler")
    sig = g.node("KandinskyImageSRScheduler", (x + 410, y + 400), (360, 90), [("scale", 2.0), ("creativity", 4.0)], what="how far it may go: SIZE and CREATIVITY")
    run = g.node("SamplerCustomAdvanced", (x + 820, y), (360, 120), [], what="one step per tile")
    dec = g.node("VAEDecode", (x + 820, y + 170), (360, 50), [], what="latent → pixels")
    merge = g.node("ImageMergeTileList", (x + 820, y + 270), (360, 150), [("final_width", 1024), ("final_height", 1024), ("overlap", 256)],
                   what="blends the tiles back together")
    col = g.node("ColorTransfer", (x + 820, y + 470), (360, 130), [("method", "wavelet"), ("source_stats", "per_frame"), ("strength", 1.0)], what="keeps the original colours")
    for a, i, b, n, *t in ((gets["IMAGE"], 0, big, "image"), (gets["UPSCALE_BY"], 0, big, "scale_by", "FLOAT"), (big, 0, fit, "input"), (fit, 0, size, "image"), (fit, 0, split, "image"),
                           (split, 0, enc, "pixels"), (gets["KANDINSKY_VAE"], 0, enc, "vae"), (gets["KANDINSKY"], 0, guide, "model"), (cond, 0, guide, "conditioning"),
                           (gets["UPSCALE_BY"], 0, sig, "scale", "FLOAT"), (gets["CREATIVITY"], 0, sig, "creativity", "FLOAT"),
                           (noise, 0, run, "noise"), (guide, 0, run, "guider"), (sel, 0, run, "sampler"), (sig, 0, run, "sigmas"), (enc, 0, run, "latent_image"),
                           (run, 0, dec, "samples"), (gets["KANDINSKY_VAE"], 0, dec, "vae"), (dec, 0, merge, "image_list"), (size, 0, merge, "final_width", "INT"),
                           (size, 1, merge, "final_height", "INT"), (merge, 0, col, "image_target"), (gets["IMAGE"], 0, col, "image_ref")):
        g.link(a, i, b, n, *t)
    return [big, fit, size, split, enc, cond, guide, noise, sel, sig, run, dec, merge, col, g.set_("KANDINSKY_IMAGE", col, 0, (x + 820, y + 650))]


def result(g, x, y, num):
    k, i, s = g.get("KANDINSKY_IMAGE", (x, 0)), g.get("IMAGE", (x, 50)), g.get("FINAL_IMAGE", (x, 100))
    save = g.node("SaveImage", (x + 270, 0), (900, 820), [("filename_prefix", "finish/kandinsky")], what="Kandinsky's picture, saved to output/finish/")
    before = g.node("ImageCompare", (x + 1220, 0), (900, 820), [], what="before / after (drag)")
    s2 = g.node("PreviewImage", (x + 270, 880), (900, 820), [], what="COMPARE on: SeedVR2's picture (off: your original)")
    versus = g.node("ImageCompare", (x + 1220, 880), (900, 820), [], what="Kandinsky / SeedVR2 (drag)")
    g.link(k, 0, save, "images")
    g.link(i, 0, before, "image_a")
    g.link(k, 0, before, "image_b")
    g.link(s, 0, s2, "images")
    g.link(k, 0, versus, "image_a")
    g.link(s, 0, versus, "image_b")
    out = [k, i, s, save, before, s2, versus]
    g.group(f"{num} Result", out, G_RESULT)
    return out


def restore_kandinsky():
    rows = [("Your image", """**IMAGE**: any picture: a result from **1-create**, **2-edit**, **9-shots**, a frame of a clip, an old photo. The example is Ada in the lantern alley, from our sample film *The Cartographer*.""", 560,
             [("IMAGE", "LoadImage", 460, [("image", "finish_image.jpg"), ("upload", "image")], "the picture to restore", [("IMAGE", 0)])]),
            ("Settings", """**SIZE**: **1** = same size, only cleaner. **2** = twice the width and height. **4** is the most.

**CREATIVITY** (0 to 8): how much new detail it may invent. **4** is the model's own default. **Lower it for faces, text and logos.**

**COMPARE**: on = SeedVR2 restores the same picture too, with a slider between them. About 17 GB more to load.""", 520,
             [("SIZE", "PrimitiveFloat", 90, [("value", 2.0)], "1 = same size, up to 4", [("UPSCALE_BY", 0)]),
              ("CREATIVITY", "PrimitiveFloat", 90, [("value", 4.0)], "0 = careful, 8 = inventive", None),
              ("COMPARE", "PrimitiveBoolean", 70, [("value", False)], "on = SeedVR2 as well", [("UPSCALE", 0)])])]
    return house_workflow(
        rows, models_hood(loaders),
        [body_step("Restore detail (Kandinsky ImageSR 2.0)", """**Kandinsky ImageSR 2.0** enlarges the picture, cuts it into overlapping 1024 px tiles, redraws the detail of each in **one step**, and blends them back together. No prompt and no randomness: the same settings always give the same picture.""",
                   ("IMAGE", "UPSCALE_BY", "CREATIVITY", "KANDINSKY", "KANDINSKY_VAE"), kandinsky_body),
         lambda g, x, y, n: upscale_step(g, x, y, title=f"{n} The other one: SeedVR2 7B (COMPARE on)", intro="""Only runs with **COMPARE** on. The same chain as **Restore an image (SeedVR2)**, on the same picture at the same SIZE. Off, your original passes through and SeedVR2 never loads."""),
         result],
        """# Restore an image · Kandinsky ImageSR 2.0

Make a picture **bigger and sharper**, and decide **how much it may invent**. That dial, **CREATIVITY**, is what SeedVR2 doesn't have.

## Read it left to right
1. **CONTROL PANEL**: IMAGE, SIZE, CREATIVITY, COMPARE.
2. **① Kandinsky** → **② SeedVR2** (COMPARE on) → **③ Result** (`output/finish/`).

**Time** (RTX 3090, a 1376 × 768 picture): **3 s** at SIZE 1, **9 s** at 2, **37 s** at 4. COMPARE adds about 15 s.

## Which one?
From one picture, the example, at SIZE 2:
- **Kandinsky**: crisper. Hair, stitching, leather and lanterns get real detail, but it also **keeps the grit** that was there. At CREATIVITY 8 the face looks over-sharpened.
- **SeedVR2**: softer and more natural. It **cleans the grit away**. Better for faces and AI artefacts.

Your picture may differ: that's what COMPARE is for.""",
        next_note="""## Next →

- **SeedVR2 on its own**: **Restore an image (SeedVR2)**, in this folder.
- **Video**: **7-finish/upscale-video**. This model does stills only: frame by frame it would flicker.
- **The lens and film look**: **7-finish/lens-film-finish (image)**.""",
        built="""## How this was built

ComfyUI's template **Kandinsky ImageSR 2.0 Upscale**, with the same tiles, sampler and colour matching. Changed: the sides are rounded to 16 px (without it, odd-sized pictures got a dark edge), the **full bf16 model** instead of int8, and SeedVR2 beside it.

**Try this**: CREATIVITY 1, 4 and 8 on the same face.""",
        license_="Kandinsky ImageSR 2.0: MIT. FLUX.1 VAE, SeedVR2: Apache 2.0.")


def build():
    return [(WORKFLOWS / "7-finish/restore-image/Restore an image (Kandinsky ImageSR).json", restore_kandinsky())]
