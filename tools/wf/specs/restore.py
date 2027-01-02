"""7-finish/restore-image: Kandinsky ImageSR 2.0 and SeedVR2 7B in one workflow, with a MODEL switch and both side by side."""
from blocks import body_step, combo, final_loaders, redraw_nodes, house_workflow, math_sockets, models_hood, seedvr2_loaders, upscale_step
from wf import G_RESULT, WORKFLOWS, hf

KAN = "kandinskylab/Kandinsky-ImageSR-2.0"
KAN_FILE = "kandinsky_imagesr_2.0_bf16.safetensors"
MODELS = ["Kandinsky (crisp, CREATIVITY dial)", "SeedVR2 (soft and natural)", "Both, side by side", "MiniMax redraw (repairs small faults)"]
WHAT = "A real photograph, sharp and natural: real materials with fine texture, clean well-formed details, natural light and colours."


def loaders(g, x, y):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", KAN_FILE), ("weight_dtype", "default")], what="loads Kandinsky ImageSR 2.0 (4B, bf16)",
                  models=[{"name": KAN_FILE, "url": f"https://huggingface.co/{KAN}/resolve/main/transformer/diffusion_pytorch_model.safetensors", "directory": "diffusion_models"}])
    vae = g.node("VAELoader", (x, y + 140), (440, 60), [("vae_name", "ae.safetensors")], what="loads the FLUX.1 VAE it works with",
                 models=hf("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", "vae"))
    out = [unet, vae, g.set_("KANDINSKY", unet, 0, (x + 470, y + 10)), g.set_("KANDINSKY_VAE", vae, 0, (x + 470, y + 150))]
    out += seedvr2_loaders(g, x + 760, y)
    return out + final_loaders(g, x, g.bottom(out) + 80)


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


def which_body(g, x, y, gets):
    out = []
    for i, (expr, name, what) in enumerate((("a == 1 or a == 2", "UPSCALE", "run SeedVR2?"), ("a == 1", "ONLY_SEEDVR2", "is the result SeedVR2's?"), ("a == 2", "BOTH", "show both?"), ("a == 3", "REDRAW", "is it MiniMax's redraw?"))):
        n = g.node("ComfyMathExpression", (x, y + i * 160), (360, 110), [("expression", expr)], what=what, sockets=math_sockets(1))
        g.link(gets["MODEL_INDEX"], 0, n, "values.a")
        out += [n, g.set_(name, n, 2, (x + 400, y + i * 160))]
    return out


def redraw_body(g, x, y, gets):
    nodes, img = redraw_nodes(g, x, y, (gets["IMAGE"], 0), (gets["WHAT_IT_SHOWS"], 0), (gets["REDRAW_CHANGE"], 0), (gets["REDRAW_DETAIL"], 0))
    return nodes + [g.set_("REDRAWN", img, 0, (x + 660, y + 700))]


def choose_body(g, x, y, gets):
    pick = g.node("ComfySwitchNode", (x, y), (380, 100), [("switch", False)], what="the result: SeedVR2's : Kandinsky's")
    other = g.node("ComfySwitchNode", (x, y + 150), (380, 100), [("switch", False)], what="Both? SeedVR2's : your original")
    g.link(gets["KANDINSKY_IMAGE"], 0, pick, "on_false")
    g.link(gets["FINAL_IMAGE"], 0, pick, "on_true")
    g.link(gets["ONLY_SEEDVR2"], 0, pick, "switch", "BOOLEAN")
    g.link(gets["IMAGE"], 0, other, "on_false")
    g.link(gets["FINAL_IMAGE"], 0, other, "on_true")
    g.link(gets["BOTH"], 0, other, "switch", "BOOLEAN")
    last = g.node("ComfySwitchNode", (x, y + 420), (380, 100), [("switch", False)], what="the result: MiniMax's redraw, or the one above")
    g.link(pick, 0, last, "on_false")
    g.link(gets["REDRAWN"], 0, last, "on_true")
    g.link(gets["REDRAW"], 0, last, "switch", "BOOLEAN")
    return [pick, other, last, g.set_("RESTORED", last, 0, (x, y + 300)), g.set_("OTHER", other, 0, (x, y + 350))]


def result(g, x, y, num):
    r, i, o = g.get("RESTORED", (x, 0)), g.get("IMAGE", (x, 50)), g.get("OTHER", (x, 100))
    save = g.node("SaveImage", (x + 270, 0), (900, 820), [("filename_prefix", "finish/restored")], what="THE RESULT, saved to output/finish/")
    before = g.node("ImageCompare", (x + 1220, 0), (900, 820), [], what="before / after (drag)")
    second = g.node("PreviewImage", (x + 270, 880), (900, 820), [], what="Both: SeedVR2's picture (otherwise your original)")
    versus = g.node("ImageCompare", (x + 1220, 880), (900, 820), [], what="Both: Kandinsky / SeedVR2 (drag)")
    g.link(r, 0, save, "images")
    g.link(i, 0, before, "image_a")
    g.link(r, 0, before, "image_b")
    g.link(o, 0, second, "images")
    g.link(r, 0, versus, "image_a")
    g.link(o, 0, versus, "image_b")
    out = [r, i, o, save, before, second, versus]
    g.group(f"{num} Result", out, G_RESULT)
    return out


def restore():
    rows = [("Your image", """**IMAGE**: any picture that is too small, soft or damaged: a result from **1-create** or **2-edit**, a frame of a clip, an old photo.

The example is the Dragon Hunter, made small, blurry and blocky on purpose, like a picture saved too many times.""", 560,
             [("IMAGE", "LoadImage", 460, [("image", "restore_hunter.jpg"), ("upload", "image")], "the picture to restore", [("IMAGE", 0)])]),
            ("Settings", """**MODEL**: *Kandinsky* is crisp: skin, hair and fabric get real texture. *SeedVR2* is softer and cleans more away: good for gritty AI pictures. *Both* runs the two, with a slider between them. *MiniMax redraw* is for an AI picture with **melted or lumpy little things**: it redraws them properly, always at 16 megapixels.

**SIZE**: **1** = same size, only cleaner. **2** = twice the width and height. **4** is the most.

**CREATIVITY** (only Kandinsky, 0 to 8): how much new detail it may invent. Lower it for faces, text and logos.

**REDRAW CHANGE**, **REDRAW DETAIL** and **WHAT IT SHOWS** (only MiniMax): how far it may go (0.45 keeps the picture; lower for a real face), how crisp (0.5 is natural, 1 over-sharp) and a line about the picture: naming what's in it helps a lot.""", 880,
             [("MODEL", "CustomCombo", 110, combo(MODELS), "crisp, soft, or both", [("MODEL_NAME", 0), ("MODEL_INDEX", 1)]),
              ("SIZE", "PrimitiveFloat", 90, [("value", 2.0)], "1 = same size, up to 4", [("UPSCALE_BY", 0)]),
              ("CREATIVITY", "PrimitiveFloat", 90, [("value", 4.0)], "0 = careful, 8 = inventive", None),
              ("REDRAW_CHANGE", "PrimitiveFloat", 90, [("value", 0.45)], "MiniMax: how far it may go", None),
              ("REDRAW_DETAIL", "PrimitiveFloat", 90, [("value", 0.5)], "MiniMax: 0.3 soft, 0.5 natural, 1 hard", None),
              ("WHAT_IT_SHOWS", "PrimitiveStringMultiline", 160, [("value", WHAT)], "MiniMax: what is in the picture", None)])]
    return house_workflow(
        rows, models_hood(loaders),
        [body_step("Which model?", "MODEL becomes three yes / no answers, so only the model you chose is loaded and run.", ("MODEL_INDEX",), which_body, w=650),
         body_step("Kandinsky ImageSR 2.0", """**Kandinsky ImageSR 2.0** enlarges the picture, cuts it into overlapping 1024 px tiles, redraws the detail of each in **one step**, and blends them back together. No prompt and no randomness: the same settings always give the same picture.""",
                   ("IMAGE", "UPSCALE_BY", "CREATIVITY", "KANDINSKY", "KANDINSKY_VAE"), kandinsky_body),
         lambda g, x, y, n: upscale_step(g, x, y, title=f"{n} SeedVR2 7B", intro="""**SeedVR2 7B** looks at your picture and redraws it in **one step**, keeping faces, composition and colours, and repairing gritty edges, smeared skin and soft fabric. Only runs with MODEL on *SeedVR2* or *Both*."""),
         body_step("MiniMax H3 redraw", "Only runs with its MODEL. **MiniMax H3 Image** redraws your picture at **16 megapixels**: small things that were melted or soft come back as real ones. It is the same step that makes the *Final* in **1-create/cinematic**.",
                   ("IMAGE", "WHAT_IT_SHOWS", "REDRAW_CHANGE", "REDRAW_DETAIL"), redraw_body, w=1020),
         body_step("Choose the result", "The picture of the MODEL you chose goes on. With *Both*, Kandinsky's is the result and SeedVR2's is shown beside it.",
                   ("KANDINSKY_IMAGE", "FINAL_IMAGE", "IMAGE", "ONLY_SEEDVR2", "BOTH", "REDRAWN", "REDRAW"), choose_body, w=670),
         result],
        """# Restore an image · pick your model

Make a picture **bigger, sharper and cleaner** without changing what's in it. Two models sharpen it in one step each; see **both side by side**. A third, MiniMax, **redraws** small faults.

## Read it left to right
1. **CONTROL PANEL**: IMAGE, MODEL, SIZE, CREATIVITY.
2. **① Which model? → ② Kandinsky → ③ SeedVR2 → ④ MiniMax redraw → ⑤ Choose → ⑥ Result** (`output/finish/`), with before / after sliders.

## Which one?
We know what the example looked like before it was damaged, so we could check. Both bring the eye, the frost and the hair back. **Kandinsky** came a little closer to the real picture, pores included; **SeedVR2** made the skin smoother. On a gritty AI picture it's the other way round: SeedVR2 **cleans the grit away**, Kandinsky sharpens it.""",
        next_note="""## Next →

- **Video**: **7-finish/upscale-video**. Frame by frame, these would flicker.
- **The lens and film look**: **7-finish/lens-film-finish (image)**.
- **HDR / ACES for grading**: **7-finish/hdr-aces**.""",
        built="""## How this was built

ComfyUI's templates **Kandinsky ImageSR 2.0 Upscale** and **Image Upscale: SeedVR2**, each on the full model instead of int8. Changed: the sides are rounded to 16 px for Kandinsky (without it, odd-sized pictures got a dark edge).

**Time** (RTX 3090, 960 × 544 at SIZE 2): about 10 seconds each.

**Try this**: MODEL *Both*, and drag the slider over the eye; CREATIVITY 1, 4 and 8.""",
        license_="Kandinsky ImageSR 2.0: MIT. FLUX.1 VAE, SeedVR2: Apache 2.0. MiniMax H3: MiniMax Community License (free under 1M USD a year).")


def build():
    return [(WORKFLOWS / "7-finish/restore-image/Restore an image (pick your model).json", restore())]
