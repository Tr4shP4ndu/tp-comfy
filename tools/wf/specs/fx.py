"""VFX elements and effects, in the house layout:

- 6-mattes/elements · Elements - stills with alpha (Qwen Image 2.1 Turbo): fire, smoke, sparks… as transparent PNGs.
- 6-mattes/elements · Elements - moving on black (FLUX 3 + LTX-2.5): a stock-style element clip on black, with sound, plus
  a PNG sequence keyed by brightness.
- 6-mattes/elements · Comp an element onto your shot: screen (fire, sparks) or over (smoke), placed and scaled, with glow.
- 2-edit/add-fx · Add an effect by edit (Qwen Image 2.1 Turbo): fire, smoke, rain… added into a picture, lit by the scene.
"""
import json

from blocks import (FLUX3_STEPS, FLUX3_SAMPLER, G_FLOW, MATH1, combo, defaults, flow_note, flux3_loaders, house_workflow, lookup,
                    luma_key, math_sockets, qwen21_loaders, str_sockets)
from wf import G_HOOD, G_RESULT, WORKFLOWS, hf

DIR = WORKFLOWS / "6-mattes/elements"
LTX = "Lightricks/LTX-2.5"
QWEN_LICENSE = "Qwen Research License (Qwen Image 2.1: research and non-commercial use)"
LTX_LICENSE = "LTX-2.x Community License (free commercial use under $10M yearly revenue)"
FLUX3_LICENSE = "FLUX.3 [klein] license (Black Forest Labs; check the model card before commercial use)"

# name, what it looks like (still), how it moves (clip)
ELEMENTS = [
    ("Fire", "a tall roaring fire, only the licking tongues of orange and yellow flame rising from the bottom of the frame, no logs, no ground",
     "the flames burn and flicker, tongues of fire roll upward and curl, embers drift up and fade. Sound of crackling fire."),
    ("Smoke plume", "a thick billowing plume of dark grey smoke rising and curling, soft wispy edges",
     "the smoke billows and rises slowly, curling and spreading as it climbs. Soft rumbling wind."),
    ("Explosion", "a fiery explosion: a rolling orange fireball wrapped in thick black smoke, flying debris",
     "the explosion erupts, the fireball expands and rolls upward, then turns into rising black smoke. Sound of a deep explosion."),
    ("Sparks", "a burst of bright orange sparks flying outward in streaks, a few glowing fragments",
     "the sparks shower outward and fall in arcs, bouncing and fading. Sound of crackling sparks."),
    ("Embers", "dozens of small glowing orange embers and flecks of ash floating in the air",
     "the embers drift slowly upward, swirling and flickering out one by one. Soft crackle."),
    ("Dust burst", "a burst of sandy dust and small debris kicked up from the ground, soft billowing edges",
     "the dust bursts outward and upward, then hangs and drifts away. Sound of a dull thump and wind."),
    ("Water splash", "a crown splash of clear water with flying droplets, sharp highlights",
     "the water splashes up in a crown and falls back in droplets. Sound of a splash."),
    ("Steam", "soft white steam rising in thin wisps",
     "the steam rises and curls gently, thinning out as it climbs. Soft hiss."),
    ("Magic energy", "swirling blue magical energy with glowing particles and thin arcs of light",
     "the energy swirls and pulses, particles orbit and sparkle. Sound of a humming magical whoosh."),
    ("Lightning", "a branching bolt of bright blue-white lightning with a soft glow",
     "the lightning strikes and flickers in a few quick flashes, branches appearing and vanishing. Sound of a thunder crack."),
    ("Muzzle flash", "a bright gunfire muzzle flash, a star-shaped burst of flame with a little smoke",
     "a single bright flash bursts and vanishes in a few frames, leaving a wisp of smoke. Sound of a gunshot."),
]
ELEMENT_NAMES = [n for n, _, _ in ELEMENTS]
ELEMENT_LIBRARY = "\n".join([f"ELEMENT · {n}:: {s[0].upper() + s[1:]}" for n, s, _ in ELEMENTS] + [f"MOTION · {n}:: {m}" for n, _, m in ELEMENTS])

ELEMENT_NOTE = """**ELEMENT**: what to make. Fire, smoke plume, explosion, sparks, embers, dust burst, water splash, steam, magic energy, lightning, muzzle flash.

**DETAILS**: anything to add or change, in your own words: *small campfire, blue flames, seen from below, very thin smoke*. Leave it empty for the standard element.

Your own element: add `ELEMENT · Name:: what it looks like` (and `MOTION · Name:: how it moves` for clips) to **ELEMENT LIBRARY** (bottom row), then type the Name into ELEMENT's empty option."""


def element_rows(default=0):
    return [("The element", ELEMENT_NOTE, 520,
             [("ELEMENT", "CustomCombo", 110, combo(ELEMENT_NAMES, default), "what to make", None),
              ("DETAILS", "PrimitiveStringMultiline", 200, [("value", "")], "your own details (optional)", None)])]


def library_hood(g, x, y, loaders, title="ELEMENT LIBRARY: one line per element, ELEMENT · Name:: looks, MOTION · Name:: moves",
                 text=ELEMENT_LIBRARY, key="ELEMENT_LIBRARY"):
    models = loaders(g, x, y)
    g.group("Models · loaded once, nothing to change", models, G_HOOD)
    tx = g.right(models) + 260
    lib = g.node("PrimitiveStringMultiline", (tx, y), (760, 560), [("value", text)], what=title)
    texts = [lib, g.set_(key, lib, 0, (tx + 790, y + 10))]
    g.group("The library (edit to add your own)", texts, G_HOOD)
    return models + texts


# ============================================================================
# Elements - stills with alpha (Qwen Image 2.1 Turbo)
# ============================================================================

RGBA_WRAP = ("This is an RGBA format image with transparency. {a}. {b} An isolated photoreal VFX stock element, sharp detail, "
             "nothing else in the image. The image has an alpha channel and a transparent background.")


def element_prompt_step(g, x, y, num, wrap=RGBA_WRAP, sets="FINAL_PROMPT", title="Write the prompt"):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("ELEMENT", "DETAILS", "ELEMENT_LIBRARY"))}
    nodes, words = lookup(g, x + 270, y0, "ELEMENT", gets["ELEMENT"], gets["ELEMENT_LIBRARY"], "what it looks like")
    fmt = g.node("StringFormat", (x + 270, y0 + 280), (710, 170), [("f_string", wrap)], what="the full prompt", sockets=str_sockets(2))
    shown = g.node("PreviewAny", (x + 1010, y0), (380, 380), [], what="the prompt the model gets")
    g.link(words, 0, fmt, "values.a")
    g.link(gets["DETAILS"], 0, fmt, "values.b")
    g.link(fmt, 0, shown, "source")
    note = flow_note(g, x, y, 1390, """*Format Text* + *Regex Extract* find the **ELEMENT**'s line in **ELEMENT LIBRARY**; a second *Format Text* adds your **DETAILS** and wraps it in Qwen Image 2.1's **transparency sentence** (*This is an RGBA format image with transparency … transparent background*): that's what tells the model to make an alpha channel.""")
    members = [note, *gets.values(), *nodes, fmt, shown, g.set_(sets, fmt, 0, (x + 1010, y0 + 420))]
    g.group(f"{num} {title}", members, G_FLOW)
    return members


def qwen_t2i_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
            enumerate(("FINAL_PROMPT", "QWEN_MODEL", "QWEN_CLIP", "QWEN_VAE", "WIDTH", "HEIGHT", "VARIATIONS", "SEED"))}
    bx, cx = x + 270, x + 690
    enc = g.node("TextEncodeQwenImage21", (bx, y0), (380, 220), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                 what="reads the prompt", sockets=[{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                                                    {"name": "vae", "type": "VAE", "shape": 7}])
    latent = g.node("EmptyLatentImage", (bx, y0 + 260), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 4)],
                    what="VARIATIONS blank canvases")
    ks = g.node("KSampler", (cx, y0), (380, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", 8), ("cfg", 1.0),
                                                     ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], what="draws them in 8 steps")
    dec = g.node("VAEDecode", (cx, y0 + 340), (380, 60), [], what="latent → pixels with alpha")
    g.link(gets["QWEN_CLIP"], 0, enc, "clip")
    g.link(gets["FINAL_PROMPT"], 0, enc, "prompt", "STRING")
    g.link(gets["WIDTH"], 0, latent, "width", "INT")
    g.link(gets["HEIGHT"], 0, latent, "height", "INT")
    g.link(gets["VARIATIONS"], 0, latent, "batch_size", "INT")
    g.link(gets["QWEN_MODEL"], 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(enc, 1, ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["QWEN_VAE"], 0, dec, "vae")
    note = flow_note(g, x, y, 1070, """**Qwen Image 2.1 Turbo** in 8 steps. Its VAE decodes **four channels** (red, green, blue and **alpha**), so the element comes out already cut out: soft smoke edges and see-through flames included. *Empty Latent Image* makes **VARIATIONS** of them at once.""")
    members = [note, *gets.values(), enc, latent, ks, dec, g.set_("IMAGE", dec, 0, (cx, y0 + 440))]
    g.group(f"{num} Make the elements", members, G_FLOW)
    return members


def png_result_step(g, x, y, num, prefix, src="IMAGE"):
    gi = g.get(src, (x, y))
    save = g.node("SaveImageAdvanced", (x + 270, y), (1000, 900),
                  [("filename_prefix", prefix), ("format", "png"), ("format.bit_depth", "8-bit"), ("format.input_color_space", "sRGB")],
                  what=f"saved as transparent PNGs to output/{prefix.rsplit('/', 1)[0]}/")
    g.link(gi, 0, save, "images")
    g.group(f"{num} Result", [gi, save], G_RESULT)
    return [gi, save]


def elements_stills():
    rows = element_rows() + [
        ("How many, what shape", """**VARIATIONS**: how many different versions per run (4 by default). Pick the best, or use them all for variety in a comp.

**IMAGE SIZE**: **2:3** suits flames and smoke (tall); **16:9** for explosions and dust bursts; **1:1** for sparks. Qwen Image 2.1 goes up to 4 MP; **1.0** is quick.

**SEED**: randomize for a new set, fixed to keep it.""", 520,
         [("VARIATIONS", "PrimitiveInt", 90, [("value", 4), ("control_after_generate", "fixed")], "how many versions", None),
          ("IMAGE_SIZE", "ResolutionSelector", 170, [("aspect_ratio", "2:3 (Portrait Photo)"), ("megapixels", 1.0), ("multiple", 32)],
           "shape and megapixels", [("WIDTH", 0), ("HEIGHT", 1)]),
          ("SEED", "PrimitiveInt", 100, [("value", 42), ("control_after_generate", "randomize")], "same number = same set", None)])]
    return house_workflow(
        rows,
        lambda g, y: library_hood(g, 0, y, lambda g_, x_, y_: qwen21_loaders(g_, x_, y_, why="the elements")),
        [element_prompt_step, qwen_t2i_step, lambda g, x, y, n: png_result_step(g, x, y, n, "elements/still")],
        """# Elements · stills with alpha · Qwen Image 2.1

**VFX stock elements** as transparent PNGs: fire, smoke, explosions, sparks, embers, dust, splashes, steam, magic, lightning, muzzle flashes. Drop them into Photoshop, After Effects, Nuke or Resolve: they're already cut out, with soft edges.

**Qwen Image 2.1** makes images with a real **alpha channel** (transparency), so there's no keying.

## Read it left to right
1. **CONTROL PANEL**: ELEMENT, DETAILS, VARIATIONS, size.
2. **① Write the prompt** → **② Make the elements** (8 steps) → **③ Result** (`output/elements/`, PNG).

About **10 seconds** for four on the RTX 3090.""",
        next_note="""## Next →

- **Moving elements** (a clip): *Elements - moving on black* in this folder.
- **Put one into a shot**: *Comp an element onto your shot* (for clips), or any image editor (for stills).
- **Fire or smoke drawn into a picture, lit by it**: **2-edit/add-fx**.""",
        built="""## How this was built

ComfyUI's template **Qwen Image 2.1 Turbo: Text to Image** (8 steps, CFG 1), unpacked, with its note's recipe for transparent images: the prompt wrapped in *This is an RGBA format image with transparency … The image has an alpha channel and a transparent background*, saved as PNG with *Save Image (Advanced)*.

**Try this**: DETAILS *blue gas flames*; ELEMENT Smoke plume at 16:9; VARIATIONS 8.""",
        license_=QWEN_LICENSE + ".")


# ============================================================================
# Elements - moving on black (FLUX 3 + LTX-2.5)
# ============================================================================

STILL_WRAP = ("VFX stock element: {a}. {b} Isolated on a pure black background, nothing else in the frame, shot on a high-speed cinema "
              "camera, locked-off.")
MOTION_WRAP = ("A VFX stock element on a pure black background: {a} {b} The background stays completely black. Locked-off static camera, "
               "no camera movement.")


def moving_prompt_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("ELEMENT", "DETAILS", "ELEMENT_LIBRARY"))}
    n1, looks = lookup(g, x + 270, y0, "ELEMENT", gets["ELEMENT"], gets["ELEMENT_LIBRARY"], "what it looks like")
    n2, moves = lookup(g, x + 270, y0 + 280, "MOTION", gets["ELEMENT"], gets["ELEMENT_LIBRARY"], "how it moves")
    still = g.node("StringFormat", (x + 270, y0 + 560), (710, 170), [("f_string", STILL_WRAP)], what="the still's prompt (FLUX 3)", sockets=str_sockets(2))
    motion = g.node("StringFormat", (x + 270, y0 + 770), (710, 170), [("f_string", MOTION_WRAP)], what="the motion prompt (LTX-2.5)",
                    sockets=str_sockets(2))
    g.link(looks, 0, still, "values.a")
    g.link(gets["DETAILS"], 0, still, "values.b")
    g.link(moves, 0, motion, "values.a")
    g.link(gets["DETAILS"], 0, motion, "values.b")
    note = flow_note(g, x, y, 1010, """Two prompts from the **ELEMENT**'s two lines in **ELEMENT LIBRARY**: what it **looks like** (for the still) and how it **moves** (and sounds, for the clip). Both say **pure black background** and **locked-off camera**: that's how real stock elements are shot, so they can be screened over any plate.""")
    members = [note, *gets.values(), *n1, *n2, still, motion, g.set_("STILL_PROMPT", still, 0, (x + 270, y0 + 980)),
               g.set_("MOTION_PROMPT", motion, 0, (x + 520, y0 + 980))]
    g.group(f"{num} Write the prompts", members, G_FLOW)
    return members


def black_still_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("STILL_PROMPT", "MODEL", "CLIP", "VAE", "SEED"))}
    bx, cx = x + 270, x + 690
    enc = g.node("CLIPTextEncode", (bx, y0), (380, 160), [("text", "")], what="reads the prompt")
    zero = g.node("ConditioningZeroOut", (bx, y0 + 200), (380, 60), [], what="empty negative prompt")
    latent = g.node("EmptyFlux2LatentImage", (bx, y0 + 300), (380, 130), [("width", 1280), ("height", 720), ("batch_size", 1)], what="a 16:9 canvas")
    ks = g.node("KSampler", (cx, y0), (380, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", FLUX3_STEPS), ("cfg", 1.0),
                                                     ("sampler_name", FLUX3_SAMPLER), ("scheduler", "simple"), ("denoise", 1.0)], what="draws it")
    dec = g.node("VAEDecode", (cx, y0 + 340), (380, 60), [], what="latent → pixels")
    show = g.node("PreviewImage", (cx, y0 + 450), (380, 300), [], what="the first frame")
    g.link(gets["CLIP"], 0, enc, "clip")
    g.link(gets["STILL_PROMPT"], 0, enc, "text", "STRING")
    g.link(enc, 0, zero, "conditioning")
    g.link(gets["MODEL"], 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(zero, 0, ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["VAE"], 0, dec, "vae")
    g.link(dec, 0, show, "images")
    note = flow_note(g, x, y, 1070, f"""**FLUX 3 Klein** draws the element on black ({FLUX3_STEPS} steps, about 5 s): the first frame of the clip. FLUX 3 is better than a video model at the *look* of fire and smoke; LTX-2.5 then only has to make it move.""")
    members = [note, *gets.values(), enc, zero, latent, ks, dec, show, g.set_("STILL", dec, 0, (cx, y0 + 790))]
    g.group(f"{num} The element on black (FLUX 3)", members, G_FLOW)
    return members


def ltx_loaders(g, x, y):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads LTX-2.5, the video model", models=hf(LTX, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"))
    clip = g.node("CLIPLoader", (x, y + 140), (440, 110), [("clip_name", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"), ("type", "ltxv"), ("device", "default")],
                  what="loads its text model (Gemma 4 12B)", models=hf(LTX, "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x, y + 300), (440, 60), [("vae_name", "ltx-2.5-video-vae-bf16.safetensors")], what="the video VAE",
                  models=hf(LTX, "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"))
    avae = g.node("VAELoader", (x, y + 410), (440, 60), [("vae_name", "ltx-2.5-audio-vae-bf16.safetensors")], what="the audio VAE",
                  models=hf(LTX, "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"))
    up = g.node("LatentUpscaleModelLoader", (x, y + 520), (440, 60), [("model_name", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors")],
                what="the 2× latent upscaler", models=hf(LTX, "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", "latent_upscale_models"))
    return [unet, clip, vvae, avae, up, g.set_("LTX_MODEL", unet, 0, (x + 470, y + 10)), g.set_("LTX_CLIP", clip, 0, (x + 470, y + 150)),
            g.set_("LTX_VVAE", vvae, 0, (x + 470, y + 310)), g.set_("LTX_AVAE", avae, 0, (x + 470, y + 420)), g.set_("LTX_UPSCALER", up, 0, (x + 470, y + 530))]


def ltx_animate_step(g, x, y, num):
    """STILL + MOTION_PROMPT → CLIP (video with sound) and FRAMES. LTX-2.5's two-pass image-to-video, as in 4-video."""
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("STILL", "MOTION_PROMPT", "DURATION", "SIZE", "SEED", "LTX_MODEL", "LTX_CLIP",
                                                                  "LTX_VVAE", "LTX_AVAE", "LTX_UPSCALER"))}
    c1, c2, c3, c4, c5 = (x + 270 + 400 * i for i in range(5))
    scale = g.node("ImageScaleToTotalPixels", (c1, y0), (360, 160), [("upscale_method", "lanczos"), ("megapixels", 0.9), ("resolution_steps", 64)], what="first frame → SIZE")
    pre = g.node("LTXVPreprocess", (c1, y0 + 200), (360, 80), [("img_compression", 18)], what="light compression, like video")
    isize = g.node("GetImageSize", (c1, y0 + 320), (360, 100), [], what="its size")
    half_w = g.node("ComfyMathExpression", (c1, y0 + 460), (360, 110), [("expression", "a / 2")], what="half width", sockets=MATH1)
    half_h = g.node("ComfyMathExpression", (c1, y0 + 610), (360, 110), [("expression", "a / 2")], what="half height", sockets=MATH1)
    length = g.node("ComfyMathExpression", (c1, y0 + 760), (360, 110), [("expression", "a * 24 + 1")], what="frames = seconds × 24 + 1", sockets=MATH1)
    g.link(gets["STILL"], 0, scale, "image")
    g.link(gets["SIZE"], 0, scale, "megapixels", "FLOAT")
    g.link(scale, 0, pre, "image")
    g.link(scale, 0, isize, "image")
    g.link(isize, 0, half_w, "values.a")
    g.link(isize, 1, half_h, "values.a")
    g.link(gets["DURATION"], 0, length, "values.a")

    pos = g.node("CLIPTextEncode", (c2, y0), (360, 120), [("text", "")], what="reads the motion prompt")
    neg = g.node("CLIPTextEncode", (c2, y0 + 160), (360, 120), [("text", "camera movement, background, scenery, objects, text, cartoon")], what="what to avoid")
    cond = g.node("LTXVConditioning", (c2, y0 + 320), (360, 100), [("frame_rate", 24.0)], what="24 fps")
    empty = g.node("EmptyLTXVLatentVideo", (c2, y0 + 460), (360, 150), [("width", 768), ("height", 512), ("length", 97), ("batch_size", 1)], what="empty video, half size")
    i2v1 = g.node("LTXVImgToVideoInplace", (c2, y0 + 650), (360, 130), [("strength", 0.8), ("bypass", False)], what="the first frame in (0.8)")
    aud = g.node("LTXVEmptyLatentAudio", (c2, y0 + 820), (360, 130), [("frames_number", 97), ("batch_size", 1)], what="empty sound track")
    fps = g.node("PrimitiveFloat", (c1, y0 + 910), (360, 80), [("value", 24.0)], what="24 fps")
    g.link(gets["LTX_CLIP"], 0, pos, "clip")
    g.link(gets["MOTION_PROMPT"], 0, pos, "text", "STRING")
    g.link(gets["LTX_CLIP"], 0, neg, "clip")
    g.link(pos, 0, cond, "positive")
    g.link(neg, 0, cond, "negative")
    g.link(half_w, 1, empty, "width", "INT")
    g.link(half_h, 1, empty, "height", "INT")
    g.link(length, 1, empty, "length", "INT")
    g.link(gets["LTX_VVAE"], 0, i2v1, "vae")
    g.link(pre, 0, i2v1, "image")
    g.link(empty, 0, i2v1, "latent")
    g.link(gets["LTX_AVAE"], 0, aud, "audio_vae")
    g.link(length, 1, aud, "frames_number", "INT")
    g.link(fps, 0, aud, "frame_rate")

    cat1 = g.node("LTXVConcatAVLatent", (c3, y0), (360, 70), [], what="video + sound together")
    guide1 = g.node("LTXVDualCFGGuider", (c3, y0 + 110), (360, 130), [("video_cfg", 1.0), ("audio_cfg", 1.0)], what="follows the prompt")
    noise1 = g.node("RandomNoise", (c3, y0 + 280), (360, 90), [("noise_seed", 7), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    samp1 = g.node("KSamplerSelect", (c3, y0 + 410), (360, 60), [("sampler_name", "euler_ancestral")], what="euler ancestral")
    sig1 = g.node("ManualSigmas", (c3, y0 + 510), (360, 100), [("sigmas", "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")], what="pass 1: 8 steps")
    sca1 = g.node("SamplerCustomAdvanced", (c3, y0 + 650), (360, 140), [], what="pass 1, half size")
    sep1 = g.node("LTXVSeparateAVLatent", (c3, y0 + 830), (360, 70), [], what="video and sound apart")
    g.link(i2v1, 0, cat1, "video_latent")
    g.link(aud, 0, cat1, "audio_latent")
    g.link(gets["LTX_MODEL"], 0, guide1, "model")
    g.link(cond, 0, guide1, "positive")
    g.link(cond, 1, guide1, "negative")
    g.link(gets["SEED"], 0, noise1, "noise_seed", "INT")
    for a, b in ((noise1, "noise"), (guide1, "guider"), (samp1, "sampler"), (sig1, "sigmas"), (cat1, "latent_image")):
        g.link(a, 0, sca1, b)
    g.link(sca1, 0, sep1, "av_latent")

    ups = g.node("LTXVLatentUpsampler", (c4, y0), (360, 100), [], what="2× bigger, in latent space")
    i2v2 = g.node("LTXVImgToVideoInplace", (c4, y0 + 140), (360, 130), [("strength", 1.0), ("bypass", False)], what="the first frame again")
    cat2 = g.node("LTXVConcatAVLatent", (c4, y0 + 310), (360, 70), [], what="video + sound together")
    guide2 = g.node("LTXVDualCFGGuider", (c4, y0 + 420), (360, 130), [("video_cfg", 1.0), ("audio_cfg", 1.0)], what="follows the prompt")
    noise2 = g.node("RandomNoise", (c4, y0 + 590), (360, 90), [("noise_seed", 42), ("control_after_generate", "fixed")], what="refine noise")
    samp2 = g.node("KSamplerSelect", (c4, y0 + 720), (360, 60), [("sampler_name", "euler_ancestral")], what="euler ancestral")
    sig2 = g.node("ManualSigmas", (c4, y0 + 820), (360, 100), [("sigmas", "0.85, 0.7250, 0.4219, 0.0")], what="pass 2: 3 refine steps")
    g.link(sep1, 0, ups, "samples")
    g.link(gets["LTX_UPSCALER"], 0, ups, "upscale_model")
    g.link(gets["LTX_VVAE"], 0, ups, "vae")
    g.link(gets["LTX_VVAE"], 0, i2v2, "vae")
    g.link(pre, 0, i2v2, "image")
    g.link(ups, 0, i2v2, "latent")
    g.link(i2v2, 0, cat2, "video_latent")
    g.link(sep1, 1, cat2, "audio_latent")
    g.link(gets["LTX_MODEL"], 0, guide2, "model")
    g.link(cond, 0, guide2, "positive")
    g.link(cond, 1, guide2, "negative")

    sca2 = g.node("SamplerCustomAdvanced", (c5, y0), (360, 140), [], what="pass 2, full size")
    sep2 = g.node("LTXVSeparateAVLatent", (c5, y0 + 180), (360, 70), [], what="video and sound apart")
    vdec = g.node("VAEDecodeTiled", (c5, y0 + 290), (360, 150), [("tile_size", 512), ("overlap", 64), ("temporal_size", 64), ("temporal_overlap", 16)],
                  what="the frames (tiled)")
    adec = g.node("LTXVAudioVAEDecode", (c5, y0 + 480), (360, 70), [], what="the sound")
    video = g.node("CreateVideo", (c5, y0 + 590), (360, 130), defaults("CreateVideo", fps=24.0), what="frames + sound, 24 fps")
    for a, b in ((noise2, "noise"), (guide2, "guider"), (samp2, "sampler"), (sig2, "sigmas"), (cat2, "latent_image")):
        g.link(a, 0, sca2, b)
    g.link(sca2, 0, sep2, "av_latent")
    g.link(sep2, 0, vdec, "samples")
    g.link(gets["LTX_VVAE"], 0, vdec, "vae")
    g.link(sep2, 1, adec, "samples")
    g.link(gets["LTX_AVAE"], 0, adec, "audio_vae")
    g.link(vdec, 0, video, "images")
    g.link(adec, 0, video, "audio")
    note = flow_note(g, x, y, c5 + 360 - x, """**LTX-2.5** turns the still into a clip **with sound**, in two passes (as in **4-video/image-to-video**): 8 steps at half size, a 2× upscale *in latent space*, then 3 refine steps at full size. The first frame is placed in both passes so the look stays FLUX 3's. **DURATION** seconds × 24 fps.""")
    members = [note, *gets.values(), scale, pre, isize, half_w, half_h, length, fps, pos, neg, cond, empty, i2v1, aud, cat1, guide1, noise1, samp1, sig1,
               sca1, sep1, ups, i2v2, cat2, guide2, noise2, samp2, sig2, sca2, sep2, vdec, adec, video,
               g.set_("CLIP", video, 0, (c5, y0 + 760)), g.set_("FRAMES", vdec, 0, (c5, y0 + 810))]
    g.group(f"{num} Make it move (LTX-2.5)", members, G_FLOW)
    return members


def key_step(g, x, y, num):
    y0 = y + 270
    gf = g.get("FRAMES", (x, y0))
    nodes, key = luma_key(g, x + 270, y0, gf)
    inv = g.node("InvertMask", (x + 870, y0), (300, 60), [], what="flip it (Join Image with Alpha expects it flipped)")
    join = g.node("JoinImageWithAlpha", (x + 870, y0 + 100), (300, 80), [], what="frames + alpha = RGBA")
    g.link(key, 0, inv, "mask")
    g.link(gf, 0, join, "image")
    g.link(inv, 0, join, "alpha")
    note = flow_note(g, x, y, 1170, """An **alpha channel from brightness**, for apps that want transparency instead of screening: black → transparent, bright fire → solid, grey smoke → see-through. The colours stay **premultiplied by black** (as shot), so in Nuke set the Read to *premultiplied*, in After Effects *Premultiplied – Matted With Color: black*.""")
    members = [note, gf, *nodes, inv, join, g.set_("KEYED", join, 0, (x + 870, y0 + 220))]
    g.group(f"{num} Alpha from brightness", members, G_FLOW)
    return members


def moving_result_step(g, x, y, num):
    gc, gk = g.get("CLIP", (x, y)), g.get("KEYED", (x, y + 700))
    save = g.node("SaveVideo", (x + 270, y), (900, 640), [("filename_prefix", "elements/moving"), ("format", "auto"), ("format.codec", "auto")],
                  what="the element on black, with sound (screen it over your plate)")
    seq = g.node("SaveImageAdvanced", (x + 270, y + 700), (900, 640),
                 [("filename_prefix", "elements/moving_alpha/frame"), ("format", "png"), ("format.bit_depth", "8-bit"), ("format.input_color_space", "sRGB")],
                 what="a PNG sequence with alpha")
    g.link(gc, 0, save, "video")
    g.link(gk, 0, seq, "images")
    g.group(f"{num} Result", [gc, gk, save, seq], G_RESULT)
    return [gc, gk, save, seq]


def elements_moving():
    rows = element_rows() + [
        ("Length and size", """**DURATION**: whole seconds (2–8). Most elements read in **4**.

**SIZE**: megapixels of the clip: **0.9** (about 1280 × 720) by default, **0.4** for quick tests.

**SEED**: randomize for a new element (both the still and the motion change).""", 400,
         [("DURATION", "PrimitiveInt", 90, [("value", 4), ("control_after_generate", "fixed")], "seconds", None),
          ("SIZE", "PrimitiveFloat", 90, [("value", 0.9)], "megapixels", None),
          ("SEED", "PrimitiveInt", 100, [("value", 21), ("control_after_generate", "randomize")], "same number = same element", None)])]

    def hood(g, y):
        def loaders(g_, x_, y_):
            m = flux3_loaders(g_, x_, y_)
            return m + ltx_loaders(g_, x_, g_.bottom(m) + 60)
        return library_hood(g, 0, y, loaders)

    return house_workflow(
        rows, hood, [moving_prompt_step, black_still_step, ltx_animate_step, key_step, moving_result_step],
        """# Elements · moving on black · FLUX 3 + LTX-2.5

**Stock-style VFX element clips**: fire, smoke, explosions, sparks, embers, dust, splashes, steam, magic, lightning, muzzle flashes, **on pure black, with sound**, the way real elements are shot. Screen or add them over any plate in Nuke, After Effects, Resolve or Premiere, or use **Comp an element onto your shot** in this folder.

## Read it left to right
1. **CONTROL PANEL**: ELEMENT, DETAILS, DURATION, SIZE.
2. **① Write the prompts** → **② The element on black** (FLUX 3, the look) → **③ Make it move** (LTX-2.5, the motion and the sound) → **④ Alpha from brightness** → **⑤ Result**: an mp4 on black and a PNG sequence with alpha, in `output/elements/`.

About **1 minute** for 4 s on the RTX 3090.""",
        next_note="""## Next →

- **Put it into your shot**: *Comp an element onto your shot* (this folder).
- **Transparent stills**: *Elements - stills with alpha*.
- **The finish over everything**: **7-finish/lens-film-finish** after the comp, so grain and lens sit on top.""",
        built="""## How this was built

- **② FLUX 3 Klein** (ComfyUI's distilled template) draws the first frame on black.
- **③ LTX-2.5** two-pass image-to-video, as in ComfyUI's **LTX-2.5: Image to Video** template and **4-video**, with a negative prompt against camera moves and scenery.
- **④** an alpha key from brightness with core mask nodes: 1 − (1−R)(1−G)(1−B).

**Try this**: ELEMENT Explosion, DURATION 3; DETAILS *green toxic smoke*; SIZE 0.4 while exploring.""",
        license_=f"{FLUX3_LICENSE}; {LTX_LICENSE}.")


# ============================================================================
# Comp an element onto your shot
# ============================================================================

BLENDS = ["Screen (fire, sparks, light)", "Over (smoke, dust)"]
COMP_GLOW = {"threshold": 0.72, "size": 2.0, "gain": 0.7, "tint_hue": 30, "tint_sat": 0.35, "blend": 1, "mix": 0.6}


def comp_frames_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("PLATE", "START", "DURATION", "ELEMENT_CLIP"))}
    sl = g.node("Video Slice", (x + 270, y0), (360, 130), [("start_time", 0.0), ("duration", 0.0), ("strict_duration", False)], what="the part of your shot")
    pc = g.node("GetVideoComponents", (x + 270, y0 + 170), (360, 140), [], what="its frames, sound, frame rate")
    ec = g.node("GetVideoComponents", (x + 270, y0 + 350), (360, 140), [], what="the element's frames")
    g.link(gets["PLATE"], 0, sl, "video")
    g.link(gets["START"], 0, sl, "start_time", "FLOAT")
    g.link(gets["DURATION"], 0, sl, "duration", "FLOAT")
    g.link(sl, 0, pc, "video")
    g.link(gets["ELEMENT_CLIP"], 0, ec, "video")
    note = flow_note(g, x, y, 630, "Both clips become **frames** (image batches). Your shot keeps its **sound** and **frame rate** for the end. If the element is shorter than the shot, it **loops**.")
    members = [note, *gets.values(), sl, pc, ec, g.set_("PLATE_FRAMES", pc, 0, (x + 270, y0 + 530)), g.set_("AUDIO", pc, 1, (x + 270, y0 + 580)),
               g.set_("FPS", pc, 2, (x + 270, y0 + 630)), g.set_("ELEMENT_FRAMES", ec, 0, (x + 270, y0 + 680))]
    g.group(f"{num} Frames", members, G_FLOW)
    return members


def comp_place_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("PLATE_FRAMES", "ELEMENT_FRAMES", "POS_X", "POS_Y", "SCALE"))}
    c1, c2 = x + 270, x + 690
    scale = g.node("ImageScaleBy", (c1, y0), (380, 110), [("upscale_method", "lanczos"), ("scale_by", 0.6)], what="the element at SCALE")
    psize = g.node("GetImageSize", (c1, y0 + 150), (380, 100), [], what="your shot's size and length")
    esize = g.node("GetImageSize", (c1, y0 + 290), (380, 100), [], what="the element's size")
    px = g.node("ComfyMathExpression", (c1, y0 + 430), (380, 130), [("expression", "max(0, round(a * b - c / 2))")], what="left edge (POS X is the centre)",
                sockets=math_sockets(3))
    py = g.node("ComfyMathExpression", (c1, y0 + 600), (380, 130), [("expression", "max(0, round(a * b - c))")], what="top edge (POS Y is the bottom)",
                sockets=math_sockets(3))
    black = g.node("EmptyImage", (c2, y0), (380, 170), [("width", 1024), ("height", 1024), ("batch_size", 1), ("color", 0)], what="black frames, your shot's size")
    place = g.node("ImageCompositeMasked", (c2, y0 + 210), (380, 170), [("x", 0), ("y", 0), ("resize_source", False)], what="the element in place, on black")
    g.link(gets["ELEMENT_FRAMES"], 0, scale, "image")
    g.link(gets["SCALE"], 0, scale, "scale_by", "FLOAT")
    g.link(gets["PLATE_FRAMES"], 0, psize, "image")
    g.link(scale, 0, esize, "image")
    g.link(gets["POS_X"], 0, px, "values.a")
    g.link(psize, 0, px, "values.b")
    g.link(esize, 0, px, "values.c")
    g.link(gets["POS_Y"], 0, py, "values.a")
    g.link(psize, 1, py, "values.b")
    g.link(esize, 1, py, "values.c")
    g.link(psize, 0, black, "width", "INT")
    g.link(psize, 1, black, "height", "INT")
    g.link(psize, 2, black, "batch_size", "INT")
    g.link(black, 0, place, "destination")
    g.link(scale, 0, place, "source")
    g.link(px, 1, place, "x", "INT")
    g.link(py, 1, place, "y", "INT")
    solid = g.node("SolidMask", (c2, y0 + 420), (380, 130), [("value", 1.0), ("width", 512), ("height", 512)], what="a white card the element's size")
    side = g.node("ComfyMathExpression", (c1, y0 + 770), (380, 110), [("expression", "a // 8")], what="side fade = 1/8 of the width", sockets=MATH1)
    base = g.node("ComfyMathExpression", (c1, y0 + 920), (380, 110), [("expression", "a // 4")], what="base fade = 1/4 of the height", sockets=MATH1)
    feather = g.node("FeatherMask", (c2, y0 + 590), (380, 170), [("left", 0), ("top", 0), ("right", 0), ("bottom", 0)],
                     what="soft sides and base: no hard frame edge")
    g.link(esize, 0, solid, "width", "INT")
    g.link(esize, 1, solid, "height", "INT")
    g.link(esize, 0, side, "values.a")
    g.link(esize, 1, base, "values.a")
    g.link(solid, 0, feather, "mask")
    for k in ("left", "right"):
        g.link(side, 1, feather, k, "INT")
    g.link(base, 1, feather, "top", "INT")
    g.link(base, 1, feather, "bottom", "INT")
    g.link(feather, 0, place, "mask")
    note = flow_note(g, x, y, 1070, """The element is scaled by **SCALE** and placed on black frames the size of your shot: **POS X** is where its **centre** goes (0 left … 1 right), **POS Y** where its **base** sits (0 top … 1 bottom): fire stands on the ground, smoke rises from where it starts. Its edges **fade to black** (*Feather Mask*), so the element's own frame never shows as a line.""")
    members = [note, *gets.values(), scale, psize, esize, px, py, side, base, black, place, solid, feather,
               g.set_("PLACED", place, 0, (c2, y0 + 800)), g.set_("BLACK", black, 0, (c2, y0 + 850))]
    g.group(f"{num} Place it", members, G_FLOW)
    return members


def comp_blend_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("PLATE_FRAMES", "PLACED", "BLACK", "BLEND", "OPACITY", "GLOW"))}
    c1, c2, c3 = x + 270, x + 870, x + 1290
    knodes, key = luma_key(g, c1, y0, gets["PLACED"])
    size = g.node("GetImageSize", (c1, y0 + 830), (300, 100), [], what="frame size")
    op = g.node("SolidMask", (c1, y0 + 970), (300, 130), [("value", 1.0), ("width", 512), ("height", 512)], what="OPACITY everywhere")
    amount = g.node("MaskComposite", (c1 + 330, y0 + 830), (300, 170), [("x", 0), ("y", 0), ("operation", "multiply")], what="alpha × OPACITY")
    g.link(gets["PLACED"], 0, size, "image")
    g.link(gets["OPACITY"], 0, op, "value", "FLOAT")
    g.link(size, 0, op, "width", "INT")
    g.link(size, 1, op, "height", "INT")
    g.link(key, 0, amount, "destination")
    g.link(op, 0, amount, "source")

    screen_p = g.node("StringFormat", (c2, y0), (380, 130), [("f_string", '{{"layers": [{{"mode": "screen", "opacity": {a}}}]}}')],
                      what="screen at OPACITY", sockets=str_sockets(1))
    add_p = g.node("StringFormat", (c2, y0 + 170), (380, 130), [("f_string", '{{"layers": [{{"mode": "add", "opacity": {a}}}]}}')],
                   what="add at OPACITY", sockets=str_sockets(1))
    screen = g.node("ERCombine", (c2, y0 + 340), (380, 300), [("params", "{}")], what="Screen: light over your shot")
    hole = g.node("ImageCompositeMasked", (c2, y0 + 680), (380, 170), [("x", 0), ("y", 0), ("resize_source", False)],
                  what="Over: darken your shot where the element is")
    over = g.node("ERCombine", (c2, y0 + 890), (380, 300), [("params", "{}")], what="Over: then add the element")
    g.link(gets["OPACITY"], 0, screen_p, "values.a")
    g.link(gets["OPACITY"], 0, add_p, "values.a")
    g.link(gets["PLATE_FRAMES"], 0, screen, "base")
    g.link(gets["PLACED"], 0, screen, "layer_1")
    g.link(screen_p, 0, screen, "params", "STRING")
    g.link(gets["PLATE_FRAMES"], 0, hole, "destination")
    g.link(gets["BLACK"], 0, hole, "source")
    g.link(amount, 0, hole, "mask")
    g.link(hole, 0, over, "base")
    g.link(gets["PLACED"], 0, over, "layer_1")
    g.link(add_p, 0, over, "params", "STRING")

    is_over = g.node("ComfyMathExpression", (c3, y0), (380, 110), [("expression", "a == 1")], what="is BLEND Over?", sockets=MATH1)
    pick = g.node("ComfySwitchNode", (c3, y0 + 150), (380, 100), [("switch", False)], what="Screen or Over")
    glow = g.node("ERGlow", (c3, y0 + 290), (380, 300), [("params", json.dumps(COMP_GLOW))], what="the fire's glow spills onto your shot")
    gsw = g.node("ComfySwitchNode", (c3, y0 + 630), (380, 100), [("switch", True)], what="GLOW on = with the glow")
    g.link(gets["BLEND"], 0, is_over, "values.a", "INT")
    g.link(screen, 0, pick, "on_false")
    g.link(over, 0, pick, "on_true")
    g.link(is_over, 2, pick, "switch", "BOOLEAN")
    g.link(pick, 0, glow, "images")
    g.link(glow, 0, gsw, "on_true")
    g.link(pick, 0, gsw, "on_false")
    g.link(gets["GLOW"], 0, gsw, "switch", "BOOLEAN")
    note = flow_note(g, x, y, c3 + 380 - x, """How compositors put an element shot on black over a plate:

- **Screen** (fire, sparks, explosions, light): black disappears, bright adds light; your shot shows through everywhere. *ER Combine* in screen mode.
- **Over** (smoke, dust): the element **covers** your shot by its brightness key (*Alpha from brightness*, left): the shot is darkened under it, then the element is **added** on top: the premultiplied *over* of Nuke and After Effects.
- **GLOW**: *ER Glow* spills warm light from the brightest parts (the flames) onto everything around them.""")
    members = [note, *gets.values(), *knodes, size, op, amount, screen_p, add_p, screen, hole, over, is_over, pick, glow, gsw,
               g.set_("COMPED", gsw, 0, (c3, y0 + 770))]
    g.group(f"{num} Blend it in", members, G_FLOW)
    return members


def comp_result_step(g, x, y, num):
    gets = [g.get(n, (x, 50 * i)) for i, n in enumerate(("COMPED", "AUDIO", "FPS", "PLATE_FRAMES", "COMPED"))]
    make = g.node("CreateVideo", (x + 270, 0), (360, 130), defaults("CreateVideo", fps=24.0), what="the comp + your shot's sound")
    save = g.node("SaveVideo", (x + 670, 0), (900, 640), [("filename_prefix", "elements/comp"), ("format", "auto"), ("format.codec", "auto")],
                  what="saved to output/elements/")
    fa = g.node("ImageFromBatch", (x + 270, 700), (360, 100), [("batch_index", 24), ("length", 1)], what="frame 24 of your shot")
    fb = g.node("ImageFromBatch", (x + 270, 840), (360, 100), [("batch_index", 24), ("length", 1)], what="frame 24 of the comp")
    cmp_ = g.node("ImageCompare", (x + 670, 700), (900, 650), [], what="before / after (drag)")
    g.link(gets[0], 0, make, "images")
    g.link(gets[1], 0, make, "audio")
    g.link(gets[2], 0, make, "fps", "FLOAT")
    g.link(make, 0, save, "video")
    g.link(gets[3], 0, fa, "image")
    g.link(gets[4], 0, fb, "image")
    g.link(fa, 0, cmp_, "image_a")
    g.link(fb, 0, cmp_, "image_b")
    members = gets + [make, save, fa, fb, cmp_]
    g.group(f"{num} Result", members, G_RESULT)
    return members


def comp_element():
    rows = [
        ("Your shot", """**PLATE**: your shot, the background clip (a take from **4-video**, real footage).

**START / DURATION**: the part to use, in seconds. DURATION **0** = to the end.""", 640,
         [("PLATE", "LoadVideo", 420, [("file", "comp_plate.mp4"), ("upload", "image")], "your shot", None),
          ("START", "PrimitiveFloat", 90, [("value", 0.0)], "from (seconds)", None),
          ("DURATION", "PrimitiveFloat", 90, [("value", 0.0)], "how long, 0 = to the end", None)]),
        ("The element", """**ELEMENT CLIP**: an element **on black**: from *Elements - moving on black*, or stock footage (ActionVFX, Production Crate, your own).

**BLEND**: **Screen** for fire, sparks, explosions and light; **Over** for smoke and dust.

**POS X / POS Y**: where it goes: X is its **centre** (0 left … 1 right), Y is its **base** (0 top … 1 bottom).

**SCALE**: its size (1 = as made). **OPACITY**: how strong.

**GLOW**: warm light spills from the flames onto your shot.""", 1000,
         [("ELEMENT_CLIP", "LoadVideo", 420, [("file", "element_fire.mp4"), ("upload", "image")], "the element, on black", None),
          ("BLEND", "CustomCombo", 110, combo(BLENDS), "Screen (light) or Over (smoke)", [("BLEND", 1)]),
          ("POS_X", "PrimitiveFloat", 90, [("value", 0.27)], "centre, 0 left … 1 right", None),
          ("POS_Y", "PrimitiveFloat", 90, [("value", 0.52)], "base, 0 top … 1 bottom", None),
          ("SCALE", "PrimitiveFloat", 90, [("value", 0.42)], "size, 1 = as made", None),
          ("OPACITY", "PrimitiveFloat", 90, [("value", 1.0)], "0 … 1", None),
          ("GLOW", "PrimitiveBoolean", 70, [("value", True)], "on = light spill", None)])]
    return house_workflow(
        rows, None, [comp_frames_step, comp_place_step, comp_blend_step, comp_result_step],
        """# Comp an element onto your shot

Put a **fire, smoke, explosion or spark element** (shot on black) into **your clip**: placed, scaled, blended the way compositors do it (**Screen** for light, **Over** for smoke), with the fire's **glow** spilling onto the scene. No models: it runs in seconds.

## Read it left to right
1. **CONTROL PANEL**: your shot (PLATE) and the element (ELEMENT CLIP, BLEND, POS X/Y, SCALE, OPACITY, GLOW).
2. **① Frames** → **② Place it** → **③ Blend it in** → **④ Result** (`output/elements/`, with your shot's sound).

The examples: a truck on a desert road and a fire from *Elements - moving on black*. Tip: find the position on one frame first (DURATION 1), then run the whole shot.""",
        next_note="""## Next →

- **The lens and film look over the comp** (so grain and lens sit on everything): **7-finish/lens-film-finish**.
- **More elements**: *Elements - moving on black*.
- **Fire drawn into a still, lit by the scene**: **2-edit/add-fx**.""",
        built="""## How this was built

Core nodes and the *ER VFX Nodepack*: *Video Slice* / *Get Video Components* split the clips, *Image Composite Masked* places the element on black, *ER Combine* screens or adds it, a brightness key (core mask nodes) makes the hole for *Over*, *ER Glow* adds the light spill, *Create Video* puts your shot's sound back.

**Try this**: BLEND Over with a smoke element; OPACITY 0.7; GLOW off vs on.""",
        license_="ER VFX Nodepack (MIT). The elements and your shot keep their own licences.")


# ============================================================================
# 2-edit · Add an effect by edit (Qwen Image 2.1 Turbo)
# ============================================================================

EFFECTS = [
    ("Fire", "Add a large roaring fire with tall orange flames and thick black smoke"),
    ("Smoke", "Add thick billowing grey smoke"),
    ("Explosion", "Add a huge fiery explosion with a rolling orange fireball, flying debris and black smoke"),
    ("Sparks", "Add a shower of bright orange sparks flying"),
    ("Dust", "Add a cloud of dust and sand kicked up into the air"),
    ("Fog", "Add a low layer of thick drifting fog"),
    ("Rain", "Make it pour with heavy rain: falling streaks, wet shiny surfaces, splashes and puddles"),
    ("Snow", "Make it snow heavily: falling snowflakes and fresh snow covering the surfaces"),
    ("Steam", "Add soft white steam rising"),
    ("Magic", "Add swirling glowing blue magical energy with sparkling particles"),
    ("Lightning", "Add a bright branching lightning bolt in the sky, lighting the scene"),
]
EFFECT_LIBRARY = "\n".join(f"EFFECT · {n}:: {t}" for n, t in EFFECTS)
FX_WRAP = ("{a} {b}. Light the scene with it realistically: its glow, coloured light, reflections and shadows on everything nearby. "
           "Keep everything else exactly the same: the framing, the camera, the objects and the colours.")


def fx_instruction_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("EFFECT", "WHERE", "EFFECT_LIBRARY"))}
    nodes, words = lookup(g, x + 270, y0, "EFFECT", gets["EFFECT"], gets["EFFECT_LIBRARY"], "the effect's instruction")
    fmt = g.node("StringFormat", (x + 270, y0 + 280), (710, 170), [("f_string", FX_WRAP)], what="the full instruction", sockets=str_sockets(2))
    shown = g.node("PreviewAny", (x + 1010, y0), (380, 380), [], what="the instruction the model gets")
    g.link(words, 0, fmt, "values.a")
    g.link(gets["WHERE"], 0, fmt, "values.b")
    g.link(fmt, 0, shown, "source")
    note = flow_note(g, x, y, 1390, """The **EFFECT**'s instruction (from **EFFECT LIBRARY**) + **WHERE**, then two requests that make it look shot, not pasted: **light the scene with it** (glow, reflections, shadows) and **keep everything else exactly the same**.""")
    members = [note, *gets.values(), *nodes, fmt, shown, g.set_("INSTRUCTION", fmt, 0, (x + 1010, y0 + 420))]
    g.group(f"{num} Write the instruction", members, G_FLOW)
    return members


def fx_edit_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("IMAGE", "INSTRUCTION", "QWEN_MODEL", "QWEN_CLIP", "QWEN_VAE", "SEED"))}
    bx, cx = x + 270, x + 690
    enc = g.node("TextEncodeQwenImage21", (bx, y0), (380, 220), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                 what="your picture + the instruction",
                 sockets=[{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                          {"name": "images.image_2", "type": "IMAGE", "shape": 7, "label": "image_2"}, {"name": "vae", "type": "VAE", "shape": 7}])
    ks = g.node("KSampler", (cx, y0), (380, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", 8), ("cfg", 1.0),
                                                     ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], what="redraws it with the effect (8 steps)")
    dec = g.node("VAEDecode", (cx, y0 + 340), (380, 60), [], what="latent → pixels")
    rgb = g.node("ImageCompositeMasked", (cx, y0 + 440), (380, 170), [("x", 0), ("y", 0), ("resize_source", False)], what="drops the alpha (on black)")
    blackbg = g.node("EmptyImage", (bx, y0 + 260), (380, 170), [("width", 1024), ("height", 1024), ("batch_size", 1), ("color", 0)], what="a black canvas")
    esize = g.node("GetImageSize", (bx, y0 + 470), (380, 100), [], what="its size")
    g.link(gets["QWEN_CLIP"], 0, enc, "clip")
    g.link(gets["IMAGE"], 0, enc, "images.image_1")
    g.link(gets["QWEN_VAE"], 0, enc, "vae")
    g.link(gets["INSTRUCTION"], 0, enc, "prompt", "STRING")
    g.link(gets["QWEN_MODEL"], 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(enc, 1, ks, "negative")
    g.link(enc, 2, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["QWEN_VAE"], 0, dec, "vae")
    g.link(dec, 0, esize, "image")
    g.link(esize, 0, blackbg, "width", "INT")
    g.link(esize, 1, blackbg, "height", "INT")
    g.link(blackbg, 0, rgb, "destination")
    g.link(dec, 0, rgb, "source")
    note = flow_note(g, x, y, 1070, """**Qwen Image 2.1 Turbo** edits from an instruction: it sees your picture (*image_1*), reads what to add, and redraws it in 8 steps, keeping the rest. Its output can have an alpha channel, so *Image Composite Masked* flattens it onto black (an edit is never meant to be transparent).""")
    members = [note, *gets.values(), enc, blackbg, esize, ks, dec, rgb, g.set_("EDITED", rgb, 0, (cx, y0 + 650))]
    g.group(f"{num} Add the effect (Qwen Image 2.1)", members, G_FLOW)
    return members


def fx_keep_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("EDITED", "IMAGE", "PAINTED", "ONLY_PAINTED"))}
    bx = x + 270
    grow = g.node("GrowMaskWithBlur", (bx, y0), (380, 290),
                  defaults("GrowMaskWithBlur", expand=24, blur_radius=24.0), what="grows and softens your painting")
    inv = g.node("InvertMask", (bx, y0 + 330), (380, 60), [], what="everything you didn't paint")
    keep = g.node("ImageCompositeMasked", (bx, y0 + 430), (380, 170), [("x", 0), ("y", 0), ("resize_source", True)],
                  what="your original back outside the painting")
    sw = g.node("ComfySwitchNode", (bx, y0 + 640), (380, 100), [("switch", False)], what="ONLY PAINTED AREA on = keep the rest")
    g.link(gets["PAINTED"], 0, grow, "mask")
    g.link(grow, 0, inv, "mask")
    g.link(gets["EDITED"], 0, keep, "destination")
    g.link(gets["IMAGE"], 0, keep, "source")
    g.link(inv, 0, keep, "mask")
    g.link(keep, 0, sw, "on_true")
    g.link(gets["EDITED"], 0, sw, "on_false")
    g.link(gets["ONLY_PAINTED"], 0, sw, "switch", "BOOLEAN")
    note = flow_note(g, x, y, 650, """Only with **ONLY PAINTED AREA** on: your original picture is pasted back everywhere you **didn't** paint (softened edge), so not one pixel changes there. Off: the whole edit, with the light falling on everything.""")
    members = [note, *gets.values(), grow, inv, keep, sw, g.set_("RESULT", sw, 0, (bx, y0 + 780))]
    g.group(f"{num} Keep the rest (ONLY PAINTED AREA on)", members, G_FLOW)
    return members


def fx_result_step(g, x, y, num):
    gets = [g.get("RESULT", (x, 0)), g.get("IMAGE", (x, 950)), g.get("RESULT", (x, 1000))]
    save = g.node("SaveImage", (x + 270, 0), (900, 900), [("filename_prefix", "edit/fx")], what="saved to output/edit/")
    cmp_ = g.node("ImageCompare", (x + 270, 950), (900, 650), [], what="before / after (drag)")
    g.link(gets[0], 0, save, "images")
    g.link(gets[1], 0, cmp_, "image_a")
    g.link(gets[2], 0, cmp_, "image_b")
    g.group(f"{num} Result", gets + [save, cmp_], G_RESULT)
    return gets + [save, cmp_]


def add_fx():
    rows = [
        ("Your picture", """**IMAGE**: the picture to add the effect to: a still from **1-create**, a frame, a photo.

To limit where it may change: right-click the image → **Open in MaskEditor**, paint the area, **Save**, and switch **ONLY PAINTED AREA** on.""", 560,
         [("IMAGE", "LoadImage", 460, [("image", "fx_truck.png"), ("upload", "image")], "your picture (paint here, optional)",
           [("IMAGE", 0), ("PAINTED", 1)])]),
        ("The effect", """**EFFECT**: fire, smoke, explosion, sparks, dust, fog, rain, snow, steam, magic, lightning.

**WHERE**: where and how, in your own words: *coming out of the truck's engine*, *behind the house*, *all over the street*.

**ONLY PAINTED AREA**: on = everything you didn't paint stays exactly as it was.

**SEED**: randomize for another version.

Your own effect: add `EFFECT · Name:: Add …` to **EFFECT LIBRARY** (bottom row).""", 720,
         [("EFFECT", "CustomCombo", 110, combo([n for n, _ in EFFECTS]), "what to add", None),
          ("WHERE", "PrimitiveStringMultiline", 160, [("value", "coming out of the truck's engine, the hood and cab catching fire")],
           "where and how", None),
          ("ONLY_PAINTED_AREA", "PrimitiveBoolean", 70, [("value", False)], "on = keep everything else", [("ONLY_PAINTED", 0)]),
          ("SEED", "PrimitiveInt", 100, [("value", 42), ("control_after_generate", "randomize")], "same number = same result", None)])]
    return house_workflow(
        rows, lambda g, y: library_hood(g, 0, y, lambda g_, x_, y_: qwen21_loaders(g_, x_, y_, why="the edit"),
                                        title="EFFECT LIBRARY: one line per effect, EFFECT · Name:: the instruction", text=EFFECT_LIBRARY, key="EFFECT_LIBRARY"),
        [fx_instruction_step, fx_edit_step, fx_keep_step, fx_result_step],
        """# Add an effect · Qwen Image 2.1

**Fire, smoke, explosions, sparks, dust, fog, rain, snow, steam, magic or lightning, added into your picture and lit by it**: the flames light the walls, the rain makes the street shine. For concept frames, storyboards, posters, and clean plates for VFX briefs.

## Read it left to right
1. **CONTROL PANEL**: your picture, the EFFECT, WHERE.
2. **① Write the instruction** → **② Add the effect** (Qwen Image 2.1 Turbo, 8 steps) → **③ Keep the rest** (optional) → **④ Result** (`output/edit/`).

About **10 seconds** on the RTX 3090.""",
        next_note="""## Next →

- **The lens and film look**: **7-finish/lens-film-finish (image)**.
- **Make it move**: **4-video/image-to-video** (describe the fire moving).
- **Elements to comp yourself**: **6-mattes/elements**.""",
        built="""## How this was built

ComfyUI's template **Qwen Image 2.1 Turbo: Image edit** (one model for making and editing images, 8 steps), unpacked, with an instruction built from a library, a black flatten for its alpha channel, and an optional paste-back outside a painted area (KJNodes *Grow Mask With Blur*).

**Try this**: EFFECT Rain, WHERE *at night*; EFFECT Snow; paint only the truck and switch ONLY PAINTED AREA on.""",
        license_=QWEN_LICENSE + ".")


def build():
    return [(DIR / "Elements - stills with alpha (Qwen Image 2.1).json", elements_stills()),
            (DIR / "Elements - moving on black (FLUX 3 + LTX-2.5).json", elements_moving()),
            (DIR / "Comp an element onto your shot.json", comp_element()),
            (WORKFLOWS / "2-edit/add-fx/Add an effect (Qwen Image 2.1).json", add_fx())]
