"""2-edit/studio-light, in the house layout: relight a picture, or one drawn from a prompt, with a key, a fill and a rim
light placed in 3D, after Maciej Tajber's ComfyUI-StudioLight (MIT). The pack's four example workflows (FLUX.1 Krea [dev]
Create and Relight, Krea 2 Turbo and Raw) become one, with a MODE switch (relight / create) and a MODEL switch for the
model that draws and re-renders: Krea 2 Turbo or Raw (with the Krea2Edit identity lock, as the pack's Krea 2 studios),
FLUX 3 Klein (not in the pack: Klein sees the lit picture as a reference) or FLUX.1 Krea [dev] (as the pack's FLUX
workflows). The switches are lazy: only the picked model loads, but every model must be on disk (ComfyUI checks them all).

The analysis is shared: Marigold normals and de-light (StudioLight), Depth Pro 2 for the depth (in place of Depth Anything
V2 from comfyui_controlnet_aux) and BiRefNet v2 for the subject mask (in place of comfyui-rmbg).

Tested on the 3090 on 2026-12-23 with the pack's demo portrait and Rembrandt Classic: Krea 2 kept the face exactly but
greyed the sky; FLUX 3 Klein kept the face and the colours (78 s); FLUX.1 Krea dev changed the face even at REFINE 0.4."""
from blocks import (G_FLOW, HELPER_MODES, MATH1, combo, defaults, depth_loader, flow_note, helper_text, house_workflow, library_text,
                    math_sockets, models_hood, prompt_step, qwen_loader, FLUX3_CLIP, FLUX3_REPO, FLUX3_SAMPLER, FLUX3_STEPS, FLUX3_UNET, FLUX3_VAE)
from lesson_style import house
from wf import G_RESULT, WORKFLOWS, hf

KR = "Comfy-Org/Krea-2"
ID_LORA = "krea2_identity_edit_v1_2_r128.safetensors"
TURBO_LORA = "krea2_turbo_lora_rank_64_bf16.safetensors"
FLUX1 = "black-forest-labs/FLUX.1-Krea-dev"

MODES = ["Relight my picture", "Create from the prompt"]
MODELS = ["Krea 2 Turbo", "Krea 2 Raw", "FLUX 3 Klein", "FLUX.1 Krea dev"]
DEFAULT_MODEL = 2
OPERATIONS = ["Add studio light", "Replace subject light"]
DETAILS = ["None (Neutral / Product)", "Portrait (Natural Skin & Film)"]
LIGHT = "Rembrandt Classic"
# REFINE and STRENGTH 0 = each model's own value: (Krea 2, FLUX 3 Klein, FLUX.1 Krea dev)
AUTO_REFINE = (0.65, 0.55, 0.4)
AUTO_STRENGTH = (1.3, 1.0, 1.0)
FILE = "Studio light (Krea 2, FLUX 3 Klein or FLUX.1 Krea dev).json"
LICENSE = ("Krea 2 Community License (free only under a revenue cap); Krea 2 Identity Edit v1.2 (non-commercial without the author's "
           "licence); FLUX 3 [klein] License; FLUX.1 [dev] Non-Commercial License; Marigold CreativeML Open RAIL++-M; Meta DINOv3 License "
           "(BiRefNet v2); Apple ML Research (Depth Pro 2); Apache 2.0 (Qwen); MIT (StudioLight). Check the licence of the MODEL you pick.")

SUBJECTS = [
    ("Your own words only", ""),
    ("Ada, the cartographer (CREATE)", "Editorial portrait of Ada Reyne, a woman in her sixties with short silver-grey hair, sharp grey eyes and fine lines, "
     "wearing a mustard wool coat and a green knitted scarf, holding a folded paper map against her chest, in a narrow cobbled alley "
     "of old sandstone houses, medium close-up, 85mm, shallow depth of field."),
    ("The Warden (CREATE)", "Portrait of the Warden, a young keeper of a desert waystation, lean, with short dark hair and a calm, watchful face, "
     "wearing a layered sand-coloured linen robe with a leather strap across the chest and a brass key on a cord, standing in a vast "
     "sandstone hall with tall columns, medium shot, 50mm, shallow depth of field."),
    ("Perfume bottle (CREATE)", "Product photograph of a faceted glass perfume bottle with amber liquid and a heavy brass cap, standing on a slab of "
     "dark veined marble, plain charcoal backdrop, centred, 100mm macro, shallow depth of field."),
    ("Studio headshot", "Close-up studio headshot, head and shoulders, looking into the camera, plain dark grey backdrop, 85mm portrait lens."),
]
PICKERS = [("SUBJECT", SUBJECTS, 0)]


def switch(g, pos, what, on_true, on_false, when, slot_t=0, slot_f=0, when_slot=0, w=360):
    s = g.node("ComfySwitchNode", pos, (w, 100), [("switch", False)], what=what)
    if on_true is not None:
        g.link(on_true, slot_t, s, "on_true")
    if on_false is not None:
        g.link(on_false, slot_f, s, "on_false")
    g.link(when, when_slot, s, "switch", "BOOLEAN")
    return s


# ============================================================================
# Loaders: the four models, the helper, Depth Pro 2 and BiRefNet v2 (only the picked model loads)
# ============================================================================

def studio_loaders(g, x, y):
    """Krea 2: KREA_TURBO, PASS1_RAW (Raw + Turbo LoRA), PASS2_TURBO (Turbo + identity LoRA), PASS2_RAW (Raw + identity + Turbo LoRA),
    K_CLIP (also HELPER_CLIP), K_VAE. FLUX 3 Klein: KLEIN_MODEL, KLEIN_CLIP, KLEIN_VAE. FLUX.1 Krea dev: F1_MODEL, F1_CLIP, F1_VAE."""
    turbo = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "krea2_turbo_bf16.safetensors"), ("weight_dtype", "default")],
                   what="loads Krea 2 Turbo (bf16)", models=hf(KR, "diffusion_models/krea2_turbo_bf16.safetensors", "diffusion_models"))
    raw = g.node("UNETLoader", (x, y + 140), (440, 90), [("unet_name", "krea2_raw_bf16.safetensors"), ("weight_dtype", "default")],
                 what="loads Krea 2 Raw (bf16)", models=hf(KR, "diffusion_models/krea2_raw_bf16.safetensors", "diffusion_models"))
    clip = g.node("CLIPLoader", (x, y + 280), (440, 110), [("clip_name", "qwen3vl_4b_bf16.safetensors"), ("type", "krea2"), ("device", "default")],
                  what="loads Krea 2's text encoder (Qwen3-VL 4B, bf16), also the Local helper",
                  models=hf(KR, "text_encoders/qwen3vl_4b_bf16.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, y + 440), (440, 60), [("vae_name", "qwen_image_vae.safetensors")], what="loads Krea 2's VAE",
                 models=hf(KR, "vae/qwen_image_vae.safetensors", "vae"))
    lx = x + 760
    idt = g.node("LoraLoaderModelOnly", (lx, y), (440, 90), [("lora_name", ID_LORA), ("strength_model", 0.85)],
                 what="Turbo + the identity LoRA: the re-render keeps the face", models=hf("conradlocke/krea2-identity-edit", ID_LORA, "loras"))
    p1r = g.node("LoraLoaderModelOnly", (lx, y + 140), (440, 90), [("lora_name", TURBO_LORA), ("strength_model", 0.85)],
                 what="Raw + the Turbo LoRA: 14 steps for CREATE", models=hf(KR, f"loras/{TURBO_LORA}", "loras"))
    idr = g.node("LoraLoaderModelOnly", (lx, y + 280), (440, 90), [("lora_name", ID_LORA), ("strength_model", 0.85)],
                 what="Raw + the identity LoRA", models=hf("conradlocke/krea2-identity-edit", ID_LORA, "loras"))
    idr_t = g.node("LoraLoaderModelOnly", (lx, y + 420), (440, 90), [("lora_name", TURBO_LORA), ("strength_model", 0.85)],
                   what="… + the Turbo LoRA: 14 steps for the re-render", models=hf(KR, f"loras/{TURBO_LORA}", "loras"))
    g.link(raw, 0, p1r, "model")
    g.link(turbo, 0, idt, "model")
    g.link(raw, 0, idr, "model")
    g.link(idr, 0, idr_t, "model")
    sx = lx + 470
    m = [turbo, raw, clip, vae, idt, p1r, idr, idr_t,
         g.set_("KREA_TURBO", turbo, 0, (x + 470, y + 10)), g.set_("K_CLIP", clip, 0, (x + 470, y + 290)), g.set_("HELPER_CLIP", clip, 0, (x + 470, y + 340)),
         g.set_("K_VAE", vae, 0, (x + 470, y + 450)), g.set_("PASS2_TURBO", idt, 0, (sx, y + 10)), g.set_("PASS1_RAW", p1r, 0, (sx, y + 150)),
         g.set_("PASS2_RAW", idr_t, 0, (sx, y + 430))]
    ky = g.bottom(m) + 80
    k_unet = g.node("UNETLoader", (x, ky), (440, 90), [("unet_name", FLUX3_UNET), ("weight_dtype", "default")], what="loads FLUX 3 Klein (bf16)",
                    models=hf(FLUX3_REPO, f"diffusion_models/{FLUX3_UNET}", "diffusion_models"))
    k_clip = g.node("CLIPLoader", (x, ky + 140), (440, 110), [("clip_name", FLUX3_CLIP), ("type", "flux3"), ("device", "default")],
                    what="loads FLUX 3's text encoder (Qwen3-VL 4B)", models=hf(FLUX3_REPO, f"text_encoders/{FLUX3_CLIP}", "text_encoders"))
    k_vae = g.node("VAELoader", (x, ky + 300), (440, 60), [("vae_name", FLUX3_VAE)], what="loads FLUX 3's VAE",
                   models=hf(FLUX3_REPO, f"vae/{FLUX3_VAE}", "vae"))
    m += [k_unet, k_clip, k_vae, g.set_("KLEIN_MODEL", k_unet, 0, (x + 470, ky + 10)), g.set_("KLEIN_CLIP", k_clip, 0, (x + 470, ky + 150)),
          g.set_("KLEIN_VAE", k_vae, 0, (x + 470, ky + 310))]
    fy = g.bottom(m) + 80
    f_unet = g.node("UNETLoader", (x, fy), (440, 90), [("unet_name", "flux1-krea-dev.safetensors"), ("weight_dtype", "default")],
                    what="loads FLUX.1 Krea [dev] (bf16)", models=hf(FLUX1, "flux1-krea-dev.safetensors", "diffusion_models"))
    f_clip = g.node("DualCLIPLoader", (x, fy + 140), (440, 130), [("clip_name1", "clip_l.safetensors"), ("clip_name2", "t5xxl_fp16.safetensors"),
                                                                 ("type", "flux"), ("device", "default")],
                    what="loads FLUX.1's text encoders (CLIP-L + T5-XXL fp16)",
                    models=hf("comfyanonymous/flux_text_encoders", "clip_l.safetensors", "text_encoders")
                    + hf("comfyanonymous/flux_text_encoders", "t5xxl_fp16.safetensors", "text_encoders"))
    f_vae = g.node("VAELoader", (x, fy + 320), (440, 60), [("vae_name", "ae.safetensors")], what="loads FLUX.1's VAE", models=hf(FLUX1, "ae.safetensors", "vae"))
    m += [f_unet, f_clip, f_vae, g.set_("F1_MODEL", f_unet, 0, (x + 470, fy + 10)), g.set_("F1_CLIP", f_clip, 0, (x + 470, fy + 150)),
          g.set_("F1_VAE", f_vae, 0, (x + 470, fy + 330))]
    m += qwen_loader(g, x, g.bottom(m) + 80)
    m += depth_loader(g, x, g.bottom(m) + 80)
    return m


# ============================================================================
# ① Prepare: the picture at OUTPUT SIZE, RELIGHT or CREATE, which MODEL, the size, REFINE and STRENGTH
# ============================================================================

def auto(values, what):
    """0 = the model's own value: a + (a <= 0) * (Krea 2 | Klein | FLUX.1 value by the MODEL index b)."""
    k, f3, f1 = values
    return f"a + (a <= 0) * ((b <= 1) * {k} + (b == 2) * {f3} + (b == 3) * {f1})", what


def prepare_step(g, x, y, num):
    y0 = y + 270
    names = ("IMAGE", "MODE", "MODEL", "OUTPUT_MP", "CANVAS_W", "CANVAS_H", "SEED", "REFINE", "STRENGTH")
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(names)}
    bx, cx, dx = x + 270, x + 670, x + 1070
    scale = g.node("ImageScaleToTotalPixels", (bx, y0), (370, 160), [("upscale_method", "lanczos"), ("megapixels", 1.5), ("resolution_steps", 16)],
                   what="your picture → OUTPUT SIZE, sides × 16")
    g.link(gets["IMAGE"], 0, scale, "image")
    g.link(gets["OUTPUT_MP"], 0, scale, "megapixels", "FLOAT")
    size = g.node("GetImageSize", (bx, y0 + 200), (370, 90), [], what="its width and height")
    g.link(scale, 0, size, "image")
    create = g.node("ComfyMathExpression", (bx, y0 + 330), (370, 110), [("expression", "a == 1")], what="CREATE from the prompt?", sockets=MATH1)
    g.link(gets["MODE"], 0, create, "values.a", "INT")
    seed1 = g.node("ComfyMathExpression", (bx, y0 + 480), (370, 110), [("expression", "a + 424200")], what="CREATE's own seed (never the same as SEED)",
                   sockets=MATH1)
    g.link(gets["SEED"], 0, seed1, "values.a", "INT")
    w_sw = switch(g, (cx, y0), "CREATE? the CANVAS width : your picture's", gets["CANVAS_W"], size, create, when_slot=2)
    h_sw = switch(g, (cx, y0 + 140), "CREATE? the CANVAS height : your picture's", gets["CANVAS_H"], size, create, slot_f=1, when_slot=2)
    seen = switch(g, (cx, y0 + 280), "what the helper sees: your picture (RELIGHT), nothing (CREATE)", None, scale, create, when_slot=2)
    which = []
    for i, (expr, what) in enumerate((("a <= 1", "MODEL Krea 2?"), ("a == 1", "MODEL Krea 2 Raw?"), ("a == 2", "MODEL FLUX 3 Klein?"))):
        m = g.node("ComfyMathExpression", (dx, y0 + i * 150), (370, 110), [("expression", expr)], what=what, sockets=MATH1)
        g.link(gets["MODEL"], 0, m, "values.a", "INT")
        which.append(m)
    autos = []
    for i, (key, (expr, what)) in enumerate((("REFINE", auto(AUTO_REFINE, "REFINE (0 = the model's own)")),
                                             ("STRENGTH", auto(AUTO_STRENGTH, "STRENGTH (0 = the model's own)")))):
        m = g.node("ComfyMathExpression", (dx, y0 + 450 + i * 170), (370, 130), [("expression", expr)], what=what, sockets=math_sockets(2))
        g.link(gets[key], 0, m, "values.a", "FLOAT")
        g.link(gets["MODEL"], 0, m, "values.b", "INT")
        autos.append(m)
    note = flow_note(g, x, y, dx + 370 - x, f"""Your picture is scaled to **OUTPUT SIZE** (megapixels, sides a multiple of 16). **MODE** decides the rest: to **relight**, the size is your picture's and the helper **looks at it** to describe it; to **create**, the size is the **CANVAS** shape and the helper writes from your words alone. CREATE draws with a seed of its own (**SEED** + 424200): the pack's author found that the same seed in both drawings leaves bright speckles on dark cloth.

**MODEL** becomes three yes/no answers for the switches in ③ and ⑥. **REFINE** and **STRENGTH** at **0** take the model's own value: REFINE {AUTO_REFINE[0]} for Krea 2, {AUTO_REFINE[1]} for Klein, {AUTO_REFINE[2]} for FLUX.1; STRENGTH {AUTO_STRENGTH[0]} for Krea 2, {AUTO_STRENGTH[1]} for the others.""")
    sets = [g.set_("PICTURE", scale, 0, (bx, y0 + 630)), g.set_("IS_CREATE", create, 2, (bx, y0 + 680)), g.set_("SEED_CREATE", seed1, 1, (bx, y0 + 730)),
            g.set_("WIDTH", w_sw, 0, (cx, y0 + 420)), g.set_("HEIGHT", h_sw, 0, (cx, y0 + 470)), g.set_("SEEN", seen, 0, (cx, y0 + 520)),
            g.set_("IS_KREA", which[0], 2, (dx, y0 + 800)), g.set_("IS_RAW", which[1], 2, (dx, y0 + 850)), g.set_("IS_KLEIN", which[2], 2, (dx, y0 + 900)),
            g.set_("REFINE_USED", autos[0], 0, (dx, y0 + 950)), g.set_("STRENGTH_USED", autos[1], 0, (dx, y0 + 1000))]
    members = [note, *gets.values(), scale, size, create, seed1, w_sw, h_sw, seen, *which, *autos, *sets]
    g.group(f"{num} Prepare", members, G_FLOW)
    return members


# ============================================================================
# ② Describe it: PROMPT (+ SUBJECT) → helper → the scene contracts (Krea 2 and FLUX wording)
# ============================================================================

LOCAL_NOTE = "*Generate Text* runs **Qwen3-VL 4B** (Krea 2's text encoder, bf16) on this GPU, told by **HELPER INSTRUCTIONS** (bottom row); it looks at your picture"


def describe_step(g, x, y, num):
    m = prompt_step(g, x, y, pickers=["SUBJECT"], title=f"{num} Describe it", image="SEEN", what_for="the light rig and the model", local_note=LOCAL_NOTE)
    y0 = y + 270
    cx = g.right(m) + 60
    gets = {n: g.get(n, (cx, y0 + i * 50)) for i, n in enumerate(("FINAL_PROMPT", "IS_KREA"))}
    bx = cx + 270
    scs = []
    for k, target in enumerate(("Krea 2", "Flux.1")):
        sc = g.node("StudioLightSceneContract", (bx, y0 + k * 320), (400, 280),
                    [("master_prompt", ""), ("environment", "Auto"), ("ambient_intent", "Auto"), ("refinement_mode", "Auto"), ("custom_pass2_prompt", ""),
                     ("target_engine", target)], what=f"splits it: a flat-lit prompt to draw, a prompt to re-render ({['Krea 2', 'FLUX'][k]} wording)")
        g.link(gets["FINAL_PROMPT"], 0, sc, "master_prompt", "STRING")
        scs.append(sc)
    p1 = switch(g, (bx, y0 + 640), "the flat-lit prompt for the MODEL: Krea 2 : FLUX", scs[0], scs[1], gets["IS_KREA"], slot_t=1, slot_f=1, w=400)
    rep = g.node("PreviewAny", (bx, y0 + 780), (400, 360), [], what="what it understood (scene, ambient, prompts)")
    g.link(scs[0], 3, rep, "source")
    extra = [*gets.values(), *scs, p1, rep, g.set_("CONTRACT", scs[0], 0, (bx, y0 + 1180)), g.set_("PASS2_KREA", scs[0], 2, (bx, y0 + 1230)),
             g.set_("PASS2_FLUX", scs[1], 2, (bx, y0 + 1280)), g.set_("PASS1_PROMPT", p1, 0, (bx, y0 + 1330))]
    note = flow_note(g, cx, y, 700, """*StudioLight Scene Contract* reads the description and **removes every lighting word** (the rig decides the light). It makes two prompts: a **flat, shadowless** one for CREATE's first drawing, and one for the **re-render** in ⑥, worded for Krea 2 or for FLUX (two contracts, the switch takes the right one). Its *ambient_intent* (*Auto*, *Bright*, *Dark*) sets how dark the room is: *Auto* reads it from the description; set *Dark* on both for a noir room.""")
    g.group(f"{num} … the scene contract", [note] + extra, G_FLOW)
    return m + [note] + extra


# ============================================================================
# ③ The starting picture: yours, or one drawn flat-lit (CREATE) by the MODEL
# ============================================================================

def draw(engine, g, bx, y0, gets):
    """Draws PASS1_PROMPT at WIDTH × HEIGHT with SEED_CREATE; returns (nodes, the decode)."""
    if engine == "krea2":
        model = switch(g, (bx, y0), "Krea 2 Raw? Raw + Turbo LoRA : Turbo", gets["PASS1_RAW"], gets["KREA_TURBO"], gets["IS_RAW"], w=380)
        clip, vae, lat_type, steps, sampler, end, label = "K_CLIP", "K_VAE", "EmptyLatentImage", 14, "euler", 10000, "Krea 2"
        ey = y0 + 140
    elif engine == "flux3":
        model, clip, vae, lat_type, steps, sampler, end, label = gets["KLEIN_MODEL"], "KLEIN_CLIP", "KLEIN_VAE", "EmptyFlux2LatentImage", FLUX3_STEPS, FLUX3_SAMPLER, 10000, "FLUX 3 Klein"
        ey = y0
    else:
        model, clip, vae, lat_type, steps, sampler, end, label = gets["F1_MODEL"], "F1_CLIP", "F1_VAE", "EmptySD3LatentImage", 30, "euler", 20, "FLUX.1 Krea dev"
        ey = y0
    enc = g.node("CLIPTextEncode", (bx, ey), (380, 160), [("text", "")], what=f"{label}: reads the flat-lit prompt")
    lat = g.node(lat_type, (bx, ey + 200), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)], what="the blank canvas")
    g.link(gets[clip], 0, enc, "clip")
    g.link(gets["PASS1_PROMPT"], 0, enc, "text", "STRING")
    g.link(gets["WIDTH"], 0, lat, "width", "INT")
    g.link(gets["HEIGHT"], 0, lat, "height", "INT")
    cx = bx + 420
    pos, extra = enc, []
    if engine == "flux1":
        gd = g.node("FluxGuidance", (bx, ey + 370), (380, 90), [("guidance", 2.8)], what="guidance 2.8, as the pack's Create")
        g.link(enc, 0, gd, "conditioning")
        pos, extra = gd, [gd]
    zero = g.node("ConditioningZeroOut", (cx, y0), (380, 60), [], what="empty negative (CFG 1)")
    g.link(enc, 0, zero, "conditioning")
    ks = g.node("KSamplerAdvanced", (cx, y0 + 100), (380, 400),
                [("add_noise", "enable"), ("noise_seed", 424242), ("control_after_generate", "fixed"), ("steps", steps), ("cfg", 1.0),
                 ("sampler_name", sampler), ("scheduler", "simple"), ("start_at_step", 0), ("end_at_step", end), ("return_with_leftover_noise", "disable")],
                what=f"{label}: draws it flat-lit ({end} of {steps} steps)" if end < steps else f"{label}: draws it flat-lit ({steps} steps)")
    g.link(model, 0, ks, "model")
    g.link(pos, 0, ks, "positive")
    g.link(zero, 0, ks, "negative")
    g.link(lat, 0, ks, "latent_image")
    g.link(gets["SEED_CREATE"], 0, ks, "noise_seed", "INT")
    dec = g.node("VAEDecode", (cx, y0 + 540), (380, 60), [], what="latent → pixels")
    g.link(ks, 0, dec, "samples")
    g.link(gets[vae], 0, dec, "vae")
    own = [model] if engine == "krea2" else []
    return own + [enc, lat, *extra, zero, ks, dec], dec


def start_step(g, x, y, num):
    y0 = y + 270
    names = ["PICTURE", "IS_CREATE", "IS_KREA", "IS_KLEIN", "IS_RAW", "PASS1_PROMPT", "WIDTH", "HEIGHT", "SEED_CREATE",
             "KREA_TURBO", "PASS1_RAW", "K_CLIP", "K_VAE", "KLEIN_MODEL", "KLEIN_CLIP", "KLEIN_VAE", "F1_MODEL", "F1_CLIP", "F1_VAE"]
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(names)}
    bx = x + 270
    nodes, decs, yy = [], [], y0
    for engine in ("krea2", "flux3", "flux1"):
        made, dec = draw(engine, g, bx, yy, gets)
        nodes += made
        decs.append(dec)
        yy = g.bottom(made) + 120
    ex = g.right(nodes) + 40
    flux = switch(g, (ex, y0), "Klein? Klein's drawing : FLUX.1's", decs[1], decs[2], gets["IS_KLEIN"], w=380)
    drawn = switch(g, (ex, y0 + 140), "Krea 2? Krea's drawing : FLUX's", decs[0], flux, gets["IS_KREA"], w=380)
    src = switch(g, (ex, y0 + 280), "CREATE? the flat-lit drawing : your picture", drawn, gets["PICTURE"], gets["IS_CREATE"], w=380)
    prev = g.node("PreviewImage", (ex, y0 + 420), (380, 480), [], what="the starting picture")
    g.link(src, 0, prev, "images")
    note = flow_note(g, x, y, ex + 380 - x, """**RELIGHT**: the starting picture is yours. **CREATE**: the **MODEL** draws it from the **flat, shadowless** prompt of ②, so the rig has no old shadows to fight: **Krea 2** (Turbo, or Raw with the Turbo LoRA) in 14 steps, as the pack's Krea 2 studios; **FLUX 3 Klein** in 15 steps; **FLUX.1 Krea dev** at guidance 2.8, stopping after 20 of 30 steps (a soft draft), as the pack's Create workflow. The *If/Else Switch* nodes run only what **MODE** and **MODEL** pick: when relighting, nothing is drawn here.""")
    members = [note, *gets.values(), *nodes, flux, drawn, src, prev, g.set_("SOURCE", src, 0, (ex, y0 + 940))]
    g.group(f"{num} The starting picture", members, G_FLOW)
    return members


# ============================================================================
# ④ Read the picture: normals, depth, albedo (de-light), the subject
# ============================================================================

def read_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("SOURCE", "DELIGHT", "DEPTH_MODEL", "SUBJECT_MODEL"))}
    bx, cx, dx, fx = x + 690, x + 1110, x + 1530, x + 270
    # Depth Pro 2 and Marigold load outside ComfyUI's model manager: free the GPU first (CREATE's model and the helper are still on it)
    free = g.node("VRAM_Debug", (fx, y0), (380, 200), [("empty_cache", True), ("gc_collect", True), ("unload_all_models", True)],
                  what="frees the GPU for the readers below")
    g.link(gets["SOURCE"], 0, free, "image_pass")
    src = free
    normals = g.node("StudioLightMarigoldNormalsTest", (bx, y0), (390, 230),
                     [("seed", 42), ("control_after_generate", "fixed"), ("steps", 4), ("processing_resolution", 768), ("ensemble_size", 1),
                      ("output_convention", "marigold_native")], what="which way every surface faces (Marigold)")
    g.link(src, 1, normals, "image")
    depth = g.node("DepthPro2Estimate", (bx, y0 + 270), (390, 130), defaults("DepthPro2Estimate", estimate_focal_length=True), what="how far away everything is")
    g.link(gets["DEPTH_MODEL"], 0, depth, "model")
    g.link(src, 1, depth, "image")
    delight = g.node("StudioLightMarigoldDeLight", (bx, y0 + 440), (390, 300),
                     [("seed", 42), ("control_after_generate", "fixed"), ("steps", 8), ("processing_resolution", 1024), ("ensemble_size", 2), ("device", "auto"),
                      ("allow_download", True), ("offload_after_run", True), ("local_model_path", "")], what="the colours without the old light (albedo)")
    g.link(src, 1, delight, "image")
    strength = g.node("StudioLightDeLightStrength", (cx, y0), (390, 110), [("strength", 0.75)], what="how much of the old light to take out (DE-LIGHT)")
    g.link(src, 1, strength, "original")
    g.link(delight, 1, strength, "albedo")
    g.link(gets["DELIGHT"], 0, strength, "strength", "FLOAT")
    subject = g.node("RemoveBackground", (cx, y0 + 150), (390, 100), [("resolution", 1024)], what="the subject, as a mask (BiRefNet v2)")
    g.link(gets["SUBJECT_MODEL"], 0, subject, "bg_removal_model")
    g.link(src, 1, subject, "image")
    show_mask = g.node("MaskToImage", (cx, y0 + 290), (390, 60), [], what="the mask, to look at")
    g.link(subject, 0, show_mask, "mask")
    looks = g.node("ImageBatch", (cx, y0 + 390), (390, 90), [], what="normals + depth")
    g.link(normals, 1, looks, "image1")
    g.link(depth, 0, looks, "image2")
    looks2 = g.node("ImageBatch", (cx, y0 + 520), (390, 90), [], what="+ albedo + mask")
    g.link(strength, 0, looks2, "image1")
    g.link(show_mask, 0, looks2, "image2")
    prev = g.node("PreviewImage", (dx, y0), (420, 420), [], what="what the rig sees: surfaces, depth")
    g.link(looks, 0, prev, "images")
    prev2 = g.node("PreviewImage", (dx, y0 + 460), (420, 420), [], what="what keeps its colour, the subject")
    g.link(looks2, 0, prev2, "images")
    note = flow_note(g, x, y, dx + 420 - x, """The picture is read like a 3D scene, about **20 seconds** (the first run downloads Marigold, ~5 GB). *VRAM Debug* first frees the GPU: these readers load outside ComfyUI's model manager.

- *Marigold Normals*: which way each surface faces, so a light from the left lights what faces left.
- *Depth Pro 2*: how far away everything is (the shadows are cast from it).
- *Marigold De-Light*: the colours without the old light; **DE-LIGHT** says how much of the old light goes (0 = none, 1 = all).
- *Remove Background* (BiRefNet v2): the subject, as a mask.""")
    sets = [g.set_("NORMALS", normals, 0, (bx, y0 + 780)), g.set_("DEPTH", depth, 0, (bx, y0 + 830)),
            g.set_("DELIT", strength, 0, (cx, y0 + 650)), g.set_("SUBJECT_MASK", subject, 0, (cx, y0 + 700))]
    members = [note, *gets.values(), free, normals, depth, delight, strength, subject, show_mask, looks, looks2, prev, prev2, *sets]
    g.group(f"{num} Read the picture", members, G_FLOW)
    return members


# ============================================================================
# ⑤ Place the lights: the rig (key, fill, rim in 3D) → the lit picture
# ============================================================================

def rig_widgets(target, preset):
    return [("preset", preset), ("ambient_intensity", 0.05), ("invert_normals_y", False),
            ("key_enabled", True), ("key_azimuth", 45.0), ("key_elevation", 35.0), ("key_distance", 1.8), ("key_intensity", 1.0), ("key_kelvin", 5500),
            ("key_modifier", "Octabox (Soft)"),
            ("fill_enabled", True), ("fill_azimuth", -30.0), ("fill_elevation", 15.0), ("fill_distance", 2.5), ("fill_intensity", 0.35), ("fill_kelvin", 4800),
            ("fill_modifier", "Octabox (Soft)"),
            ("rim_enabled", True), ("rim_azimuth", 160.0), ("rim_elevation", 45.0), ("rim_distance", 1.5), ("rim_intensity", 1.1), ("rim_kelvin", 6500),
            ("rim_modifier", "Stripbox"), ("normal_boost", 1.35), ("ao_anchoring", 0.65), ("invert_normals_x", False), ("target_engine", target),
            ("invert_depth", False), ("aim_target", "Upper"), ("depth_relief_scale", 0.3)]


def lights_step(g, x, y, num):
    y0 = y + 270
    # the rig is the LIGHTS control in the panel: its normals and depth come in through Gets beside it
    rig = g.named["TELEMETRY"][0]
    rx, ry = rig["pos"][0] / g.spread + rig["size"][0] + 30, rig["pos"][1] / g.spread + 260
    feeds = [g.get("NORMALS", (rx, ry)), g.get("DEPTH", (rx, ry + 50))]
    g.link(feeds[0], 0, rig, "normals_optional")
    g.link(feeds[1], 0, rig, "depth_optional")
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(
        ("SOURCE", "DELIT", "CONTRACT", "TELEMETRY", "OPERATION", "STRENGTH_USED", "SUBJECT_MASK", "PROBE"))}
    bx, cx = x + 270, x + 720
    comps = []
    for k, op in enumerate(OPERATIONS):
        c = g.node("StudioLightConsistentComposite", (bx, y0 + k * 380), (410, 340),
                   [("operation", op), ("studio_strength", 1.0), ("specular_strength", 0.0), ("scene_exposure", 0.0),
                    ("source_preservation", 1.0 if k == 0 else 0.05), ("protect_far_background", False)],
                   what=["adds the new light to the picture (Add studio light)", "rebuilds the subject's light (Replace subject light)"][k])
        for a, b in (("SOURCE", "source"), ("DELIT", "diffuse_base"), ("TELEMETRY", "telemetry"), ("CONTRACT", "scene_contract"),
                     ("SUBJECT_MASK", "subject_mask")):
            g.link(gets[a], 0, c, b)
        g.link(gets["STRENGTH_USED"], 0, c, "studio_strength", "FLOAT")
        comps.append(c)
    is_rep = g.node("ComfyMathExpression", (bx, y0 + 780), (410, 110), [("expression", "a == 1")], what="Replace subject light?", sockets=MATH1)
    g.link(gets["OPERATION"], 0, is_rep, "values.a", "INT")
    pick = switch(g, (bx, y0 + 930), "OPERATION: replace : add", comps[1], comps[0], is_rep, when_slot=2, w=410)
    probe = g.node("PreviewImage", (cx, y0), (420, 420), [], what="the grey and chrome balls: where the lights are")
    g.link(gets["PROBE"], 0, probe, "images")
    lit = g.node("PreviewImage", (cx, y0 + 460), (420, 560), [], what="the lit picture (before the re-render)")
    g.link(pick, 0, lit, "images")
    note = flow_note(g, x, y, cx + 420 - x, """The **LIGHTS** console (control panel) has lit the scene from ④'s surfaces and depth: its balls show where the lights are. *Consistent Composite* puts that light on your picture: **Add studio light** keeps the room and its own light and adds the new one; **Replace subject light** rebuilds the light on the subject from its de-lit colours (it keeps 5% of the old look), to erase harsh old shadows. **STRENGTH** is how strong (0 in the panel = the model's own). *protect_far_background* is off: in open scenes (a meadow, a street) its coarse mask drew steps in the background and squares around loose hair. Only the one **OPERATION** picks runs. Change the lights and run again: ④ isn't redone, so this takes seconds.""")
    members = [note, *gets.values(), *comps, is_rep, pick, probe, lit, g.set_("LIT", pick, 0, (bx, y0 + 1070))]
    g.group(f"{num} Light it", members, G_FLOW)
    return feeds + members


# ============================================================================
# ⑥ Re-render: the MODEL turns the lit picture into a photograph
# ============================================================================

def sampler(g, pos, model, positive, latent, steps, name, gets, what):
    """ConditioningZeroOut + KSampler (CFG 1, REFINE_USED, SEED) → (nodes, the KSampler)."""
    x, y = pos
    zero = g.node("ConditioningZeroOut", (x, y), (390, 60), [], what="empty negative (CFG 1)")
    g.link(positive, 0, zero, "conditioning")
    ks = g.node("KSampler", (x, y + 100), (390, 300),
                [("seed", 42), ("control_after_generate", "fixed"), ("steps", steps), ("cfg", 1.0), ("sampler_name", name), ("scheduler", "simple"),
                 ("denoise", 0.55)], what=what)
    g.link(model, 0, ks, "model")
    g.link(positive, 0, ks, "positive")
    g.link(zero, 0, ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(gets["REFINE_USED"], 0, ks, "denoise", "FLOAT")
    return [zero, ks], ks


def decode(g, pos, ks, vae):
    d = g.node("VAEDecode", pos, (390, 60), [], what="latent → pixels")
    g.link(ks, 0, d, "samples")
    g.link(vae, 0, d, "vae")
    return d


def encode(g, pos, image, vae, what):
    e = g.node("VAEEncode", pos, (390, 60), [], what=what)
    g.link(image, 0, e, "pixels")
    g.link(vae, 0, e, "vae")
    return e


def rerender_step(g, x, y, num):
    y0 = y + 410
    names = ["LIT", "SOURCE", "CONTRACT", "PASS2_KREA", "PASS2_FLUX", "LIGHT_PROMPT", "TELEMETRY", "DETAIL", "RERENDER", "SEED", "REFINE_USED",
             "IS_KREA", "IS_KLEIN", "IS_RAW", "PASS2_TURBO", "PASS2_RAW", "K_CLIP", "K_VAE", "KLEIN_MODEL", "KLEIN_CLIP", "KLEIN_VAE",
             "F1_MODEL", "F1_CLIP", "F1_VAE"]
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(names)}
    bx, cx, dx, ex = x + 270, x + 690, x + 1110, x + 1530

    # Krea 2: the identity lock (Krea2Edit), the rig's light words in the prompt
    p2s = []
    for k, style in enumerate(DETAILS):
        p = g.node("StudioLightPass2Prompt", (bx, y0 + k * 210), (390, 170), [("detail_style", style), ("lighting_prompt", "")],
                   what=["Krea 2: the re-render prompt, with the rig's light", "… with portrait skin and film words (DETAIL Portrait)"][k])
        g.link(gets["CONTRACT"], 0, p, "scene_contract")
        g.link(gets["PASS2_KREA"], 0, p, "pass2_scene_prompt", "STRING")
        g.link(gets["LIGHT_PROMPT"], 0, p, "lighting_prompt", "STRING")
        g.link(gets["TELEMETRY"], 0, p, "telemetry")
        p2s.append(p)
    is_portrait = g.node("ComfyMathExpression", (bx, y0 + 420), (390, 110), [("expression", "a == 1")], what="DETAIL Portrait?", sockets=MATH1)
    g.link(gets["DETAIL"], 0, is_portrait, "values.a", "INT")
    p2k = switch(g, (bx, y0 + 570), "DETAIL: portrait : plain", p2s[1], p2s[0], is_portrait, when_slot=2, w=390)
    k_lat = encode(g, (bx, y0 + 710), gets["LIT"], gets["K_VAE"], "the lit picture → latent (the start)")
    k_src = encode(g, (bx, y0 + 810), gets["SOURCE"], gets["K_VAE"], "your picture → latent (who it is)")
    k_model = switch(g, (cx, y0), "Krea 2 Raw? Raw : Turbo (with the identity LoRA)", gets["PASS2_RAW"], gets["PASS2_TURBO"], gets["IS_RAW"], w=390)
    patch = g.node("Krea2EditModelPatch", (cx, y0 + 140), (390, 330),
                   [("ref_boost", 1.15), ("ref_boost_a", 1.0), ("fit_mode", "fit"), ("ref_position", "aligned (trained)"), ("ref_position_a", "aligned (trained)")],
                   what="identity lock: Krea sees your picture beside the lit one")
    g.link(k_model, 0, patch, "model")
    g.link(k_src, 0, patch, "source_latent")
    g.link(gets["K_VAE"], 0, patch, "vae")
    g.link(gets["SOURCE"], 0, patch, "source_image")
    g.link(k_lat, 0, patch, "target_latent")
    k_pos = g.node("Krea2EditGroundedEncode", (cx, y0 + 510), (390, 200), [("prompt", ""), ("grounding_px", 768), ("system_prompt", "")],
                   what="reads the prompt while looking at your picture")
    g.link(gets["K_CLIP"], 0, k_pos, "clip")
    g.link(p2k, 0, k_pos, "prompt", "STRING")
    g.link(gets["SOURCE"], 0, k_pos, "image")
    k_s, k_ks = sampler(g, (dx, y0), patch, k_pos, k_lat, 14, "euler", gets, "Krea 2: re-renders the lit picture (14 steps × REFINE)")
    k_dec = decode(g, (dx, y0 + 440), k_ks, gets["K_VAE"])
    krea = [*p2s, is_portrait, p2k, k_lat, k_src, k_model, patch, k_pos, *k_s, k_dec]

    # FLUX 3 Klein: the lit picture as a reference
    ky = g.bottom(krea) + 120
    f3_enc = g.node("CLIPTextEncode", (bx, ky), (390, 160), [("text", "")], what="FLUX 3 Klein: reads the prompt")
    g.link(gets["KLEIN_CLIP"], 0, f3_enc, "clip")
    g.link(gets["PASS2_FLUX"], 0, f3_enc, "text", "STRING")
    f3_lat = encode(g, (bx, ky + 200), gets["LIT"], gets["KLEIN_VAE"], "the lit picture → latent (the start)")
    ref = g.node("ReferenceMultiLatent", (cx, ky), (390, 200), [("resolution", "keep resolution")],
                 what="Klein sees the lit picture as a reference (the face and the new light)",
                 sockets=[{"name": "positive", "type": "CONDITIONING"}, {"name": "negative", "type": "CONDITIONING", "shape": 7},
                          {"name": "vae", "type": "VAE", "shape": 7}, {"name": "images.image0", "type": "IMAGE", "shape": 7, "label": "image0"},
                          {"name": "images.image1", "type": "IMAGE", "shape": 7, "label": "image1"}])
    g.link(f3_enc, 0, ref, "positive")
    g.link(gets["KLEIN_VAE"], 0, ref, "vae")
    g.link(gets["LIT"], 0, ref, "images.image0")
    f3_s, f3_ks = sampler(g, (dx, ky), gets["KLEIN_MODEL"], ref, f3_lat, FLUX3_STEPS, FLUX3_SAMPLER, gets,
                          f"FLUX 3 Klein: re-renders the lit picture ({FLUX3_STEPS} steps × REFINE)")
    f3_dec = decode(g, (dx, ky + 440), f3_ks, gets["KLEIN_VAE"])
    klein = [f3_enc, f3_lat, ref, *f3_s, f3_dec]

    # FLUX.1 Krea dev: as the pack's FLUX workflows
    fy = g.bottom(klein) + 120
    f1_enc = g.node("CLIPTextEncode", (bx, fy), (390, 160), [("text", "")], what="FLUX.1 Krea dev: reads the prompt")
    g.link(gets["F1_CLIP"], 0, f1_enc, "clip")
    g.link(gets["PASS2_FLUX"], 0, f1_enc, "text", "STRING")
    f1_lat = encode(g, (bx, fy + 200), gets["LIT"], gets["F1_VAE"], "the lit picture → latent (the start)")
    gd = g.node("FluxGuidance", (cx, fy), (390, 90), [("guidance", 2.5)], what="guidance 2.5, as the pack's FLUX workflows")
    g.link(f1_enc, 0, gd, "conditioning")
    f1_s, f1_ks = sampler(g, (dx, fy), gets["F1_MODEL"], gd, f1_lat, 30, "euler", gets, "FLUX.1 Krea dev: re-renders the lit picture (30 steps × REFINE)")
    f1_dec = decode(g, (dx, fy + 440), f1_ks, gets["F1_VAE"])
    flux1 = [f1_enc, f1_lat, gd, *f1_s, f1_dec]

    flux = switch(g, (ex, y0), "Klein? Klein's : FLUX.1's", f3_dec, f1_dec, gets["IS_KLEIN"], w=390)
    model_out = switch(g, (ex, y0 + 140), "Krea 2? Krea's : FLUX's", k_dec, flux, gets["IS_KREA"], w=390)
    final = switch(g, (ex, y0 + 280), "RE-RENDER off? the lit picture as it is", model_out, gets["LIT"], gets["RERENDER"], w=390)
    prompt = switch(g, (ex, y0 + 420), "the prompt the MODEL gets: Krea 2 : FLUX", p2k, gets["PASS2_FLUX"], gets["IS_KREA"], w=390)
    shown = g.node("PreviewAny", (ex, y0 + 560), (390, 300), [], what="the prompt the model gets")
    g.link(prompt, 0, shown, "source")
    note = flow_note(g, x, y, ex + 390 - x, f"""The lit picture is a good guide but looks composited. The **MODEL** **re-renders** it from **REFINE** of the way (0 in the panel = the model's own value) so skin, cloth and shadows look photographed. Three paths, the switches run only the one **MODEL** picks:

- **Krea 2** (top; Turbo, or Raw with the Turbo LoRA) with the **identity lock** of *Krea2Edit*: the *Krea 2 Identity Edit* LoRA, *Model Patch* (your picture as extra tokens, boost 1.15) and *Grounded Encode*. 14 steps; REFINE **0.64–0.70** (below 0.6 Krea turns plastic). Its prompt carries the rig's light words; **DETAIL** *Portrait* adds skin and film words.
- **FLUX 3 Klein** (middle), {FLUX3_STEPS} steps: *Reference Multi Latent* shows it the **lit** picture, so the face and the new light stay (shown your original, it brought the old light back). REFINE **0.5–0.6**.
- **FLUX.1 Krea dev** (bottom), guidance 2.5, 30 steps, as the pack's FLUX workflows. No identity lock: REFINE **0.35–0.45**, above that the face changes.

**RE-RENDER off** keeps the lit picture as it is (fast, exact, a little flat).""", h=360)
    members = [note, *gets.values(), *krea, *klein, *flux1, flux, model_out, final, prompt, shown, g.set_("FINAL_IMAGE", final, 0, (ex, y0 + 900))]
    g.group(f"{num} Re-render (the MODEL)", members, G_FLOW)
    return members


def result_step(g, x, y, num):
    gets = [g.get("FINAL_IMAGE", (x, 0)), g.get("SOURCE", (x, 1140)), g.get("FINAL_IMAGE", (x, 1190))]
    save = g.node("SaveImage", (x + 270, 0), (900, 1080), [("filename_prefix", "studio-light/relit")], what="saved to output/studio-light/")
    cmp_ = g.node("ImageCompare", (x + 270, 1140), (900, 700), [], what="before / after (drag)")
    g.link(gets[0], 0, save, "images")
    g.link(gets[1], 0, cmp_, "image_a")
    g.link(gets[2], 0, cmp_, "image_b")
    g.group(f"{num} Result", gets + [save, cmp_], G_RESULT)
    return gets + [save, cmp_]


# ============================================================================
# The workflow
# ============================================================================

def relight_workflow():
    rows = [
        ("Relight or create", """**MODE**:
- **Relight my picture**: your **IMAGE** gets new studio light. A portrait works best; products and scenes work too.
- **Create from the prompt**: the model first draws your **PROMPT** with flat, shadowless light, then the rig lights it.

The example is the pack's own demo portrait (a dusk meadow). Try **edit_bone_beast.jpg** (a knight before a dragon's skeleton) or **angles_knight.jpg**, from 2-edit.""", 640,
         [("MODE", "CustomCombo", 110, combo(MODES, 0), "relight your picture or create one", [("MODE", 1)]),
          ("IMAGE", "LoadImage", 400, [("image", "studiolight_demo_portrait.jpg"), ("upload", "image")], "the picture to relight (RELIGHT)", [("IMAGE", 0)])]),
        ("The model", """**MODEL**: who draws (CREATE) and re-renders the lit picture. Same pipeline, same lights; only the last step changes. Only the one you pick is loaded.

- **Krea 2 Turbo** (the pack's recommended studio): an **identity lock** keeps the face exactly; it can grey a blue sky a little. ~2 min.
- **Krea 2 Raw**: Krea's undistilled model with the Turbo LoRA, a slightly different look.
- **FLUX 3 Klein** (default): keeps the face and the colours, the fastest (~80 s).
- **FLUX.1 Krea dev** (the pack's original FLUX workflows): no identity lock, the face can change; keep REFINE low.

Licences differ: check the one of the model you use (bottom of START HERE).""", 620,
         [("MODEL", "CustomCombo", 110, combo(MODELS, DEFAULT_MODEL), "Krea 2 Turbo or Raw, FLUX 3 Klein, FLUX.1 Krea dev", [("MODEL", 1)])]),
        ("What's in it", """**PROMPT**: what is in the picture: who, what they wear, where, the lens. **Never the light**: the rig decides it, and lighting words are removed anyway.

- **RELIGHT**: with the helper on, leave it **empty** or add what the picture can't show (a name, the kind of shot): the helper **looks at your picture** and describes it. With the helper **Off**, describe the picture yourself, for example the pack's own words for its demo portrait: *Outdoor editorial portrait of a young East Asian woman with windswept dark shoulder-length hair wearing a dark navy wool overcoat, hand raised near the collar, open meadow and dusk sky horizon in soft focus background, 85mm shallow depth of field.*
- **CREATE**: what to draw.

**SUBJECT**: ready-made subjects from *The Cartographer* (Ada, the Warden, our perfume bottle) to **CREATE**, and a studio headshot; their words are added to yours.""", 640,
         [("PROMPT", "PrimitiveStringMultiline", 200, [("value", "")], "what's in the picture (no light words); empty is fine with the helper on", None),
          ("SUBJECT", "CustomCombo", 110, combo([n for n, _ in SUBJECTS]), "adds its words to the prompt", None)]),
        ("Let it write the prompt", """**PROMPT HELPER** writes the description. For **RELIGHT** it **looks at your picture** and describes it (no light words); for **CREATE** it turns a few words into a full description.

- **Off**: your words go as typed.
- **Local** (free, private, the default): **Qwen3-VL 4B**, Krea 2's text encoder, on this GPU.
- **Qwen** (free, private): **Qwen 3.5 9B** on this GPU, a stronger writer.

Both follow **HELPER INSTRUCTIONS** (bottom row). The result shows in **② → Preview as Text**.""", 520,
         [("PROMPT_HELPER", "CustomCombo", 110, combo(HELPER_MODES, 1), "Off, Local or Qwen (both free, on this GPU)", [("PROMPT_HELPER", 1)])]),
        ("The light", f"""**LIGHTS** is the photographer's console (*StudioLight Rig*). Its **preset** is a ready-made setup: **Cinematic Film Noir** (one hard key, deep shadows), **Direct On-Camera Flash**, **Golden Hour Window** (warm, low, from the side), **High-Fashion Beauty** (soft and frontal), **Rembrandt Classic** (the triangle on the cheek). Set it to **Custom** to use the sliders below it:

- **key**, **fill**, **rim**: each light on or off, its angle around the subject (*azimuth*: 0 = from the camera, 90 = from the right, 180 = from behind), its height (*elevation*), *distance*, power (*intensity*), colour (*kelvin*: 3200 warm tungsten, 5600 daylight, 6500 cool) and *modifier* (octabox, beauty dish, Fresnel spot, hard snoot, flash, strip box).
- *ambient_intensity*: the light that fills everything; *normal_boost* and *ao_anchoring*: how strongly shapes and creases show. Leave *target_engine* on Krea 2: it only words the light for the prompt.

**OPERATION**: **Add studio light** keeps the picture's own light and adds the new one; **Replace subject light** rebuilds the light on the subject, for erasing harsh old shadows.

**STRENGTH**: how strong the new light is; **0** = the model's own ({AUTO_STRENGTH[0]} for Krea 2, {AUTO_STRENGTH[1]} for the FLUX models). **DE-LIGHT**: how much of the old light is taken out first (0–1).""", 1600,
         [("LIGHTS", "StudioLightRig", 1300, rig_widgets("Krea 2", LIGHT), "a preset, or Custom = the sliders",
           [("PROBE", 1), ("LIGHT_PROMPT", 2), ("TELEMETRY", 4)]),
          ("OPERATION", "CustomCombo", 110, combo(OPERATIONS, 0), "add to the light, or replace it", [("OPERATION", 1)]),
          ("STRENGTH", "PrimitiveFloat", 70, [("value", 0.0)], "how strong (0 = the model's own)", None),
          ("DE_LIGHT", "PrimitiveFloat", 70, [("value", 0.75)], "0–1: how much old light goes", [("DELIGHT", 0)])]),
        ("The re-render", f"""**RE-RENDER**: on = the **MODEL** redraws the lit picture so it looks photographed; off = the lit picture as it is (fast).

**REFINE**: how much it redraws (0–1); **0** = the model's own: **{AUTO_REFINE[0]}** for Krea 2 (it wants 0.64–0.70), **{AUTO_REFINE[1]}** for Klein, **{AUTO_REFINE[2]}** for FLUX.1 (above 0.45 the face changes).

**DETAIL** (Krea 2 only): *Portrait* adds natural skin and film words to the re-render prompt.""", 520,
         [("RERENDER", "PrimitiveBoolean", 70, [("value", True)], "on = the model redraws it", None),
          ("REFINE", "PrimitiveFloat", 70, [("value", 0.0)], "how much it redraws (0 = the model's own)", None),
          ("DETAIL", "CustomCombo", 110, combo(DETAILS, 0), "plain, or portrait skin (Krea 2)", [("DETAIL", 1)])]),
        ("Size and seed", """**OUTPUT SIZE**: megapixels of your picture when relighting (1.5 ≈ 1060 × 1410 for a portrait).

**CANVAS**: the shape when creating.

**SEED**: randomize = a new variation each run.""", 560,
         [("OUTPUT_SIZE", "PrimitiveFloat", 70, [("value", 1.5)], "megapixels (RELIGHT)", [("OUTPUT_MP", 0)]),
          ("CANVAS", "ResolutionSelector", 170, [("aspect_ratio", "3:4 (Portrait Standard)"), ("megapixels", 1.5), ("multiple", 16)], "the shape (CREATE)",
           [("CANVAS_W", 0), ("CANVAS_H", 1)]),
          ("SEED", "PrimitiveInt", 100, [("value", 42), ("control_after_generate", "fixed")], "same number = same result", None)])]
    return house_workflow(
        rows,
        models_hood(studio_loaders, texts=[
            ("HELPER_INSTRUCTIONS", helper_text("studio_light_helper"), "HELPER INSTRUCTIONS: what the helper is told (describe, never the light)"),
            ("PROMPT_LIBRARY", library_text(PICKERS), "PROMPT LIBRARY: one line per subject, SUBJECT · Name:: the words")]),
        [prepare_step, describe_step, start_step, read_step, lights_step, rerender_step, result_step],
        f"""# Studio light · Krea 2, FLUX 3 Klein or FLUX.1 Krea dev

Light a picture like a photographer: a **key**, a **fill** and a **rim** light placed around the subject in 3D, with real modifiers (softbox, beauty dish, Fresnel spot, strip box, flash) and colour temperatures, shadows cast through the picture's depth. Then the **MODEL** you pick re-renders it so the new light looks photographed, not painted on. **Relight your picture**, or **create** one from a prompt and light it.

It is Maciej Tajber's *ComfyUI-StudioLight*: it reads the picture as a 3D scene (surfaces, depth, colours without the old light), so the same subject takes any light without the face changing, which prompting "Rembrandt lighting" can't promise.

The example is the pack's demo portrait with **{LIGHT}**, re-rendered by FLUX 3 Klein. **All four models must be on disk** (~150 GB, `make install W=2-edit/studio-light`): ComfyUI checks every model a workflow names before it runs, even the ones not picked.

## Read it left to right
1. **CONTROL PANEL**: relight or create, the **MODEL**, what's in it, the helper, **the light** (the LIGHTS console), the re-render, size and seed.
2. **① Prepare** → **② Describe it** (the helper looks at your picture) → **③ The starting picture** (yours, or drawn flat-lit) → **④ Read the picture** (surfaces, depth, de-light, subject) → **⑤ Light it** (the lit picture) → **⑥ Re-render** (the MODEL) → **⑦ Result** (`output/studio-light/`), with before/after.

## Try the lights, then the models
Run once, then change the **LIGHTS** preset (or set it to **Custom** and move the key's *azimuth*) and run again: ④ is not redone, so each new light takes seconds before the re-render. Changing **MODEL** redoes only ⑥ (and ③ when creating).""",
        next_note="""## Next →

- **Copy the light of another picture**: **2-edit/edit**, REFERENCES *1: copy its light and colours*.
- **Change what is in the picture**: **2-edit/edit**.
- **The same subject from other angles**: **2-edit/angles**.
- **The lens and film look**: **7-finish/lens-film-finish (image)**.
- **Move it**: **4-video** (image to video).""",
        built="""## How this was built

From the four example workflows of *ComfyUI-StudioLight* v1.5 (MIT): *StudioLight Create* and *Relight* (FLUX.1 Krea [dev]), *StudioLight Krea2 Turbo* and *Raw*. Here they are **one workflow**: a **MODE** switch for relight or create (in place of the pack's mode switch, source router and live path muting) and a **MODEL** switch for the engine. Both are lazy: what isn't picked doesn't run.

Kept: *Scene Contract* (one worded for Krea 2, one for FLUX), *Marigold Normals*, *Marigold De-Light*, *De-Light Strength*, *StudioLight Rig*, *Consistent Composite*, *Pass 2 Prompt*, and for Krea 2 the *Krea2Edit* identity lock, with the author's settings (14/14 steps, CFG 1, euler/simple, REFINE 0.65, boost 1.15 for Krea; guidance 2.8 and 2.5, 30 steps for FLUX.1, whose REFINE is 0.4 here, not 0.5: at 0.5 the face changed).

Replaced: *Depth Anything V2* (comfyui_controlnet_aux) by **Depth Pro 2** (its sky mask is left out: it drew a seam along the horizon); *BiRefNet-general* (comfyui-rmbg) by core *Remove Background* with **BiRefNet v2**; the int8/fp8 models by **bf16**; *protect_far_background* off (its coarse mask drew steps in open scenes). Added: **FLUX 3 Klein** (not in the pack: Klein sees the lit picture as a reference instead of an identity LoRA), the helper that describes your picture, the Cartographer subjects.

**Try this**: OPERATION *Replace subject light* on a picture with hard sun on the face; LIGHTS *Custom*, key *azimuth* −60 and *Hard Snoot*; the same light with each MODEL; RE-RENDER off to see the rig alone.""",
        license_=LICENSE)


def build():
    return [(WORKFLOWS / "2-edit/studio-light" / FILE, house(relight_workflow(), "studio-light/relit"))]
