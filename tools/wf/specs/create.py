"""1-create: text-to-image workflows (Z-Image-Turbo, Krea 2 Turbo, FLUX 3 Klein, Ming-Image 0.2 Design)."""
from wf import G_HOOD, WORKFLOWS, hf, image_workflow

# ============================================================================
# One-pass "turbo" models (Z-Image-Turbo, Krea 2 Turbo): loaders -> encode (+ look) -> 8-step sampler -> decode
# ============================================================================

def turbo_model(m: dict):
    """The model block for a distilled text-to-image model; `m` holds its files and sampler settings."""
    def block(g, HY):
        x = 0
        unet = g.node("UNETLoader", (x, HY), (420, 90), [("unet_name", m["unet"][0]), ("weight_dtype", "default")],
                      models=hf(m["repo"], m["unet"][1], "diffusion_models"))
        clip = g.node("CLIPLoader", (x, HY + 130), (420, 110), [("clip_name", m["clip"][0]), ("type", m["clip_type"]), ("device", "default")],
                      models=hf(m["repo"], m["clip"][1], "text_encoders"))
        vae = g.node("VAELoader", (x, HY + 280), (420, 60), [("vae_name", m["vae"][0])], models=hf(m["repo"], m["vae"][1], "vae"))
        model_out = unet
        hood = [unet, clip, vae]
        if m.get("shift"):
            shift = g.node("ModelSamplingAuraFlow", (x, HY + 380), (420, 80), [("shift", m["shift"]), ("sampling", "flow")])
            g.link(unet, 0, shift, "model")
            model_out = shift
            hood.append(shift)

        x = 470
        gp, gw, gh, gs = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("PROMPT", "WIDTH", "HEIGHT", "SEED")))
        x = 730
        enc = g.node("CLIPTextEncode", (x, HY), (380, 120), [("text", "")], title="Encode prompt")
        zero = g.node("ConditioningZeroOut", (x, HY + 160), (380, 50), [], title="No negative prompt (Turbo)")
        latent = g.node(m["latent"], (x, HY + 250), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)])
        ks = g.node("KSampler", (x + 420, HY), (380, 300),
                    [("seed", 42), ("control_after_generate", "fixed"), ("steps", m["steps"]), ("cfg", 1.0), ("sampler_name", m["sampler"]),
                     ("scheduler", "simple"), ("denoise", 1.0)], title=f"Sample · {m['steps']} steps")
        decode = g.node("VAEDecode", (x + 420, HY + 340), (380, 50), [])
        # The look: find "<LOOK>:: words" in the library and add the words to the prompt
        lx, ly = 470, HY + 560
        gl = g.get("LOOK", (lx, ly + 40))
        glib = g.get("LOOKS_LIBRARY", (lx, ly + 90))
        fmt = g.node("StringFormat", (lx + 260, ly), (300, 130), [("f_string", "^{a}::[ \\t]*(.*)$")], title="Find the look's line",
                     sockets=[{"name": "values.a", "type": "*", "shape": 7, "label": "a"}, {"name": "values.b", "type": "*", "label": "b"}])
        rx = g.node("RegexExtract", (lx + 600, ly), (320, 230),
                    [("string", ""), ("regex_pattern", ""), ("mode", "First Group"), ("case_insensitive", True), ("multiline", True),
                     ("dotall", False), ("group_index", 1)], title="The look's style words")
        cat = g.node("StringConcatenate", (lx + 960, ly), (360, 170), [("string_a", ""), ("string_b", ""), ("delimiter", " ")],
                     title="Prompt + look")
        g.link(gl, 0, fmt, "values.a")
        g.link(glib, 0, rx, "string", "STRING")
        g.link(fmt, 0, rx, "regex_pattern", "STRING")
        g.link(gp, 0, cat, "string_a", "STRING")
        g.link(rx, 0, cat, "string_b", "STRING")
        s_full = g.set_("FULL_PROMPT", cat, 0, (lx + 960, ly + 200))

        g.link(clip, 0, enc, "clip")
        g.link(cat, 0, enc, "text", "STRING")
        g.link(enc, 0, zero, "conditioning")
        g.link(gw, 0, latent, "width", "INT")
        g.link(gh, 0, latent, "height", "INT")
        g.link(model_out, 0, ks, "model")
        g.link(enc, 0, ks, "positive")
        g.link(zero, 0, ks, "negative")
        g.link(latent, 0, ks, "latent_image")
        g.link(gs, 0, ks, "seed", "INT")
        g.link(ks, 0, decode, "samples")
        g.link(vae, 0, decode, "vae")
        s_img = g.set_("IMAGE", decode, 0, (x + 420, HY + 430))
        g.group(f"Model · {m['name']} ({m['steps']} steps)",
                hood + [gp, gw, gh, gs, enc, zero, latent, ks, decode, s_img, gl, glib, fmt, rx, cat, s_full], G_HOOD)
    return block


zimage_model = turbo_model({
    "name": "Z-Image-Turbo", "repo": "Comfy-Org/z_image_turbo",
    "unet": ("z_image_turbo_int8_convrot.safetensors", "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors"),
    "clip": ("qwen_3_4b_fp8_mixed.safetensors", "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors"), "clip_type": "lumina2",
    "vae": ("ae.safetensors", "split_files/vae/ae.safetensors"),
    "shift": 3.0, "latent": "EmptySD3LatentImage", "steps": 8, "sampler": "res_multistep",
})

krea2_model = turbo_model({
    "name": "Krea 2 Turbo", "repo": "Comfy-Org/Krea-2",
    "unet": ("krea2_turbo_int8_convrot.safetensors", "diffusion_models/krea2_turbo_int8_convrot.safetensors"),
    "clip": ("qwen3vl_4b_fp8_scaled.safetensors", "text_encoders/qwen3vl_4b_fp8_scaled.safetensors"), "clip_type": "krea2",
    "vae": ("qwen_image_vae.safetensors", "vae/qwen_image_vae.safetensors"),
    "shift": None, "latent": "EmptyLatentImage", "steps": 8, "sampler": "euler",
})


flux3_model = turbo_model({
    "name": "FLUX 3 Klein", "repo": "black-forest-labs/flux-3-image-klein-comfy",
    "unet": ("flux3-image-klein-int8-convrot.safetensors", "diffusion_models/flux3-image-klein-int8-convrot.safetensors"),
    "clip": ("qwen3vl_4b_int8_convrot.safetensors", "text_encoders/qwen3vl_4b_int8_convrot.safetensors"), "clip_type": "flux3",
    "vae": ("flux2-vae.safetensors", "vae/flux2-vae.safetensors"),
    "shift": None, "latent": "EmptyFlux2LatentImage", "steps": 15, "sampler": "er_sde",
})

ZIMAGE = {
    "file": WORKFLOWS / "1-create/zimage/Image Generation (Z-Image-Turbo).json",
    "prefix": "z-image/image",
    "megapixels": 1.0,
    "multiple": 16,
    "best_default": True,
    "aspect": "16:9 (Widescreen)",
    "model": zimage_model,
    "license": "Apache 2.0 (Z-Image-Turbo, SeedVR2), BSD-3 (RealESRGAN).",
    "built_note": """## How this was built

Started from ComfyUI's template **Z-Image-Turbo Int8: Text to Image** (Workflow → Browse Templates → Image). Same model nodes, reorganised and taught:

- **UNETLoader**: the diffusion model, the part that draws.
- **CLIPLoader**: the text encoder (a small Qwen language model): turns your words into numbers the model understands.
- **VAELoader**: the VAE: converts between pixels and the model's compressed *latent* space.
- **ModelSamplingAuraFlow** (shift 3): how the 8 steps are spread between big shapes and fine detail.
- **Prompt + look**: *Format Text* builds a search pattern from the LOOK name, *Extract Text* pulls that look's line from the library, *Concatenate* appends it to your prompt.
- **Encode → KSampler → VAE Decode**: the diffusion loop. Start from random noise in latent space (EmptySD3LatentImage, at your size), remove noise in 8 steps guided by the prompt, decode to pixels. *ConditioningZeroOut* is the empty negative prompt Turbo models want.
- **Upscale group**: RealESRGAN (Fast) or SeedVR2 (Best), chosen by two lazy switches.

**Try this** (with SEED fixed, so only one thing changes): KSampler **steps** 8 → 4 (faster, rougher) or 12; **sampler_name** res_multistep → euler; shift 3 → 6.""",
    "next_note": """## Next →

- **Change something in it** (add, replace, remove): **2-edit/edit**. In its Load Image (from Outputs), pick `z-image/…`.
- **Same subject, other angles**: **2-edit/angles**.
- **VFX passes** (depth, normals, lines, pose, masks): **3-passes/passes**.
- **More realistic people**: **1-create/krea2**. **Posters and text**: **1-create/ming**.

Results are saved to `output/z-image/` on the ComfyUI machine.""",
    "prompt": "A lone woman in a long rain-soaked trench coat stands at the edge of a rooftop at night, looking out over a vast "
              "futuristic city. A colossal airship drifts through low clouds above the skyline, its searchlights cutting through the rain. "
              "Below, endless streets glow with signs and traffic. She holds a small red umbrella, the only warm color in the scene. "
              "Wide shot, the figure small in the frame, wind pulling at her coat.",
    "looks": [
        ("Cinematic", "Cinematic film still from a big-budget feature film, shot on 35mm film with an anamorphic lens, high dynamic range "
                      "with rich contrast, warm practical lights glowing against a cool blue ambience, volumetric light shafts through haze, "
                      "glistening reflective surfaces, horizontal anamorphic lens flares, soft halation around highlights, shallow depth of field, "
                      "deep but detailed shadows, subtle film grain, epic, carefully composed frame."),
        ("Photoreal", "Natural photograph taken with a full-frame camera and a 50mm lens, soft natural light, true-to-life colors, "
                      "realistic textures and materials, accurate reflections and shadows, no retouching, no stylization, documentary photography."),
        ("Neon Noir", "Neon noir: rain-soaked night, wet asphalt mirroring magenta and cyan neon signs, volumetric fog, hard rim light "
                      "outlining the subject, deep inky blacks, moody cyberpunk atmosphere, shot on a 50mm lens at f/1.4 with creamy bokeh, "
                      "fine film grain, high contrast."),
        ("Golden Hour Epic", "Golden hour epic: low sun backlighting with a warm lens flare, long shadows, glowing dust particles in the air, "
                             "rich amber light against a soft blue sky, sweeping wide establishing shot, grand sense of scale, "
                             "shot on Kodak Vision3 500T film, gentle grain."),
        ("Moody Thriller", "Moody psychological thriller look: desaturated green and yellow palette, low-key lighting, cold fluorescent "
                           "practicals, crushed blacks, precise symmetrical composition, quiet tension, crisp digital cinema sharpness."),
        ("Sci-Fi Epic", "Grand science fiction epic: colossal brutalist architecture, tiny human figures for scale, hazy dusty atmosphere, "
                        "monochrome sand and concrete tones with a single warm accent light, IMAX large-format clarity, minimalist composition."),
        ("Dark Fantasy", "Dark fantasy film still: moonlight and candlelight, drifting mist, ornate weathered textures, deep crimson and "
                         "cold blue palette, volumetric god rays, painterly detail, high contrast, mythic atmosphere."),
        ("70s Film", "1970s film look: Kodachrome colors, warm faded highlights, soft focus at the edges, visible film grain, slight "
                     "vignette, natural window light, nostalgic candid moment."),
        ("Black & White Noir", "Black and white film noir: high-contrast monochrome, venetian blind shadows across the scene, hard key light, "
                               "smoky haze, 1940s detective film mood, deep blacks, fine silver grain."),
        ("None", ""),
    ],
    "look_note": """**LOOK** gives the image a style, so the PROMPT only has to say **what** is in the shot.

The look's words (camera, lens, lighting, color grade, film grain) are added to the end of your prompt. **Prompt sent to the model**, next to the result, shows the full text after each run.

- **Cinematic** (default): big-budget film still, anamorphic lens, warm lights against cool blue, light shafts through haze.
- **Photoreal**: looks like a real, unedited photo (portraits, street, products).
- **Neon Noir**, **Golden Hour Epic**, **Moody Thriller**, **Sci-Fi Epic**, **Dark Fantasy**, **70s Film**, **Black & White Noir**.
- **None**: only your prompt.

**Your own look:** add a line to **LOOKS LIBRARY** as `Name:: the style words`, then type the same **Name** into the empty option field at the bottom of **LOOK** (a new empty one appears each time). Use plain names: letters, numbers, spaces, & and -.""",
    "start_note": """# Image Generation · Z-Image-Turbo

Images from a text description, with a **cinematic look** by default: film stills, portraits, landscapes, products, concept art. **Z-Image-Turbo** (Alibaba, Apache 2.0, fine for client work) needs only 8 steps: about **2 seconds** per image on the RTX 3090 (10 s on the first run while it loads).

## How to use it

Go through the blue groups from top to bottom. The **green nodes** are the only ones you change.

1. **Describe the image** in **PROMPT**: what's in the shot.
2. **Pick a look**: Cinematic, Photoreal, Neon Noir, Golden Hour Epic, ... (or None).
3. **Pick the size**: widescreen 16:9 by default, 21:9 for the ultra-wide cinema frame.
4. **Variations**: leave **SEED** on randomize for a new image every run.
5. **Upscale** (optional): flip **UPSCALE** on for a bigger, sharper final image.
6. Press **Run** (top right, or Ctrl+Enter). The image appears in **RESULT** and is saved to `output/z-image/`.

## A good routine

1. UPSCALE **off**: press Run a few times until you get one you like.
2. Set **SEED** to **fixed** (so that image stays).
3. UPSCALE **on**: press Run again, only the upscale runs (a few seconds).
4. Compare in **Before / after**.

The grey groups at the bottom are the machinery: no need to touch them.""",
    "prompt_note": """Describe the **shot**: **who or what**, **doing what**, **where**, and how it's framed. The **LOOK** below adds the camera, lighting and color grade.

- Full sentences work best; long and specific beats short.
- Framing words make it cinematic: *wide shot, close-up, low angle, over the shoulder, the figure small in the frame*.
- One striking detail goes a long way: *a red umbrella, the only warm color in the scene*.
- Text in the image: put it in quotes, e.g. a sign that reads **"OPEN"**.
- No negative prompt here: Turbo ignores it. To avoid something, describe what you want instead.""",
    "size_note": """**aspect_ratio** is the shape. **16:9 (Widescreen)** is the default film frame; **21:9 (Ultrawide)** is the wide cinema frame; square and portrait work too.

**megapixels** is how big. **1.0** (about 1024 × 1024) is the sweet spot: fast and sharp. Up to **2.0** works for more detail; above that the model starts repeating things.

For a bigger final image, keep 1.0 and use **④ Upscale** instead.

The table shows the exact pixel size each shape gives at 1 MP (Z-Image needs multiples of 16, so it rounds).""",
    "upscale_note": """**UPSCALE** on makes the final image bigger. Off = the image as generated (use it while exploring).

**BEST QUALITY** picks the upscaler:

- **on** (default): SeedVR2, an AI upscaler that adds real detail (skin, hair, fabric, small text). About 6–8 s at 2×.
- **off**: RealESRGAN, about 4 s. Clean and sharp, but it can't add detail that isn't there.

**UPSCALE BY** is how many times bigger: **2** turns 1024 × 1024 into 2048 × 2048. **1.5** to **4** all work; SeedVR2 above 2× takes much longer.""",
}


# ============================================================================
# Ming-Image 0.2 Design
# ============================================================================

def ming_model(g, HY):
    x = 0
    unet = g.node("UNETLoader", (x, HY), (440, 90), [("unet_name", "ming_image_0.2_design_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf("Comfy-Org/Ming-Image", "diffusion_models/ming_image_0.2_design_int8_convrot.safetensors", "diffusion_models"))
    clip = g.node("CLIPLoader", (x, HY + 130), (440, 110),
                  [("clip_name", "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  models=hf("Comfy-Org/Ming-Image", "text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, HY + 280), (440, 60), [("vae_name", "ming_image_vae_bf16.safetensors")],
                 models=hf("Comfy-Org/Ming-Image", "vae/ming_image_vae_bf16.safetensors", "vae"))
    attn = g.node("ModelAttentionBackend", (x, HY + 380), (440, 80), [("attention", "comfy kitchen attention")])
    g.link(unet, 0, attn, "model")

    x = 490
    gp, gw, gh, gs = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("PROMPT", "WIDTH", "HEIGHT", "SEED")))
    x = 750
    enc = g.node("CLIPTextEncode", (x, HY), (340, 120), [("text", "")], title="Encode prompt")
    shift = g.node("ModelSamplingFlux", (x, HY + 160), (340, 160), [("max_shift", 1.15), ("base_shift", 0.5), ("width", 1536), ("height", 1536)])
    latent = g.node("EmptyLatentImage", (x, HY + 360), (340, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)])
    sched = g.node("BasicScheduler", (x + 380, HY), (320, 130), [("scheduler", "simple"), ("steps", 12), ("denoise", 1.0)], title="Schedule · 12 steps")
    guider = g.node("BasicGuider", (x + 380, HY + 170), (320, 70), [])
    sampler = g.node("KSamplerSelect", (x + 380, HY + 280), (320, 60), [("sampler_name", "euler")])
    noise = g.node("RandomNoise", (x + 380, HY + 380), (320, 90), [("noise_seed", 42), ("control_after_generate", "fixed")])
    sca = g.node("SamplerCustomAdvanced", (x + 740, HY), (300, 140), [], title="Sample")
    decode = g.node("VAEDecode", (x + 740, HY + 180), (300, 50), [])
    g.link(clip, 0, enc, "clip")
    g.link(gp, 0, enc, "text", "STRING")
    g.link(attn, 0, shift, "model")
    g.link(gw, 0, shift, "width", "INT")
    g.link(gh, 0, shift, "height", "INT")
    g.link(gw, 0, latent, "width", "INT")
    g.link(gh, 0, latent, "height", "INT")
    g.link(shift, 0, sched, "model")
    g.link(shift, 0, guider, "model")
    g.link(enc, 0, guider, "conditioning")
    g.link(gs, 0, noise, "noise_seed", "INT")
    g.link(noise, 0, sca, "noise")
    g.link(guider, 0, sca, "guider")
    g.link(sampler, 0, sca, "sampler")
    g.link(sched, 0, sca, "sigmas")
    g.link(latent, 0, sca, "latent_image")
    g.link(sca, 0, decode, "samples")
    g.link(vae, 0, decode, "vae")
    s_img = g.set_("IMAGE", decode, 0, (x + 740, HY + 280))
    g.group("Model · Ming-Image 0.2 Design (12 steps)",
            [unet, clip, vae, attn, gp, gw, gh, gs, enc, shift, latent, sched, guider, sampler, noise, sca, decode, s_img], G_HOOD)


MING = {
    "file": WORKFLOWS / "1-create/ming/Design Image (Ming-Image 0.2).json",
    "prefix": "ming-image/design",
    "megapixels": 2.0,
    "multiple": 16,
    "best_default": False,
    "model": ming_model,
    "license": "MIT (Ming-Image), Apache 2.0 (SeedVR2), BSD-3 (RealESRGAN).",
    "built_note": """## How this was built

Started from ComfyUI's template **Ming Image 0.1 Design: Text to Image**, upgraded to the 0.2 model files and unpacked from its subgraph so every node is visible:

- **UNETLoader → ModelAttentionBackend**: the 6B design model, with *comfy kitchen* int8 attention (faster on NVIDIA).
- **CLIPLoader** (Ling mini 2.0, 19.5 GB): Ming's text model. It reads long layout briefs, which is why quoted text comes out exact.
- **ModelSamplingFlux**: shifts the noise schedule by image size, so big canvases keep a coherent layout.
- **BasicScheduler → SamplerCustomAdvanced**: the "custom sampling" version of KSampler: noise (RandomNoise), guider (BasicGuider, no negative prompt), sampler (euler) and sigmas (12 steps) are separate nodes you can swap.
- **VAEDecode**: latent → pixels, with a real alpha channel.

Left out from the template: its optional prompt enhancer (a 16 GB Qwen model that rewrites your prompt). Write detailed prompts instead, or ask an LLM to expand them.

**Try this**: steps 12 → 20 in *Schedule*; aspect 9:16 for a phone poster; a prompt starting `RGBA, 4-channel, transparent background` for a sticker.""",
    "next_note": """## Next →

- **Fix or replace a detail** in the design: **2-edit/edit** (Masked mode: paint only that area).
- **Photos for inside the design**: **1-create/krea2**.
- **Bigger for print**: switch UPSCALE on here, or **7-finish/upscale**.

Results are saved to `output/ming-image/`.""",
    "prompt": "A minimalist poster for a jazz night, portrait layout, deep navy background with fine paper grain. "
              "Top: the headline \"BLUE HOUR SESSIONS\" in large cream condensed serif capitals, letter-spaced. "
              "Middle: a flat vector illustration of a saxophone player in silhouette, drawn with thick coral and mustard strokes, a big pale yellow moon behind him. "
              "Bottom: three lines of small cream sans-serif text: \"FRIDAY 12 DECEMBER\", \"DOORS 20:00 · LIVE FROM 21:00\", \"THE HARBOUR ROOM, LISBON\". "
              "Clean grid, generous margins, mid-century print style, crisp legible type, no gradients.",
    "start_note": """# Design Image · Ming-Image 0.2 Design

For **design work**: posters, flyers, social posts, UI screens, infographics, packaging, anything with **text and layout**. **Ming-Image 0.2 Design** (Ant Group, MIT license, fine for client work) is the #1 open-weights image model (Artificial Analysis, Nov 2026) and the best at rendering exact text. About **20 seconds** per 2 MP design on the RTX 3090.

For everyday photos, **Image Generation (Z-Image-Turbo)** is much faster.

## How to use it

Go through the blue groups from top to bottom. The **green nodes** are the only ones you change.

1. **Describe the design** in **PROMPT**, section by section, with every text in quotes.
2. **Pick the size**: shape and megapixels (2 MP default).
3. **Variations**: leave **SEED** on randomize for a new design every run.
4. **Upscale** (optional): flip **UPSCALE** on for print or large screens.
5. Press **Run**. The result appears in **RESULT** and is saved to `output/ming-image/`.

The first run of a session takes longer: the 19.5 GB text model loads from disk, then moves out of the GPU to make room for the image model.

Same routine as the photo workflow: explore with UPSCALE off, set SEED to **fixed** on the one you like, then switch UPSCALE on.""",
    "prompt_note": """Ming reads a prompt like a **design brief**. Describe the layout **top to bottom**, one section per sentence:

- **Canvas**: format, background, overall style (*mid-century print, Swiss grid, flat vector, glassmorphism UI*).
- **Each section**: where it is (*top, left column, footer*), what's in it, colours.
- **Every text** in quotes, exactly as it should appear: **"SUMMER SALE -40%"**. Ming copies it letter by letter.
- Name colours and type: *cream condensed serif capitals, coral, navy*.

**Transparent background** (for logos, stickers, cut-outs): start the prompt with `RGBA, 4-channel, transparent background`.""",
    "size_note": """**aspect_ratio** is the shape: square for social, portrait for posters, widescreen for banners and web pages.

**megapixels** is how big. **2.0** is the default: text stays crisp. **4.0** (2048 × 2048) is Ming's best quality but about twice as slow. **1.0** is the quick draft size.

The table shows the exact pixel size each shape gives at 2 MP.""",
    "upscale_note": """**UPSCALE** on makes the final design bigger, for print or large screens. Off = as generated.

**BEST QUALITY** picks the upscaler:

- **off** (default): RealESRGAN, about 10 s. Clean and sharp: the best choice for flat graphics and text.
- **on**: SeedVR2, an AI upscaler that adds detail. Great when the design contains photos; on flat colours and small type, off is often cleaner.

**UPSCALE BY**: **2** turns 1456 × 1456 into 2912 × 2912.""",
}



KREA2 = dict(ZIMAGE)
KREA2.update({
    "file": WORKFLOWS / "1-create/krea2/Photo (Krea 2 Turbo).json",
    "prefix": "krea2/photo",
    "model": krea2_model,
    "aspect": "3:2 (Photo)",
    "best_default": True,
    "looks": [look for look in ZIMAGE["looks"] if look[0] == "Photoreal"] + [look for look in ZIMAGE["looks"] if look[0] != "Photoreal"],
    "prompt": "Candid street photo of a young woman laughing while she waits at a crosswalk in Tokyo on a rainy afternoon, holding "
              "a clear umbrella, people and traffic blurred behind her, reflections on the wet pavement.",
    "license": "Krea 2 Community License (free commercial use under $1M yearly revenue, with content filtering), Apache 2.0 (SeedVR2).",
    "start_note": """# Photo · Krea 2 Turbo

The most **realistic** images in the library: people, streets, products, food, places. In our side-by-side test against Z-Image-Turbo, Krea 2 gave natural skin and light where Z-Image over-sharpens. About **8 seconds** per image on the RTX 3090.

## How to use it

Go through the blue groups from top to bottom. The **green nodes** are the only ones you change.

1. **Describe the shot** in **PROMPT**: who, doing what, where, how it's framed.
2. **Pick a look**: **Photoreal** (default) for a real unedited photo, or a cinematic look.
3. **Pick the size**: 3:2 photo by default.
4. **Variations**: SEED on randomize for a new image every run.
5. **Upscale** (optional), then **Run**. Saved to `output/krea2/`.

Same routine as the other image workflows: explore with UPSCALE off, set SEED to **fixed** on the one you like, then switch UPSCALE on.""",
    "built_note": """## How this was built

Started from ComfyUI's template **Krea-2 Int8: Text to Image**, with the same layout as *Image Generation (Z-Image-Turbo)*: both are 8-step distilled models, so the machinery is one shared block with different files:

- **UNETLoader**: Krea 2 Turbo (12B, int8).
- **CLIPLoader** (type *krea2*): a Qwen3-VL 4B vision-language model as the text encoder.
- **VAELoader**: the Qwen-Image VAE.
- **KSampler**: 8 steps, euler, CFG 1; *ConditioningZeroOut* as the empty negative.
- No *ModelSamplingAuraFlow*: Krea 2 uses its default noise schedule.

Left out from the template: its prompt refiner (the text encoder rewriting your prompt) and the *darkbrush* style LoRA.

**Try this**: compare the same prompt and SEED here and in Z-Image; LOOK **None** vs **Photoreal**; steps 8 → 12.""",
})

FLUX3 = dict(KREA2)
FLUX3.update({
    "file": WORKFLOWS / "1-create/flux3/Photo (FLUX 3 Klein).json",
    "prefix": "flux3/photo",
    "model": flux3_model,
    "prompt": "Close-up portrait of a 60-year-old Portuguese fisherman with deep wrinkles, sun-weathered skin and grey stubble, wearing a "
              "worn navy wool sweater, standing on a harbor at overcast midday. He looks straight into the camera with a slight, tired smile. "
              "Soft daylight, the background softly out of focus.",
    "license": "FLUX.3 [klein] license (Black Forest Labs; check the model card before commercial use), Apache 2.0 (SeedVR2).",
    "start_note": """# Photo · FLUX 3 Klein

The **most detailed** photos in the library: real skin (pores, sun damage, stubble), wet streets with true reflections, hard sunlight on products. It won our realism test against Krea 2, Qwen Image 2.1 Turbo and Z-Image, at about **5 seconds** per image on the RTX 3090.

## How to use it

Go through the blue groups from top to bottom. The **green nodes** are the only ones you change.

1. **Describe the shot** in **PROMPT**: who, doing what, where, the light, how it's framed.
2. **Pick a look**: **Photoreal** (default) for a real unedited photo, or a cinematic look.
3. **Pick the size**: 3:2 photo by default.
4. **Variations**: SEED on randomize for a new image every run.
5. **Upscale** (optional), then **Run**. Saved to `output/flux3/`.

Same routine as the other image workflows: explore with UPSCALE off, set SEED to **fixed** on the one you like, then switch UPSCALE on.""",
    "built_note": """## How this was built

Started from ComfyUI's template **FLUX.3 [klein] distilled: Text to Image**, in the same layout as the Krea 2 and Z-Image workflows (one shared block, different files):

- **UNETLoader**: FLUX 3 Klein (int8).
- **CLIPLoader** (type *flux3*): a Qwen3-VL 4B vision-language model as the text encoder.
- **VAELoader**: the FLUX 2 VAE; **EmptyFlux2LatentImage** makes the starting noise in its latent space.
- **KSampler**: 15 steps, *er_sde*, CFG 1, so the negative prompt does nothing and is zeroed.

Left out from the template: the prompt upsampler (a 9B language model that rewrites short prompts into long captions) and the layout boxes.

**The bake-off** (same prompts and seeds, 3:2, ~1 MP): FLUX 3 Klein had the most skin detail and the best reflections and hard shadows; Qwen 2.1 Turbo followed the light most faithfully but smoothed faces; Krea 2 is close; Z-Image added a person to a product shot. FLUX tends to warm skin a little (add *neutral colour, no orange skin* if you see it) and sometimes folds the skin under the chin oddly: a new SEED fixes it.

**Try this**: the same prompt and SEED here and in Krea 2; steps 15 → 8 (faster) or 25; sampler *er_sde* → *euler*.""",
})

WORKFLOW_SPECS = [ZIMAGE, MING, KREA2, FLUX3]


def build():
    return [(spec["file"], image_workflow(spec)) for spec in WORKFLOW_SPECS]
