"""11-3d/material: a texture picture (or one MiniMax H3 Image paints from words) → the PBR maps of a material, with Comfy Tatami:
five LoRAs on Qwen Edit 2509, one deterministic step each. After ComfyUI's templates image_tatami_i2mat and image_tatami_t2mat."""
from blocks import body_step, combo, helper_loader, helper_row, helper_text, house_workflow, library_text, models_hood, picker_rows, prompt_step
from specs.image3d import switch
from specs.mattes import shader
from wf import G_RESULT, WORKFLOWS, hf

TAT, H3I, H3 = "Comfy-Org/Comfy-Tatami", "Comfy-Org/MiniMax-H3-Image", "Comfy-Org/MiniMax-H3"
MODES = ["From my picture", "Create the texture first"]
NORMALS = ["OpenGL (Blender, Unity, Godot)", "DirectX (Unreal)"]
M2 = [{"name": f"values.{c}", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": c} for c in "ab"]
STR = [{"name": "values.a", "type": "*", "shape": 7, "label": "a"}]
MATERIALS = [
    ("Your own words only", ""),
    ("Dragon hide (scales)", "the hide of an ancient black dragon: overlapping keeled scales 4 to 8 cm long in staggered rows, all pointing down, charcoal black with deep "
     "oxblood red in the gaps, each scale with a raised central ridge and worn paler edges, old scratches and a few chipped tips, semi-matte horn"),
    ("Cooled lava (cracked basalt)", "a crust of cooled lava: irregular black basalt plates 10 to 30 cm wide, rough and pitted with tiny bubbles, split by deep winding cracks "
     "with dull rust-orange stone inside, grey ash in the hollows, dry and matte"),
    ("Drowned hall floor (wet slabs)", "the floor of a drowned throne hall: worn dark slate slabs 30 to 50 cm wide, chipped and cracked, a thin film of water making them shiny, green moss and "
     "small bones and silt packed into the joints"),
    ("Wall of bones", "an ossuary wall of old bones packed tightly together: ends of long bones, ribs and small fragments 3 to 10 cm across, ivory and pale brown, hairline "
     "cracks, dark earth in the gaps, dry and matte"),
    ("Gate timber (burnt planks)", "charred oak planks 12 cm wide laid side by side, black cracked charcoal skin in small blocks, brown raw wood where it has chipped away, iron-stained nail "
     "holes, dark gaps between the boards, dry and rough"),
]
PICKERS = [("MATERIAL", MATERIALS, 1)]
FRAME = "Seamless tileable texture, flat top-down orthographic view of {a}. Even soft lighting, no vignette, no perspective, photorealistic, highly detailed."

# (key, LoRA, task whose VAE and embedding it uses, post-process, what)
MAPS = [("BASECOLOR", "basecolor", "albedo", "albedo", "the colour, with no light or shadow"),
        ("ROUGHNESS", "roughness", "albedo", None, "matte (white) or shiny (black)"),
        ("NORMAL", "normal", "normals", "normals", "which way each point faces"),
        ("HEIGHT", "height", "depth", "depth", "high (white) or deep (black)"),
        ("AO", "ao", "depth", None, "where light barely reaches")]
VAES = {"albedo": "marigold_v2_albedo_vae", "normals": "marigold_v2_normals_vae", "depth": "marigold_v2_depth_log_stage2_vae"}

HEAD = """#version 300 es
precision highp float;
"""
FLIP_GLSL = HEAD + """// Unreal reads the green channel upside down
uniform sampler2D u_image0;   // the normal map (OpenGL)
uniform int u_int0;           // 0 = OpenGL, 1 = DirectX
in vec2 v_texCoord;
layout(location = 0) out vec4 fragColor0;
void main() {
    vec3 n = texture(u_image0, v_texCoord).rgb;
    if (u_int0 == 1) n.g = 1.0 - n.g;
    fragColor0 = vec4(n, 1.0);
}
"""
ORM_GLSL = HEAD + """// One picture for game engines: red = ambient occlusion, green = roughness, blue = metal (none)
uniform sampler2D u_image0;   // ambient occlusion
uniform sampler2D u_image1;   // roughness
in vec2 v_texCoord;
layout(location = 0) out vec4 fragColor0;
void main() {
    fragColor0 = vec4(texture(u_image0, v_texCoord).r, texture(u_image1, v_texCoord).r, 0.0, 1.0);
}
"""
BALL_GLSL = HEAD + """// A lit ball wearing the material: a quick check, not a render
uniform sampler2D u_image0;   // base color
uniform sampler2D u_image1;   // normal (OpenGL)
uniform sampler2D u_image2;   // roughness
uniform sampler2D u_image3;   // ambient occlusion
in vec2 v_texCoord;
layout(location = 0) out vec4 fragColor0;
const float PI = 3.14159265;

vec3 light(vec3 n, vec3 v, vec3 l, vec3 col, vec3 base, float rough) {
    vec3 h = normalize(v + l);
    float nl = max(dot(n, l), 0.0), nv = max(dot(n, v), 0.05), nh = max(dot(n, h), 0.0), a = max(rough * rough, 0.02);
    float a2 = a * a, q = nh * nh * (a2 - 1.0) + 1.0, k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float d = a2 / (PI * q * q), g = 1.0 / (4.0 * (nl * (1.0 - k) + k) * (nv * (1.0 - k) + k));
    float f = 0.04 + 0.96 * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    return (base / PI * (1.0 - f) + d * g * f) * nl * col;
}

vec3 shade(vec2 uv) {
    vec2 p = (uv * 2.0 - 1.0) * 1.12;
    float r2 = dot(p, p);
    if (r2 > 1.0) return vec3(0.03) * (1.4 - 0.5 * length(uv - 0.5));
    vec3 N = vec3(p, sqrt(1.0 - r2)), V = vec3(0.0, 0.0, 1.0);
    vec2 t = vec2(atan(N.x, N.z), asin(N.y)) / PI * 1.6 + 0.5;
    vec2 dx = vec2(0.0008, 0.0);
    vec3 m = texture(u_image1, fract(t)).rgb * 2.0 - 1.0;
    vec3 T = normalize(vec3(N.z, 0.0, -N.x)), B = cross(N, T);
    vec3 n = normalize(T * m.x + B * m.y + N * max(m.z, 0.05));
    vec3 base = pow(texture(u_image0, fract(t)).rgb, vec3(2.2));
    float rough = texture(u_image2, fract(t)).r, ao = texture(u_image3, fract(t)).r;
    vec3 c = light(n, V, normalize(vec3(-0.7, 0.8, 0.6)), vec3(5.2, 4.8, 4.2), base, rough);
    c += light(n, V, normalize(vec3(0.9, 0.1, 0.35)), vec3(0.8, 1.0, 1.5), base, rough);
    c += base * ao * mix(vec3(0.10, 0.09, 0.08), vec3(0.24, 0.27, 0.32), n.y * 0.5 + 0.5);
    return c;
}

void main() {
    vec3 c = vec3(0.0);
    vec2 px = 1.0 / vec2(1024.0);
    for (int i = 0; i < 9; i++) c += shade(v_texCoord + (vec2(float(i % 3), float(i / 3)) - 1.0) / 3.0 * px);
    c /= 9.0;
    fragColor0 = vec4(pow(c / (c + 0.75) * 1.35, vec3(1.0 / 2.2)), 1.0);
}
"""


def loaders(g, x, y):
    base = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "qwen_image_edit_2509_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads Qwen Edit 2509 (int8), Tatami's base", models=hf(TAT, "diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors", "diffusion_models"))
    out = [base, g.set_("TATAMI_BASE", base, 0, (x + 470, y + 10))]
    for i, (task, file) in enumerate(VAES.items()):
        v = g.node("VAELoader", (x, y + 140 + i * 230), (440, 60), [("vae_name", f"{file}.safetensors")], what=f"Marigold's {task} VAE",
                   models=hf(TAT, f"vae/{file}.safetensors", "vae"))
        c = g.node("ConditioningLoader", (x, y + 250 + i * 230), (440, 60), [("conditioning_name", f"marigold_v2_{task}_conditioning.safetensors")],
                   what=f"the {task} instruction, ready made", models=hf(TAT, f"embeddings/marigold_v2_{task}_conditioning.safetensors", "embeddings"))
        out += [v, c, g.set_(f"{task.upper()}_VAE", v, 0, (x + 470, y + 150 + i * 230)), g.set_(f"{task.upper()}_TASK", c, 0, (x + 470, y + 260 + i * 230))]
    x2 = x + 760
    unet = g.node("UNETLoader", (x2, y), (440, 90), [("unet_name", "minimax_h3_image_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads MiniMax H3 Image (CREATE only)", models=hf(H3I, "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", "diffusion_models"))
    clip = g.node("CLIPLoader", (x2, y + 140), (440, 110), [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
                  what="its text model (CREATE only)", models=hf(H3, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x2, y + 300), (440, 60), [("vae_name", "minimax_h3_image_vae_fp16.safetensors")], what="its VAE (CREATE only)",
                 models=hf(H3I, "vae/minimax_h3_image_vae_fp16.safetensors", "vae"))
    out += [unet, clip, vae, g.set_("PAINT_MODEL", unet, 0, (x2 + 470, y + 10)), g.set_("PAINT_CLIP", clip, 0, (x2 + 470, y + 150)), g.set_("PAINT_VAE", vae, 0, (x2 + 470, y + 310))]
    return out + helper_loader(g, x2, y + 440)


def texture_body(g, x, y, gets):
    fmt = g.node("StringFormat", (x, y), (380, 190), [("f_string", FRAME)], what="your material, as a flat seamless texture", sockets=STR)
    cond = g.node("MiniMaxH3ImageConditioning", (x, y + 240), (380, 180), [("prompt", ""), ("width", 2048), ("height", 2048)], what="CREATE: a 2048 square",
                  sockets=[{"name": "clip", "type": "CLIP"}])
    zero = g.node("ConditioningZeroOut", (x, y + 470), (380, 50), [], what="empty negative")
    tile = g.node("SeamlessTiling", (x + 430, y), (360, 90), [("tile_x", True), ("tile_y", True)], what="its edges join up")
    tvae = g.node("SeamlessTilingVAE", (x + 430, y + 140), (360, 90), [("tile_x", True), ("tile_y", True)], what="also when it's decoded")
    ks = g.node("KSampler", (x + 430, y + 280), (360, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", 6), ("cfg", 1.0), ("sampler_name", "euler"),
                                                            ("scheduler", "simple"), ("denoise", 1.0)], what="paints it (6 steps)")
    dec = g.node("VAEDecode", (x + 430, y + 630), (360, 50), [], what="latent → pixels")
    is_c = g.node("ComfyMathExpression", (x + 840, y), (360, 130), [("expression", "a == 1")], what="CREATE the texture first?", sockets=M2[:1])
    seam = g.node("ComfyMathExpression", (x + 840, y + 180), (360, 130), [("expression", "a == 1 or b")], what="do the edges join? (always, when created)", sockets=M2)
    g.link(gets["MODE"], 0, is_c, "values.a", "INT")
    g.link(gets["MODE"], 0, seam, "values.a", "INT")
    g.link(gets["TILES"], 0, seam, "values.b", "BOOLEAN")
    src = switch(g, (x + 840, y + 360), "CREATE? the painted one : your picture", dec, gets["PICTURE"], is_c, when_slot=2)
    fit = g.node("ImageScaleToTotalPixels", (x + 840, y + 510), (360, 110), [("upscale_method", "lanczos"), ("megapixels", 4.0), ("resolution_steps", 32)], what="to SIZE")
    show = g.node("PreviewImage", (x + 1250, y), (560, 560), [], what="CHECK: flat, from above, evenly lit?")
    for a, i, b, n, *t in ((gets["FINAL_PROMPT"], 0, fmt, "values.a"), (fmt, 0, cond, "prompt", "STRING"), (gets["PAINT_CLIP"], 0, cond, "clip"), (cond, 0, zero, "conditioning"),
                           (gets["PAINT_MODEL"], 0, tile, "model"), (gets["PAINT_VAE"], 0, tvae, "vae"), (tile, 0, ks, "model"), (cond, 0, ks, "positive"),
                           (zero, 0, ks, "negative"), (cond, 1, ks, "latent_image"), (gets["SEED"], 0, ks, "seed", "INT"), (ks, 0, dec, "samples"), (tvae, 0, dec, "vae"),
                           (src, 0, fit, "image"), (gets["SIZE"], 0, fit, "megapixels", "FLOAT"), (fit, 0, show, "images")):
        g.link(a, i, b, n, *t)
    return [fmt, cond, zero, tile, tvae, ks, dec, is_c, seam, src, fit, show, g.set_("TEXTURE", fit, 0, (x + 840, y + 670)), g.set_("SEAMLESS", seam, 2, (x + 1040, y + 670))]


def maps_body(g, x, y, gets):
    tile = g.node("SeamlessTiling", (x, y), (340, 90), [("tile_x", True), ("tile_y", True)], what="TILES: keeps the edges joined")
    samp = g.node("ModelSamplingAuraFlow", (x, y + 140), (340, 90), [("shift", 1.73), ("sampling", "img_to_img_velocity")], what="picture to picture, in one go")
    noise = g.node("DisableNoise", (x, y + 280), (340, 40), [], what="no randomness: same picture, same maps")
    sel = g.node("KSamplerSelect", (x, y + 370), (340, 60), [("sampler_name", "euler")], what="euler")
    sig = g.node("ManualSigmas", (x, y + 480), (340, 60), [("sigmas", "0.5, 0")], what="one step")
    out = [tile, samp, noise, sel, sig]
    g.link(gets["TATAMI_BASE"], 0, tile, "model")
    g.link(tile, 0, samp, "model")
    vaes, lats = {}, {}
    for i, task in enumerate(VAES):
        v = g.node("SeamlessTilingVAE", (x + 390, y + i * 270), (320, 90), [("tile_x", True), ("tile_y", True)], what=f"the {task} VAE, edges joined")
        e = g.node("VAEEncode", (x + 390, y + 140 + i * 270), (320, 50), [], what=f"your texture, for {task}")
        g.link(gets[f"{task.upper()}_VAE"], 0, v, "vae")
        g.link(gets["TEXTURE"], 0, e, "pixels")
        g.link(v, 0, e, "vae")
        vaes[task], lats[task] = v, e
        out += [v, e]
    for n in (tile, *vaes.values()):
        g.link(gets["SEAMLESS"], 0, n, "tile_x", "BOOLEAN")
        g.link(gets["SEAMLESS"], 0, n, "tile_y", "BOOLEAN")
    for i, (key, name, task, post, what) in enumerate(MAPS):
        cx = x + 760 + i * 400
        file = f"comfy_tatami_{name}.safetensors"
        lora = g.node("LoraLoaderModelOnly", (cx, y), (350, 90), [("lora_name", file), ("strength_model", 1.0)], what=f"Tatami {name}", models=hf(TAT, f"loras/{file}", "loras"))
        guide = g.node("BasicGuider", (cx, y + 140), (350, 60), [], what=f"asks for the {name}")
        run = g.node("SamplerCustomAdvanced", (cx, y + 250), (350, 120), [], what=f"one step → {name}")
        dec = g.node("VAEDecode", (cx, y + 420), (350, 50), [], what="latent → pixels")
        g.link(samp, 0, lora, "model")
        g.link(lora, 0, guide, "model")
        g.link(gets[f"{task.upper()}_TASK"], 0, guide, "conditioning")
        for s, n in ((noise, "noise"), (guide, "guider"), (sel, "sampler"), (sig, "sigmas"), (lats[task], "latent_image")):
            g.link(s, 0, run, n)
        g.link(run, 0, dec, "samples")
        g.link(vaes[task], 0, dec, "vae")
        end = dec
        if post:
            end = g.node("MarigoldV2PostProcess", (cx, y + 520), (350, 60), [("prediction", post)], what=f"cleans up the {name}")
            g.link(dec, 0, end, "image")
            out.append(end)
        out += [lora, guide, run, dec, g.set_(key, end, 0, (cx, y + 630))]
    return out


def check_body(g, x, y, gets):
    flip = shader(g, (x, y), (360, 260), FLIP_GLSL, [(gets["NORMAL"], 0)], ints=[(gets["NORMAL_STYLE"], 0)], what="NORMAL FOR: OpenGL or DirectX")
    orm = shader(g, (x, y + 310), (360, 260), ORM_GLSL, [(gets["AO"], 0), (gets["ROUGHNESS"], 0)], what="occlusion + roughness + metal, in one picture")
    ball = shader(g, (x + 410, y), (360, 300), BALL_GLSL, [(gets[k], 0) for k in ("BASECOLOR", "NORMAL", "ROUGHNESS", "AO")], custom=(1024, 1024), what="a lit ball wearing the material")
    rep = g.node("ImageOffset", (x + 410, y + 350), (360, 190), [("unit", "percent"), ("unit.offset_x", 0.0), ("unit.offset_y", 0.0), ("repeat_x", 2), ("repeat_y", 2)], what="four copies side by side")
    small = g.node("ImageScaleToTotalPixels", (x + 410, y + 590), (360, 110), [("upscale_method", "lanczos"), ("megapixels", 2.0), ("resolution_steps", 8)], what="small enough to look at")
    g.link(gets["BASECOLOR"], 0, rep, "image")
    g.link(rep, 0, small, "image")
    return [flip, orm, ball, rep, small, g.set_("NORMAL_OUT", flip, 0, (x, y + 620)), g.set_("ORM", orm, 0, (x, y + 670)), g.set_("BALL", ball, 0, (x + 180, y + 620)),
            g.set_("REPEATED", small, 0, (x + 180, y + 670))]


FILES = [("BASECOLOR", "basecolor", "8-bit", "RGB (3 channels)", "the colour"), ("NORMAL_OUT", "normal", "8-bit", "RGB (3 channels)", "the normal map"),
         ("HEIGHT", "height", "16-bit", "grayscale (1 channel)", "the height, 16-bit"), ("ROUGHNESS", "roughness", "8-bit", "grayscale (1 channel)", "the roughness"),
         ("AO", "ao", "8-bit", "grayscale (1 channel)", "the ambient occlusion"), ("ORM", "orm", "8-bit", "RGB (3 channels)", "occlusion + roughness + metal packed")]


def result(g, x, y, num):
    ball, rep, name = g.get("BALL", (x, 0)), g.get("REPEATED", (x, 50)), g.get("NAME", (x, 100))
    p1 = g.node("SaveImage", (x + 270, 0), (860, 900), [("filename_prefix", "materials/preview")], what="the material on a lit ball (a quick check, not a render)")
    p2 = g.node("PreviewImage", (x + 1180, 0), (860, 900), [], what="four copies: can you see the seams?")
    g.link(ball, 0, p1, "images")
    g.link(rep, 0, p2, "images")
    out = [ball, rep, name, p1, p2]
    pre = g.node("StringFormat", (x + 270, 2020), (400, 130), [("f_string", "materials/{a}/{a}_preview")], what="NAME → its own folder", sockets=STR)
    g.link(name, 0, pre, "values.a")
    g.link(pre, 0, p1, "filename_prefix", "STRING")
    out.append(pre)
    for i, (key, file, bits, ch, what) in enumerate(FILES):
        cx, cy = x + 270 + (i % 3) * 610, 960 + (i // 3) * 530
        src = g.get(key, (x, 960 + i * 50))
        fmt = g.node("StringFormat", (x + 720 + i * 330, 2020), (300, 130), [("f_string", "materials/{a}/{a}_%s" % file)], what=f"…/{file}", sockets=STR)
        save = g.node("SaveImageAdvanced", (cx, cy), (560, 480), [("filename_prefix", f"materials/{file}"), ("format", "png"), ("format.bit_depth", bits),
                                                                  ("format.input_color_space", "sRGB"), ("format.channels", ch)], what=what)
        g.link(name, 0, fmt, "values.a")
        g.link(fmt, 0, save, "filename_prefix", "STRING")
        g.link(src, 0, save, "images")
        out += [src, fmt, save]
    g.group(f"{num} Result (output/materials/NAME/)", out, G_RESULT)
    return out


def material():
    rows = [("Where the texture comes from", """**MODE**
- **From my picture**: your **PICTURE** becomes a material.
- **Create the texture first**: MiniMax H3 Image paints one from **MATERIAL** and **PROMPT**, 2048 px and seamless.

**PICTURE**: a surface photographed **straight from above, evenly lit**: a wall, a floor, a fabric. Square is best. Not a scene and not an object: Tatami only knows flat surfaces.

**TILES**: on if the picture already repeats without seams. **Off for a normal photo**, or its opposite edges bleed into each other.""", 760,
             [("MODE", "CustomCombo", 110, combo(MODES, 0), "your picture, or painted from words", [("MODE", 1)]),
              ("PICTURE", "LoadImage", 420, [("image", "material_dragon_hide.png"), ("upload", "image")], "a flat surface from above", None),
              ("TILES", "PrimitiveBoolean", 70, [("value", True)], "off for a normal photo", None)]),
            *picker_rows("Create: the material", """Only for **Create the texture first**.

**MATERIAL**: ready-made surfaces: dragon hide, cooled lava, a drowned hall's floor, a wall of bones, burnt planks (the words are in **PROMPT LIBRARY**, bottom row).""", PICKERS),
            ("Create: your words", """**PROMPT**: what to add, or the whole material with MATERIAL on *Your own words only*: *old copper roof tiles, green patina*. Say the **size of the parts** and the **wear**. Leave out light and shadow.""", 300,
             [("PROMPT", "PrimitiveStringMultiline", 180, [("value", "")], "optional: your own material, or details", None)]),
            helper_row("Type a surface (*old copper roof tiles*) and it writes the pattern, sizes, colours and wear a texture needs. Used by *Create* only.", default="Off"),
            ("The files", """**NAME**: the folder and the file names.

**NORMAL FOR**: **OpenGL** for Blender, Unity and Godot. **DirectX** for Unreal. The wrong one makes bumps look like dents.

**SIZE**: **4** = 2048 × 2048, **1** = 1024 × 1024.

**SEED**: another texture (*Create* only: the maps themselves have no randomness).""", 560,
             [("NAME", "PrimitiveString", 80, [("value", "dragon_hide")], "folder and file name", None),
              ("NORMAL_FOR", "CustomCombo", 110, combo(NORMALS, 0), "your 3D program", [("NORMAL_STYLE", 1)]),
              ("SIZE", "PrimitiveFloat", 90, [("value", 4.0)], "megapixels", None),
              ("SEED", "PrimitiveInt", 100, [("value", 42), ("control_after_generate", "fixed")], "another texture (Create)", None)])]
    return house_workflow(
        rows, models_hood(loaders, [("PROMPT_LIBRARY", library_text(PICKERS), "PROMPT LIBRARY: one line per choice, KEY · Name:: words"),
                                    ("HELPER_INSTRUCTIONS", helper_text("material_helper"), "HELPER INSTRUCTIONS: what the prompt helper is told (Local and Qwen)")]),
        [lambda g, x, y, n: prompt_step(g, x, y, pickers=["MATERIAL"], title=f"{n} Describe it (CREATE)", canvas=False, what_for="MiniMax H3 Image"),
         body_step("The texture", """**Create**: *MiniMax H3 Image* paints a flat 2048 square whose edges join up (*Seamless Tiling*). **From my picture**: your picture goes straight through and none of that runs. **Look at it before you trust the maps**: strong shadows, perspective or a tilted camera end up in them.""",
                   ("MODE", "PICTURE", "TILES", "FINAL_PROMPT", "SIZE", "SEED", "PAINT_MODEL", "PAINT_CLIP", "PAINT_VAE"), texture_body),
         body_step("The five maps (Comfy Tatami)", """**Comfy Tatami** is five LoRAs on *Qwen Edit 2509*, one per map, trained by the ComfyUI team on 3,500 to 6,400 materials, mostly scans. Each takes **one step without noise**, so the same picture always gives the same maps.""",
                   ("TEXTURE", "SEAMLESS", "TATAMI_BASE", *[f"{t.upper()}_{k}" for t in VAES for k in ("VAE", "TASK")]), maps_body),
         body_step("Check and pack", """Three small shaders: **NORMAL FOR** flips the green channel for Unreal; **ORM** packs occlusion, roughness and metal into one picture, the way Unreal, Godot and glTF read them; a **lit ball** wears the material so you can judge it here.""",
                   ("BASECOLOR", "NORMAL", "ROUGHNESS", "AO", "NORMAL_STYLE"), check_body),
         result],
        """# Texture to material · Comfy Tatami

A flat picture of a surface becomes a **PBR material**: the set of maps that lets a 3D program light it properly. For Blender, Unreal, Unity, Godot.

| Map | What it says |
|---|---|
| **basecolor** | its colour, with no light or shadow |
| **normal** | which way each point faces: small bumps |
| **height** | how high or deep: real displacement |
| **roughness** | matte or shiny |
| **ao** | where light barely reaches |
| **orm** | ao + roughness + metal in one file, for game engines |

## Read it left to right
1. **CONTROL PANEL**: MODE, your PICTURE or a MATERIAL, NAME, NORMAL FOR.
2. **① Describe it** and **② The texture** → **③ The five maps** → **④ Check and pack** → **⑤ Result** (`output/materials/NAME/`).

**Time** (RTX 3090, 2048 px): about **1 minute** from your picture, **1½ to 2 minutes** with *Create*.

**No metal map**: Tatami doesn't make one. For bare metal, set *Metallic* to 1 in your 3D program.""",
        next_note="""## Next →

- **Blender**: *Principled BSDF*. Basecolor → Base Color; roughness → Roughness; normal → *Normal Map* node → Normal; height → *Displacement*. Set every map except basecolor to **Non-Color**.
- **Unreal**: NORMAL FOR = DirectX. Turn **sRGB off** on the ORM, height and roughness textures.
- **An object, not a surface**: **11-3d/image-to-3d**.
- **Normals and albedo of a scene or a person**: **3-passes/passes**, MARIGOLD on.""",
        built="""## How this was built

ComfyUI's two templates, **Comfy Tatami: Image to Material** and **Text to Material**, in one workflow, with the same models and settings.

Added: MODE, the prompt helper, NORMAL FOR, the ORM file, a folder per material, the lit ball and the four-copies check.

**Try this**: SIZE 1 for a quick look; TILES off and on with the same photo, to see what it does at the edges.""",
        license_="Comfy Tatami, Marigold v2, Qwen Image Edit 2509: Apache 2.0. *Create* uses MiniMax H3 Image: MiniMax Community License (revenue cap).")


def build():
    return [(WORKFLOWS / "11-3d/material/Texture to material (Comfy Tatami).json", material())]
