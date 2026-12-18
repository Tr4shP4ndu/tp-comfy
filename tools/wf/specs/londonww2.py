"""LondonWW2: the second take on the LondonWW lookdev pipeline, built one step at a time next to the first (LondonWW stays as is).

Step 1 · Frames: one hub for every way to get the start picture for a shot. Pick a SOURCE (generate from text, your image,
your video), then a CHANGE (as is, the WW2 look keeping the layout, your own edit). For a video it also saves the key frames,
the plate, its Depth Pro 2 depth, and optionally a matching last frame. Lazy switches run only the parts you picked.
"""
from wf import G_HOOD, G_RESULT, G_STEP, USER, WORKFLOWS, Graph, add_teaching_notes, hf

CX = 430
FOLDER = WORKFLOWS / "LondonWW2"
PLATE_CLIP, PLATE_FIRST = "londonww_plate.mp4", "londonww_first.jpg"
FPS = 24
OUT = "londonww2/frames"
Q = "Comfy-Org/Qwen-Image-2.1"


def math_sockets(*names):
    return [{"name": f"values.{n}", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": n} for n in names]


STR2 = [{"name": "values.a", "type": "*", "shape": 7, "label": "a"}, {"name": "values.b", "type": "*", "shape": 7, "label": "b"},
        {"name": "values.c", "type": "*", "label": "c"}]
STR1 = [{"name": "values.a", "type": "*", "shape": 7, "label": "a"}, {"name": "values.b", "type": "*", "label": "b"}]

# Copied from londonww.py (not imported), so this version can change without touching the first one
KEEP = ("Remove modern cars, buses, bikes, signs and street furniture. Photorealistic. Keep the camera angle, the framing, the street layout "
        "and the position and outline of every building exactly the same.")
LOOKS = [
    ("Blitz - morning after", "Turn this into London in 1940, the morning after a Blitz air raid: bomb-damaged buildings with gutted, blackened "
     "facades, collapsed roofs and broken windows, heaps of rubble and broken bricks across the road, smoke and dust hanging in the air, overcast "
     "grey sky, muted period colours."),
    ("Night raid - fires", "Turn this into London during a 1940 night air raid: several buildings burning with bright orange flames in the windows, "
     "thick smoke columns, searchlight beams crossing the dark sky, firelight reflecting on the wet road, embers in the air."),
    ("Ash and drizzle", "Turn this into wartime London in 1941 after heavy bombing, in cold drizzle: wet rubble heaps, damaged and boarded-up "
     "buildings, sandbags, puddles, low cloud, barrage balloons in the sky, a desaturated grey-brown palette."),
    ("Aerial damage survey", "Turn this into an aerial view of London in 1940 after a bombing raid: roofs blown open showing burnt interiors, some "
     "buildings reduced to empty shells, bomb craters and rubble in the streets, scorch marks, smoke rising from several fires, flat overcast light."),
]
GEN_PROMPT = ("A photograph of a London street in 1940, the morning after a Blitz air raid, seen from eye level in the middle of the road: "
              "four-storey Victorian brick terraces with a corner pub, some facades gutted and blackened, broken windows, rubble and broken bricks "
              "across the cobbles, a burnt-out 1930s car, smoke rising in the distance, overcast grey sky, muted period colours, 35 mm film look.")
SOURCES = ["Generate from text", "My image", "My video"]
CHANGES = ["As is", "WW2 look (same layout)", "My edit"]


def vhs_load_widgets(n, video):
    """VideoHelperSuite stores its widgets as a dict (with its upload button and preview), not a list."""
    n["widgets_values"] = {"video": video, "force_rate": FPS, "custom_width": 0, "custom_height": 0, "frame_load_cap": 97,
                           "skip_first_frames": 0, "select_every_nth": 1, "format": "AnimateDiff", "choose video to upload": "image",
                           "videopreview": {"hidden": False, "paused": False, "params": {}}}
    n["properties"]["cnr_id"] = "comfyui-videohelpersuite"


def vhs_save(g, pos, size, prefix, title, video=False):
    """A VideoHelperSuite saver: its save_output input decides whether the file lands in output/ or only previews (temp).
    video=False writes PNGs (`prefix_00001.001.png`…); video=True an H.264 mp4 at 24 fps. Either way it also leaves `prefix_00001.png` (first frame + workflow)."""
    if video:
        w = [("frame_rate", FPS), ("loop_count", 0), ("filename_prefix", prefix), ("format", "video/h264-mp4"), ("pix_fmt", "yuv420p"),
             ("crf", 17), ("save_metadata", False), ("trim_to_audio", False), ("pingpong", False), ("save_output", True)]
    else:
        w = [("frame_rate", FPS), ("loop_count", 0), ("filename_prefix", prefix), ("format", "video/8bit-png"), ("pingpong", False),
             ("save_output", True)]
    n = g.node("VHS_VideoCombine", pos, size, w, title=title)
    n["widgets_values"] = dict(w, videopreview={"hidden": False, "paused": False, "params": {}})
    n["properties"]["cnr_id"] = "comfyui-videohelpersuite"
    return n


def frames():
    g = Graph()
    recipes = "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in (
        ("WW2 frames + depth for the video step, from my clip", "My video", "WW2 look", "(the defaults)"),
        ("A WW2 version of a screenshot", "My image", "WW2 look", ""),
        ("Pictures from nothing", "Generate", "As is", "HOW MANY"),
        ("Change one of the generated ones", "Generate", "WW2 look / My edit", "USE IMAGE # (only the change re-runs)"),
        ("Fix a detail on a result", "My image (drag the result in)", "My edit", ""),
        ("Just grab frames from a clip", "My video", "As is", "FRAME; MAKE DEPTH off"),
        ("A matching last frame for first/last video models", "My video", "WW2 look / My edit", "MATCH LAST FRAME on"),
    ))
    g.note((-660, -60), (600, 1700), f"""# LondonWW2 1 · Frames

One place to get the **start picture** for a shot, and everything the video step needs around it.

## Two choices
1. **① SOURCE**: where the picture comes from: **Generate from text**, **My image** (a screenshot, a result) or **My video** (a clip: pick a frame, get the key frames and the depth).
2. **② CHANGE IT**: **As is**, **WW2 look** (bomb damage, same camera and layout) or **My edit** (any instruction).

Then **Run**. Only the parts you picked run; the green nodes in the other boxes are ignored.

## What do you want to do?
| I want… | SOURCE | CHANGE IT | Also |
|---|---|---|---|
{recipes}

## What you get (`output/londonww2/frames/`)
- **look_…png**: the start picture(s) for the video step, always.
- **generated_…png**: all generated pictures (Generate).
- **first / middle / last_…png**, **plate_…mp4**, **depth_…mp4**: from a video only.
- **end_look_…png**: the last frame in the same look (MATCH LAST FRAME).

The optional files are written by VideoHelperSuite's saver (it can be switched off, ComfyUI's can't): next to each one it also leaves a `.png` of its first frame (`first_00001.png` and `first_00001.001.png` are the same picture).

## Times (RTX 3090)
Generate ~25 s per picture · a change ~20 s per variation at WORK SIZE 1024 · depth ~2–3 min for 4 s.

**Next:** for now the video comes from **LondonWW/3-plate-to-video** (LTX) or **3b** (MiniMax H3): the look as START LOOK, the depth as DEPTH VIDEO, the end look as END LOOK.""",
           title="START HERE")

    # ---------------------------------------------------------------- column 1: the source
    n1 = g.note((0, 0), (400, 260), """**SOURCE**: pick one. Only its box below is used:

- **Generate from text** → *Generate*
- **My image** → *My image*
- **My video** → *My video*""", title="Where the picture comes from")
    src = g.node("CustomCombo", (CX, 0), (560, 110), [("choice", SOURCES[2]), ("index", 2)] + [(f"option{i + 1}", s) for i, s in enumerate(SOURCES)],
                 title="SOURCE", style=USER)
    g.group("① Source", [n1, src, g.set_("SOURCE", src, 1, (CX, 150))], G_STEP)

    y = 400
    n_gen = g.note((0, y), (400, 700), """**PROMPT**: describe the picture like a photograph: place, time, camera, light.

**HOW MANY**: pictures per run (4). ~25 s each.

**WIDTH × HEIGHT**: 1664 × 928 is 16:9 at Qwen's native size.

**GENERATE SEED** is **fixed**, so the pictures stay the same between runs and ComfyUI reuses them: change **USE IMAGE #** and ② and only the change runs. Want new pictures? Change the seed (or set it to randomize).

**USE IMAGE #**: which picture (1 = first) goes on to **② Change it**.""", title="Generate (SOURCE = Generate from text)")
    prompt = g.node("PrimitiveStringMultiline", (CX, y), (560, 260), [("value", GEN_PROMPT)], title="PROMPT", style=USER)
    many = g.node("PrimitiveInt", (CX, y + 300), (270, 90), [("value", 4), ("control_after_generate", "fixed")], title="HOW MANY", style=USER)
    gseed = g.node("PrimitiveInt", (CX + 290, y + 300), (270, 90), [("value", 1940), ("control_after_generate", "fixed")], title="GENERATE SEED", style=USER)
    width = g.node("PrimitiveInt", (CX, y + 430), (270, 90), [("value", 1664), ("control_after_generate", "fixed")], title="WIDTH", style=USER)
    height = g.node("PrimitiveInt", (CX + 290, y + 430), (270, 90), [("value", 928), ("control_after_generate", "fixed")], title="HEIGHT", style=USER)
    use_n = g.node("PrimitiveInt", (CX, y + 560), (270, 90), [("value", 1), ("control_after_generate", "fixed")], title="USE IMAGE #", style=USER)
    sets = [g.set_("GEN_PROMPT", prompt, 0, (CX, y + 690)), g.set_("HOW_MANY", many, 0, (CX + 240, y + 690)),
            g.set_("GEN_SEED", gseed, 0, (CX + 480, y + 690)), g.set_("WIDTH", width, 0, (CX, y + 740)),
            g.set_("HEIGHT", height, 0, (CX + 240, y + 740)), g.set_("USE_N", use_n, 0, (CX + 480, y + 740))]
    g.group("Generate (SOURCE = Generate from text)", [n_gen, prompt, many, gseed, width, height, use_n] + sets, G_STEP)

    y = 1300
    n_img = g.note((0, y), (400, 420), """**IMAGE**: a still of the place: a screenshot, a photo, or a result from this workflow (drag it in from the Assets / Queue panel) to change it again.

Used at its own size; **WORK SIZE** in ② sets how big the change is made.""", title="My image (SOURCE = My image)")
    img = g.node("LoadImage", (CX, y), (560, 420), [("image", PLATE_FIRST), ("upload", "image")], title="IMAGE", style=USER)
    g.group("My image (SOURCE = My image)", [n_img, img, g.set_("IMAGE", img, 0, (CX, y + 450))], G_STEP)

    y = 1920
    n_vid = g.note((0, y), (400, 640), f"""**VIDEO**: any clip. It is read at **24 fps** whatever its own rate and centre-cropped to **1920 × 1080**.

**START**: where the shot begins (seconds into the clip). **SECONDS**: how long (4 → 97 frames, the 8n + 1 LTX needs).

**FRAME**: which moment of the shot goes on to ② (seconds from START; 0 = the first frame). **Keep it at 0** when the result will start a video that follows this plate: the video begins on the plate's first frame.

Pick a stretch with **one steady move** and no cuts. Key frames, plate and depth are set in **③**.""", title="My video (SOURCE = My video)")
    vid = g.node("VHS_LoadVideo", (CX, y), (480, 640), [("video", PLATE_CLIP), ("force_rate", FPS), ("custom_width", 0), ("custom_height", 0),
                 ("frame_load_cap", 97), ("skip_first_frames", 0), ("select_every_nth", 1), ("format", "AnimateDiff")], title="VIDEO", style=USER)
    vhs_load_widgets(vid, PLATE_CLIP)
    start = g.node("PrimitiveFloat", (CX + 520, y), (320, 80), [("value", 0.0)], title="START (seconds)", style=USER)
    secs = g.node("PrimitiveFloat", (CX + 520, y + 120), (320, 80), [("value", 4.0)], title="SECONDS", style=USER)
    frame = g.node("PrimitiveFloat", (CX + 520, y + 240), (320, 80), [("value", 0.0)], title="FRAME (seconds from START)", style=USER)
    skip = g.node("ComfyMathExpression", (CX + 520, y + 380), (320, 110), [("expression", f"round(a * {FPS})")], title="START → frames to skip",
                  sockets=math_sockets("a"))
    cap = g.node("ComfyMathExpression", (CX + 520, y + 530), (320, 110), [("expression", f"1 + floor(a * {FPS} / 8) * 8")],
                 title="SECONDS → 8n + 1 frames", sockets=math_sockets("a"))
    g.link(start, 0, skip, "values.a", "FLOAT")
    g.link(secs, 0, cap, "values.a", "FLOAT")
    g.link(skip, 1, vid, "skip_first_frames", "INT")
    g.link(cap, 1, vid, "frame_load_cap", "INT")
    sets = [g.set_("FRAMES_IN", vid, 0, (CX, y + 690)), g.set_("SECONDS", secs, 0, (CX + 240, y + 690)), g.set_("FRAME", frame, 0, (CX + 480, y + 690))]
    g.group("My video (SOURCE = My video)", [n_vid, vid, start, secs, frame, skip, cap] + sets, G_STEP)

    # ---------------------------------------------------------------- column 2: the change, the video extras
    X2 = 1700
    n2 = g.note((X2, 0), (400, 880), f"""**CHANGE IT**:
- **As is**: no change (just the picture or frame; nothing loads).
- **WW2 look (same layout)**: the **LOOK** preset + **EXTRA NOTES**. Every look ends with *{KEEP}* so the picture still lines up with the plate's depth.
- **My edit**: your own instruction in **MY EDIT** (*add a barrage balloon top left*, *make it dusk*, *the bus is a burnt-out wreck*).

**Your own look:** add a line `Name:: instruction` to **LOOKS LIBRARY** and type the same Name into LOOK's empty option (letters, numbers, spaces, & and - only).

**VARIATIONS**: versions per run (4). **SEED**: randomize = new ones each run.

**WORK SIZE**: 1024 (long side) is quick; **0** = the picture's own size (sharper, ~2 min each), for the final pick.""", title="Change it")
    change = g.node("CustomCombo", (X2 + 430, 0), (420, 110), [("choice", CHANGES[1]), ("index", 1)] + [(f"option{i + 1}", s) for i, s in enumerate(CHANGES)],
                    title="CHANGE IT", style=USER)
    names = [n for n, _ in LOOKS]
    look = g.node("CustomCombo", (X2 + 430, 150), (420, 110), [("choice", names[0]), ("index", 0)] + [(f"option{i + 1}", n) for i, n in enumerate(names)]
                  + [(f"option{len(names) + 1}", "")], title="LOOK (WW2 look)", style=USER)
    extra = g.node("PrimitiveStringMultiline", (X2 + 430, 300), (420, 200), [("value", "")], title="EXTRA NOTES (WW2 look, optional)", style=USER)
    var = g.node("PrimitiveInt", (X2 + 430, 540), (420, 90), [("value", 4), ("control_after_generate", "fixed")], title="VARIATIONS", style=USER)
    seed = g.node("PrimitiveInt", (X2 + 430, 670), (420, 90), [("value", 1940), ("control_after_generate", "randomize")], title="SEED", style=USER)
    size = g.node("PrimitiveInt", (X2 + 430, 800), (420, 90), [("value", 1024), ("control_after_generate", "fixed")], title="WORK SIZE", style=USER)
    lib = g.node("PrimitiveStringMultiline", (X2 + 890, 0), (480, 500), [("value", "\n".join(f"{n}:: {t}" for n, t in LOOKS))],
                 title="LOOKS LIBRARY (one per line: Name:: instruction)")
    my_edit = g.node("PrimitiveStringMultiline", (X2 + 890, 540), (480, 350), [("value", "Add a grey barrage balloon high in the sky, top left.")],
                     title="MY EDIT (My edit)", style=USER)
    sets = [g.set_("CHANGE", change, 1, (X2 + 430, 940)), g.set_("LOOK", look, 0, (X2 + 670, 940)), g.set_("EXTRA", extra, 0, (X2 + 910, 940)),
            g.set_("VARIATIONS", var, 0, (X2 + 1150, 940)), g.set_("SEED", seed, 0, (X2 + 430, 990)), g.set_("WORK_SIZE", size, 0, (X2 + 670, 990)),
            g.set_("LIBRARY", lib, 0, (X2 + 910, 990)), g.set_("MY_EDIT", my_edit, 0, (X2 + 1150, 990))]
    g.group("② Change it", [n2, change, look, extra, var, seed, size, lib, my_edit] + sets, G_STEP)

    y = 1180
    n3 = g.note((X2, y), (400, 620), """Only when **SOURCE = My video**:

**MAKE DEPTH VIDEO** (on): **Depth Pro 2** depth of the whole shot (white = near): the camera move for the video step. ~2–3 min. Off when you only want frames.

**MATCH LAST FRAME** (off): the plate's last frame gets the same change (same instruction, same SEED), so a first/last video model can hold the shot at both ends. Pick a look first, then run with **VARIATIONS 1** and that **SEED fixed**. The grade matches; the exact rubble can differ a little.

**First, middle and last frames** of the plate are always saved: guides for the video models.

**FOCAL LENGTH**: 35 mm equivalent if known, **0** = estimate.""", title="For the video step")
    depth_on = g.node("PrimitiveBoolean", (X2 + 430, y), (420, 70), [("value", True)], title="MAKE DEPTH VIDEO", style=USER)
    match = g.node("PrimitiveBoolean", (X2 + 430, y + 110), (420, 70), [("value", False)], title="MATCH LAST FRAME", style=USER)
    focal = g.node("PrimitiveFloat", (X2 + 430, y + 220), (420, 80), [("value", 0.0)], title="FOCAL LENGTH (mm, 0 = estimate)", style=USER)
    dpm = g.node("DepthPro2Loader", (X2 + 430, y + 340), (420, 130), [("model", "depthpro2-h"), ("precision", "bf16"), ("device", "auto")],
                 title="DEPTH MODEL")
    sets = [g.set_("MAKE_DEPTH", depth_on, 0, (X2 + 430, y + 520)), g.set_("MATCH_LAST", match, 0, (X2 + 670, y + 520)),
            g.set_("FOCAL_MM", focal, 0, (X2 + 430, y + 570)), g.set_("DP_MODEL", dpm, 0, (X2 + 670, y + 570))]
    g.group("③ For the video step (My video only)", [n3, depth_on, match, focal, dpm] + sets, G_STEP)

    # ================================================================ under the hood
    HY = 3200

    # ---- the choices as yes/no, and a tiny stand-in picture for switched-off outputs
    gs_, gc, gmd, gml = (g.get(n, (0, HY + i * 50)) for i, n in enumerate(("SOURCE", "CHANGE", "MAKE_DEPTH", "MATCH_LAST")))
    m_gen = g.node("ComfyMathExpression", (260, HY), (300, 110), [("expression", "a == 0")], title="Generate?", sockets=math_sockets("a"))
    m_vid = g.node("ComfyMathExpression", (260, HY + 150), (300, 110), [("expression", "a == 2")], title="My video?", sockets=math_sockets("a"))
    m_chg = g.node("ComfyMathExpression", (260, HY + 300), (300, 110), [("expression", "a != 0")], title="Change it?", sockets=math_sockets("a"))
    m_my = g.node("ComfyMathExpression", (260, HY + 450), (300, 110), [("expression", "a == 2")], title="My edit?", sockets=math_sockets("a"))
    m_dep = g.node("ComfyMathExpression", (600, HY), (300, 110), [("expression", "a == 2 and b")], title="Make depth? (video + MAKE DEPTH)",
                   sockets=math_sockets("a", "b"))
    m_end = g.node("ComfyMathExpression", (600, HY + 150), (300, 110), [("expression", "a == 2 and b != 0 and c")],
                   title="Match last? (video + a change + MATCH LAST)", sockets=math_sockets("a", "b", "c"))
    tiny = g.node("EmptyImage", (600, HY + 300), (300, 160), [("width", 64), ("height", 64), ("batch_size", 1), ("color", 0)],
                  title="Stand-in for outputs that are off")
    for m in (m_gen, m_vid, m_dep):
        g.link(gs_, 0, m, "values.a", "INT")
    g.link(gc, 0, m_chg, "values.a", "INT")
    g.link(gc, 0, m_my, "values.a", "INT")
    g.link(gmd, 0, m_dep, "values.b", "BOOLEAN")
    g.link(gs_, 0, m_end, "values.a", "INT")
    g.link(gc, 0, m_end, "values.b", "INT")
    g.link(gml, 0, m_end, "values.c", "BOOLEAN")
    sets = [g.set_("IS_GEN", m_gen, 2, (260, HY + 600)), g.set_("IS_VIDEO", m_vid, 2, (500, HY + 600)), g.set_("IS_CHANGE", m_chg, 2, (260, HY + 650)),
            g.set_("IS_MY_EDIT", m_my, 2, (500, HY + 650)), g.set_("DO_DEPTH", m_dep, 2, (260, HY + 700)), g.set_("DO_END", m_end, 2, (500, HY + 700)),
            g.set_("TINY", tiny, 0, (680, HY + 500))]
    g.group("The choices (as yes / no)", [gs_, gc, gmd, gml, m_gen, m_vid, m_chg, m_my, m_dep, m_end, tiny] + sets, G_HOOD)

    # ---- Qwen Image 2.1, shared by generate, change and end frame
    x = 1000
    unet = g.node("UNETLoader", (x, HY), (420, 90), [("unet_name", "qwen_image_2.1_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf(Q, "diffusion_models/qwen_image_2.1_int8_convrot.safetensors", "diffusion_models"))
    cache = g.node("QwenImage21Cache", (x, HY + 130), (420, 100), [("device", "auto"), ("dtype", "default")], title="Qwen 2.1 cache (speed-up)")
    clip = g.node("CLIPLoader", (x, HY + 270), (420, 110), [("clip_name", "qwen3vl_8b_int8_convrot.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  models=hf(Q, "text_encoders/qwen3vl_8b_int8_convrot.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, HY + 420), (420, 60), [("vae_name", "qwen_image_2.1_vae_bf16.safetensors")], models=hf(Q, "vae/qwen_image_2.1_vae_bf16.safetensors", "vae"))
    g.link(unet, 0, cache, "model")
    sets = [g.set_("Q_MODEL", cache, 0, (x, HY + 520)), g.set_("Q_CLIP", clip, 0, (x + 240, HY + 520)), g.set_("Q_VAE", vae, 0, (x, HY + 570))]
    g.group("Qwen Image 2.1 (loads only when generating or changing)", [unet, cache, clip, vae] + sets, G_HOOD)

    enc_sockets = [{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                   {"name": "images.image_2", "type": "IMAGE", "shape": 7, "label": "image_2"}, {"name": "vae", "type": "VAE", "shape": 7}]

    # ---- generate
    x = 1520
    gm, gcl, gv, gp, gw, gh, gn, gsd = (g.get(n, (x, HY + i * 50)) for i, n in
                                        enumerate(("Q_MODEL", "Q_CLIP", "Q_VAE", "GEN_PROMPT", "WIDTH", "HEIGHT", "HOW_MANY", "GEN_SEED")))
    enc_g = g.node("TextEncodeQwenImage21", (x + 260, HY), (380, 200), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                   title="Encode the prompt (no image)", sockets=enc_sockets[:2] + enc_sockets[3:])
    empty = g.node("EmptyLatentImage", (x + 260, HY + 240), (380, 130), [("width", 1664), ("height", 928), ("batch_size", 4)],
                   title="Empty picture × HOW MANY")
    ks_g = g.node("KSampler", (x + 680, HY), (360, 300), [("seed", 1940), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 1.0),
                                                         ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], title="Generate · 25 steps")
    dec_g = g.node("VAEDecode", (x + 680, HY + 340), (360, 50), [])
    g.link(gcl, 0, enc_g, "clip")
    g.link(gp, 0, enc_g, "prompt", "STRING")
    g.link(gw, 0, empty, "width", "INT")
    g.link(gh, 0, empty, "height", "INT")
    g.link(gn, 0, empty, "batch_size", "INT")
    g.link(gm, 0, ks_g, "model")
    g.link(enc_g, 0, ks_g, "positive")
    g.link(enc_g, 1, ks_g, "negative")
    g.link(empty, 0, ks_g, "latent_image")
    g.link(gsd, 0, ks_g, "seed", "INT")
    g.link(ks_g, 0, dec_g, "samples")
    g.link(gv, 0, dec_g, "vae")
    # the saver always runs, so it gets the pictures through a switch: nothing is generated unless SOURCE = Generate
    gig0, gt0 = g.get("IS_GEN", (x, HY + 400)), g.get("TINY", (x, HY + 450))
    gen_out = g.node("ComfySwitchNode", (x + 260, HY + 410), (380, 100), [("switch", False)], title="Generate? pictures : stand-in (for the saver)")
    g.link(gt0, 0, gen_out, "on_false")
    g.link(dec_g, 0, gen_out, "on_true")
    g.link(gig0, 0, gen_out, "switch", "BOOLEAN")
    g.group("Generate · Qwen Image 2.1 text to image", [gm, gcl, gv, gp, gw, gh, gn, gsd, gig0, gt0, enc_g, empty, ks_g, dec_g, gen_out,
                                                        g.set_("GENERATED", dec_g, 0, (x + 680, HY + 430)),
                                                        g.set_("GENERATED_OUT", gen_out, 0, (x + 260, HY + 550))], G_HOOD)

    # ---- the source: pick one of the three
    x = 2620
    gi, gfi, gfr, ggen, gun, giv, gig = (g.get(n, (x, HY + i * 50)) for i, n in
                                         enumerate(("IMAGE", "FRAMES_IN", "FRAME", "GENERATED", "USE_N", "IS_VIDEO", "IS_GEN")))
    fit = g.node("ImageScale", (x + 260, HY), (340, 150), [("upscale_method", "lanczos"), ("width", 1920), ("height", 1080), ("crop", "center")],
                 title="Video → 1920 × 1080 (centre crop)")
    f_idx = g.node("ComfyMathExpression", (x + 260, HY + 190), (340, 110), [("expression", f"round(a * {FPS})")], title="FRAME → frame number",
                   sockets=math_sockets("a"))
    f_pick = g.node("ImageFromBatch", (x + 260, HY + 340), (340, 100), [("batch_index", 0), ("length", 1)], title="The chosen frame")
    n_idx = g.node("ComfyMathExpression", (x + 260, HY + 480), (340, 110), [("expression", "max(a - 1, 0)")], title="USE IMAGE # → index",
                   sockets=math_sockets("a"))
    n_pick = g.node("ImageFromBatch", (x + 260, HY + 630), (340, 100), [("batch_index", 0), ("length", 1)], title="The chosen generated picture")
    sw_v = g.node("ComfySwitchNode", (x + 640, HY), (340, 100), [("switch", True)], title="My video? frame : image")
    sw_p = g.node("ComfySwitchNode", (x + 640, HY + 140), (340, 100), [("switch", False)], title="Generate? chosen picture : the above")
    sw_all = g.node("ComfySwitchNode", (x + 640, HY + 280), (340, 100), [("switch", False)], title="To show: all generated : the picture")
    g.link(gfi, 0, fit, "image")
    g.link(gfr, 0, f_idx, "values.a", "FLOAT")
    g.link(fit, 0, f_pick, "image")
    g.link(f_idx, 1, f_pick, "batch_index", "INT")
    g.link(gun, 0, n_idx, "values.a", "INT")
    g.link(ggen, 0, n_pick, "image")
    g.link(n_idx, 1, n_pick, "batch_index", "INT")
    g.link(gi, 0, sw_v, "on_false")
    g.link(f_pick, 0, sw_v, "on_true")
    g.link(giv, 0, sw_v, "switch", "BOOLEAN")
    g.link(sw_v, 0, sw_p, "on_false")
    g.link(n_pick, 0, sw_p, "on_true")
    g.link(gig, 0, sw_p, "switch", "BOOLEAN")
    g.link(sw_v, 0, sw_all, "on_false")
    g.link(ggen, 0, sw_all, "on_true")
    g.link(gig, 0, sw_all, "switch", "BOOLEAN")
    sets = [g.set_("PICTURE", sw_p, 0, (x + 640, HY + 420)), g.set_("SOURCE_ALL", sw_all, 0, (x + 640, HY + 470)),
            g.set_("FRAMES", fit, 0, (x + 640, HY + 520))]
    g.group("The source · pick one (only the chosen one runs)", [gi, gfi, gfr, ggen, gun, giv, gig, fit, f_idx, f_pick, n_idx, n_pick, sw_v, sw_p, sw_all]
            + sets, G_HOOD)

    # ---- row 2: frames and depth (video only)
    HY2 = HY + 900
    x = 0
    gfr2, giv2, gdd, gt, gsec, gdm, gfm = (g.get(n, (x, HY2 + i * 50)) for i, n in
                                           enumerate(("FRAMES", "IS_VIDEO", "DO_DEPTH", "TINY", "SECONDS", "DP_MODEL", "FOCAL_MM")))
    plate = g.node("ComfySwitchNode", (x + 260, HY2), (340, 100), [("switch", True)], title="My video? plate : stand-in")
    mid_i = g.node("ComfyMathExpression", (x + 260, HY2 + 140), (340, 110), [("expression", f"floor(a * {FPS} / 8) * 4")], title="SECONDS → middle frame",
                   sockets=math_sockets("a"))
    first = g.node("ImageFromBatch", (x + 260, HY2 + 290), (340, 100), [("batch_index", 0), ("length", 1)], title="First frame")
    middle = g.node("ImageFromBatch", (x + 260, HY2 + 430), (340, 100), [("batch_index", 48), ("length", 1)], title="Middle frame")
    last = g.node("ImageFromBatch", (x + 260, HY2 + 570), (340, 100), [("batch_index", -1), ("length", 1)], title="Last frame")
    dp = g.node("DepthPro2Video", (x + 640, HY2), (340, 260), [("window", 16), ("overlap", 4), ("estimate_focal_length", True), ("mode", "buffered"),
                                                              ("focal_length_mm", 0.0), ("max_size", 0)], title="Depth Pro 2 (frames together)")
    depth = g.node("ComfySwitchNode", (x + 640, HY2 + 300), (340, 100), [("switch", True)], title="Make depth? depth : stand-in")
    zexr = g.node("DepthPro2SaveFloat", (x + 640, HY2 + 440), (340, 170), [("filename_prefix", f"{OUT}/z/depth"), ("format", "exr"), ("sky_value", 1000.0)],
                  title="Z depth EXR, metres (muted: Ctrl+M to save)", mode=2)
    g.link(gt, 0, plate, "on_false")
    g.link(gfr2, 0, plate, "on_true")
    g.link(giv2, 0, plate, "switch", "BOOLEAN")
    g.link(gsec, 0, mid_i, "values.a", "FLOAT")
    for f in (first, middle, last):
        g.link(plate, 0, f, "image")
    g.link(mid_i, 1, middle, "batch_index", "INT")
    g.link(gdm, 0, dp, "model")
    g.link(gfr2, 0, dp, "images")
    g.link(gfm, 0, dp, "focal_length_mm", "FLOAT")
    g.link(gt, 0, depth, "on_false")
    g.link(dp, 0, depth, "on_true")
    g.link(gdd, 0, depth, "switch", "BOOLEAN")
    g.link(dp, 1, zexr, "depth")
    g.link(dp, 2, zexr, "focal_length_px", "FLOAT")
    sets = [g.set_("PLATE", plate, 0, (x + 640, HY2 + 650)), g.set_("FIRST", first, 0, (x + 860, HY2 + 650)), g.set_("MIDDLE", middle, 0, (x + 640, HY2 + 700)),
            g.set_("LAST", last, 0, (x + 860, HY2 + 700)), g.set_("DEPTH", depth, 0, (x + 640, HY2 + 750))]
    g.group("Frames and depth · Depth Pro 2 (My video only)", [gfr2, giv2, gdd, gt, gsec, gdm, gfm, plate, mid_i, first, middle, last, dp, depth, zexr]
            + sets, G_HOOD)

    # ---- the instruction
    x = 1200
    gl, glib, gx, gme, gmy = (g.get(n, (x, HY2 + i * 50)) for i, n in enumerate(("LOOK", "LIBRARY", "EXTRA", "MY_EDIT", "IS_MY_EDIT")))
    fmt = g.node("StringFormat", (x + 260, HY2), (340, 130), [("f_string", "^{a}::[ \\t]*(.*)$")], title="Find the look's line", sockets=STR1)
    rx = g.node("RegexExtract", (x + 260, HY2 + 170), (340, 230), [("string", ""), ("regex_pattern", ""), ("mode", "First Group"), ("case_insensitive", True),
                                                                    ("multiline", True), ("dotall", False), ("group_index", 1)], title="The look's instruction")
    full = g.node("StringFormat", (x + 260, HY2 + 440), (340, 160), [("f_string", "{a} {b} " + KEEP)], title="Look + extra notes + keep it aligned", sockets=STR2)
    instr = g.node("ComfySwitchNode", (x + 640, HY2), (340, 100), [("switch", False)], title="My edit? my edit : WW2 look")
    g.link(gl, 0, fmt, "values.a")
    g.link(glib, 0, rx, "string", "STRING")
    g.link(fmt, 0, rx, "regex_pattern", "STRING")
    g.link(rx, 0, full, "values.a")
    g.link(gx, 0, full, "values.b")
    g.link(full, 0, instr, "on_false")
    g.link(gme, 0, instr, "on_true")
    g.link(gmy, 0, instr, "switch", "BOOLEAN")
    sets = [g.set_("INSTRUCTION", instr, 0, (x + 640, HY2 + 140))]
    g.group("The instruction", [gl, glib, gx, gme, gmy, fmt, rx, full, instr] + sets, G_HOOD)

    # ---- the change (+ the matching last frame)
    x = 2260
    cm, ccl, cv, cpic, cin, cws, cvar, csd, cic, cla, cde, ct = (g.get(n, (x, HY2 + i * 50)) for i, n in enumerate(
        ("Q_MODEL", "Q_CLIP", "Q_VAE", "PICTURE", "INSTRUCTION", "WORK_SIZE", "VARIATIONS", "SEED", "IS_CHANGE", "LAST", "DO_END", "TINY")))
    x3 = x + 260
    enc = g.node("TextEncodeQwenImage21", (x3, HY2), (380, 200), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                 title="Encode: picture + instruction", sockets=enc_sockets[:2] + enc_sockets[3:])
    rep = g.node("RepeatLatentBatch", (x3, HY2 + 240), (380, 80), [("amount", 4)], title="× VARIATIONS")
    ks = g.node("KSampler", (x3, HY2 + 360), (380, 300), [("seed", 1940), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 1.0),
                                                         ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], title="Change · 25 steps")
    dec = g.node("VAEDecode", (x3, HY2 + 700), (380, 50), [])
    looks = g.node("ComfySwitchNode", (x3, HY2 + 790), (380, 100), [("switch", True)], title="Change it? changed : as is")
    g.link(ccl, 0, enc, "clip")
    g.link(cv, 0, enc, "vae")
    g.link(cpic, 0, enc, "images.image_1")
    g.link(cin, 0, enc, "prompt", "STRING")
    g.link(cws, 0, enc, "resolution", "INT")
    g.link(enc, 2, rep, "samples")
    g.link(cvar, 0, rep, "amount", "INT")
    g.link(cm, 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(enc, 1, ks, "negative")
    g.link(rep, 0, ks, "latent_image")
    g.link(csd, 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(cv, 0, dec, "vae")
    g.link(cpic, 0, looks, "on_false")
    g.link(dec, 0, looks, "on_true")
    g.link(cic, 0, looks, "switch", "BOOLEAN")
    x4 = x3 + 420
    enc_e = g.node("TextEncodeQwenImage21", (x4, HY2 + 140), (380, 200), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                   title="Encode: last frame + the same instruction", sockets=enc_sockets[:2] + enc_sockets[3:])
    ks_e = g.node("KSampler", (x4, HY2 + 380), (380, 300), [("seed", 1940), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 1.0),
                                                           ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], title="Last frame · 25 steps")
    dec_e = g.node("VAEDecode", (x4, HY2 + 720), (380, 50), [])
    end = g.node("ComfySwitchNode", (x4, HY2 + 810), (380, 100), [("switch", False)], title="Match last? end look : stand-in")
    g.link(ccl, 0, enc_e, "clip")
    g.link(cv, 0, enc_e, "vae")
    g.link(cla, 0, enc_e, "images.image_1")
    g.link(cin, 0, enc_e, "prompt", "STRING")
    g.link(cws, 0, enc_e, "resolution", "INT")
    g.link(cm, 0, ks_e, "model")
    g.link(enc_e, 0, ks_e, "positive")
    g.link(enc_e, 1, ks_e, "negative")
    g.link(enc_e, 2, ks_e, "latent_image")
    g.link(csd, 0, ks_e, "seed", "INT")
    g.link(ks_e, 0, dec_e, "samples")
    g.link(cv, 0, dec_e, "vae")
    g.link(ct, 0, end, "on_false")
    g.link(dec_e, 0, end, "on_true")
    g.link(cde, 0, end, "switch", "BOOLEAN")
    sets = [g.set_("LOOKS", looks, 0, (x3, HY2 + 930)), g.set_("END_LOOK", end, 0, (x4, HY2 + 950))]
    g.group("The change · Qwen Image 2.1 Edit (and the matching last frame)", [cm, ccl, cv, cpic, cin, cws, cvar, csd, cic, cla, cde, ct, enc, rep, ks,
                                                                                dec, looks, enc_e, ks_e, dec_e, end] + sets, G_HOOD)

    # ================================================================ results
    RX = 3200
    r = {n: g.get(n, (RX, yy)) for n, yy in (("LOOKS", 0), ("PICTURE", 690), ("SOURCE_ALL", 1180), ("GENERATED_OUT", 1230), ("IS_GEN", 1280),
                                             ("INSTRUCTION", 1720))}
    save = g.node("SaveImage", (RX + 260, 0), (980, 600), [("filename_prefix", f"{OUT}/look")], title="LOOKS → look_…png (the start picture for the video step)")
    l1 = g.node("ImageFromBatch", (RX + 260, 690), (300, 100), [("batch_index", 0), ("length", 1)], title="Variation 1")
    ba = g.node("ImageStitch", (RX + 260, 830), (300, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 16),
                                                            ("spacing_color", "white")], title="Before | after")
    ba_prev = g.node("PreviewImage", (RX + 600, 690), (640, 400), [], title="BEFORE | AFTER (variation 1)")
    src_prev = g.node("PreviewImage", (RX + 260, 1180), (480, 480), [], title="SOURCE (all generated / your picture / the frame)")
    gen_save = vhs_save(g, (RX + 760, 1180), (480, 480), f"{OUT}/generated", "GENERATED → generated_…png (saved with Generate)")
    shown = g.node("PreviewAny", (RX + 260, 1720), (980, 200), [], title="Instruction sent to the model")
    g.link(r["LOOKS"], 0, save, "images")
    g.link(r["LOOKS"], 0, l1, "image")
    g.link(r["PICTURE"], 0, ba, "image1")
    g.link(l1, 0, ba, "image2")
    g.link(ba, 0, ba_prev, "images")
    g.link(r["SOURCE_ALL"], 0, src_prev, "images")
    g.link(r["GENERATED_OUT"], 0, gen_save, "images")
    g.link(r["IS_GEN"], 0, gen_save, "save_output", "BOOLEAN")
    g.link(r["INSTRUCTION"], 0, shown, "source")
    g.group(f"④ Results (saved to output/{OUT}/)", list(r.values()) + [save, l1, ba, ba_prev, src_prev, gen_save, shown], G_RESULT)

    y = 2120
    v = {n: g.get(n, (RX, y + yy)) for n, yy in (("FIRST", 0), ("MIDDLE", 50), ("LAST", 100), ("END_LOOK", 150), ("PLATE", 560), ("DEPTH", 610),
                                                 ("IS_VIDEO", 660), ("DO_DEPTH", 710), ("DO_END", 760))}
    s_first = vhs_save(g, (RX + 260, y), (230, 380), f"{OUT}/first", "first_…png")
    s_mid = vhs_save(g, (RX + 510, y), (230, 380), f"{OUT}/middle", "middle_…png")
    s_last = vhs_save(g, (RX + 760, y), (230, 380), f"{OUT}/last", "last_…png")
    s_end = vhs_save(g, (RX + 1010, y), (230, 380), f"{OUT}/end_look", "end_look_…png (MATCH LAST)")
    s_plate = vhs_save(g, (RX + 260, y + 460), (480, 420), f"{OUT}/plate", "plate_…mp4 (24 fps, to compare)", video=True)
    s_depth = vhs_save(g, (RX + 760, y + 460), (480, 420), f"{OUT}/depth", "depth_…mp4 → DEPTH VIDEO in the video step", video=True)
    for node, img_name, flag in ((s_first, "FIRST", "IS_VIDEO"), (s_mid, "MIDDLE", "IS_VIDEO"), (s_last, "LAST", "IS_VIDEO"), (s_end, "END_LOOK", "DO_END"),
                                 (s_plate, "PLATE", "IS_VIDEO"), (s_depth, "DEPTH", "DO_DEPTH")):
        g.link(v[img_name], 0, node, "images")
        g.link(v[flag], 0, node, "save_output", "BOOLEAN")
    g.group(f"⑤ For the video step (saved only for My video, to output/{OUT}/)", list(v.values()) + [s_first, s_mid, s_last, s_end, s_plate, s_depth],
            G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **The choices**: SOURCE and CHANGE IT become yes/no values (*a == 2* means "the third option"). The **switches** read them and only ever run the side they pick, so an unused model never loads.
- **Generate**: Qwen Image 2.1 from text alone, HOW MANY pictures in one batch. **The change**: the same model as an editor (picture + instruction), × VARIATIONS.
- **Frames and depth**: the video conformed to 1920 × 1080 at 24 fps, its first / middle / last frame, and **Depth Pro 2** on the whole shot at once (one focal length, normalised over the clip, so it doesn't flicker).
- **Switched-off outputs** get a tiny black stand-in and save to the temp folder only (the savers' *save_output* follows the choice), so `output/` only holds what you asked for.""",
           title="Under the hood")
    add_teaching_notes(g, {
        "license": "Qwen Image 2.1: Qwen Research License (research and non-commercial use). Apple Depth Pro 2: sample-code licence (code), ML research licence (weights). Footage from YouTube is for internal lookdev only.",
        "built_note": """## How this was built

The first LondonWW's **1-prep-plate** (Depth Pro 2, VideoHelperSuite at 24 fps) and **2-ww2-look** (Qwen Image 2.1 Edit, LOOK library, variations, the end frame) in one graph, plus text-to-image from the same Qwen model (*9-shots* uses it with references; here with none).

**Why one hub:** the picture can come from three places and get three kinds of change; switches keep it one Run, and only what you picked loads (Depth Pro 2 and Qwen are never needed at once unless you ask for both).

**Why the last frame isn't made with variation 1 as a reference** (as LondonWW 2 does): with two images Qwen 2.1 over-contrasted every seed tried (6 of 6: an HDR, blue-orange look). The same instruction and seed on the last frame alone keeps the grade.

**Why depth, not lines:** edges would bring every modern detail back into the WW2 shot; depth carries the camera move and the big shapes only.

**Try this**: Generate ×4 with *Night raid* words, then USE IMAGE # on the best one with *My edit*; a drone clip with *Aerial damage survey*; MATCH LAST FRAME on a long drift.""",
        "next_note": """## Next →

The video step of LondonWW2 comes next. For now:

- **LondonWW/3-plate-to-video** (LTX-2.5, follows the plate): `look_…png` as START LOOK, `depth_…mp4` as DEPTH VIDEO, `end_look_…png` as END LOOK.
- **LondonWW/3b-plate-to-video-h3** (MiniMax H3): the same, or FOLLOW THE PLATE off for a still with a prompted move.

Results: `output/londonww2/frames/`.""",
    }, hood_y=HY, right_x=RX + 1280)
    return g


def build():
    return [(FOLDER / "1-frames/LondonWW2 1 - Frames (Qwen Image 2.1 + Depth Pro 2).json", frames())]
