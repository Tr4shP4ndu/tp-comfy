"""6-mattes: track anything through a video (SAM 3.1, by word or by painting the first frame) and refine the edges (BiRefNet matting);
key a green or blue screen (two small shaders + BiRefNet for the body and the tracking marks)."""
from blocks import body_step, combo, house_workflow, models_hood
from wf import G_RESULT, WORKFLOWS, hf

CLIP_FILE, FIRST_FRAME = "matte_waystation.mp4", "matte_waystation_first_frame.png"


def matte_birefnet(g, x, y, what="loads BiRefNet matting: finds the subject"):
    return g.node("LoadBackgroundRemovalModel", (x, y), (440, 60), [("bg_removal_name", "birefnet_matting.safetensors")], what=what,
                  models=[{"name": "birefnet_matting.safetensors", "directory": "background_removal",
                           "url": "https://huggingface.co/ZhengPeng7/BiRefNet-matting/resolve/main/model.safetensors"}])


def matte_loaders(g, x, y):
    sam = g.node("CheckpointLoaderSimple", (x, y), (440, 110), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")], what="loads SAM 3.1, the tracker",
                 models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
    bir = matte_birefnet(g, x, y + 160, "loads BiRefNet matting, soft hair edges (HAIR DETAIL on)")
    return [sam, bir, g.set_("SAM_MODEL", sam, 0, (x + 470, y + 10)), g.set_("SAM_CLIP", sam, 1, (x + 470, y + 60)),
            g.set_("MATTING_MODEL", bir, 0, (x + 470, y + 170))]


def frames_body(g, x, y, gets):
    comps = g.node("GetVideoComponents", (x, y), (360, 140), [], what="video → frames + fps")
    first = g.node("ImageFromBatch", (x, y + 180), (360, 100), [("batch_index", 0), ("length", 1)], what="the first frame")
    save = g.node("SaveImage", (x, y + 320), (360, 320), [("filename_prefix", "mattes/first_frame")], what="first_frame (paint on this)")
    g.link(gets["VIDEO"], 0, comps, "video")
    g.link(comps, 0, first, "image")
    g.link(first, 0, save, "images")
    return [comps, first, save, g.set_("FRAMES", comps, 0, (x, y + 680)), g.set_("FPS", comps, 2, (x + 200, y + 680))]


def track_body(g, x, y, gets):
    txt = g.node("CLIPTextEncode", (x, y), (380, 100), [("text", "")], what="TRACK, for SAM")
    by_word = g.node("SAM3_VideoTrack", (x, y + 140), (380, 200), [("detection_threshold", 0.5), ("max_objects", 1), ("detect_interval", 1)],
                     what="tracks by word")
    by_paint = g.node("SAM3_VideoTrack", (x, y + 380), (380, 200), [("detection_threshold", 0.5), ("max_objects", 1), ("detect_interval", 1)],
                      what="tracks from the painted mask")
    pick = g.node("ComfySwitchNode", (x + 420, y), (340, 100), [("switch", False)], what="USE PAINTED MASK? painted : word")
    to_mask = g.node("SAM3_TrackToMask", (x + 420, y + 140), (340, 90), [("object_indices", "")], what="every tracked object → mask")
    pv = g.node("SAM3_TrackPreview", (x + 420, y + 270), (340, 320), [("opacity", 0.5), ("fps", 24.0)], what="what it tracked")
    g.link(gets["SAM_CLIP"], 0, txt, "clip")
    g.link(gets["TRACK"], 0, txt, "text", "STRING")
    for tr in (by_word, by_paint):
        g.link(gets["FRAMES"], 0, tr, "images")
        g.link(gets["SAM_MODEL"], 0, tr, "model")
    g.link(txt, 0, by_word, "conditioning")
    g.link(gets["PAINTED"], 0, by_paint, "initial_mask")
    g.link(by_word, 0, pick, "on_false")
    g.link(by_paint, 0, pick, "on_true")
    g.link(gets["USE_PAINTED"], 0, pick, "switch", "BOOLEAN")
    g.link(pick, 0, to_mask, "track_data")
    g.link(pick, 0, pv, "track_data")
    g.link(gets["FRAMES"], 0, pv, "images")
    return [txt, by_word, by_paint, pick, to_mask, pv, g.set_("SAM_MASK", to_mask, 0, (x + 420, y + 630))]


def edges_body(g, x, y, gets):
    rb = g.node("RemoveBackground", (x, y), (380, 70), [], what="soft alpha on every frame")
    grow = g.node("GrowMaskWithBlur", (x, y + 110), (380, 300), [("expand", 16), ("incremental_expandrate", 0.0), ("tapered_corners", True),
                                                                 ("flip_input", False), ("blur_radius", 4.0), ("lerp_alpha", 1.0),
                                                                 ("decay_factor", 1.0), ("fill_holes", False)], what="SAM's mask, grown (room for hair)")
    a_img = g.node("MaskToImage", (x, y + 450), (380, 50), [], what="soft alpha → image")
    b_img = g.node("MaskToImage", (x, y + 540), (380, 50), [], what="grown mask → image")
    mult = g.node("ImageBlend", (x + 420, y), (340, 130), [("blend_factor", 1.0), ("blend_mode", "multiply")], what="soft alpha × grown SAM")
    back = g.node("ImageToMask", (x + 420, y + 170), (340, 80), [("channel", "red")], what="→ mask")
    hsw = g.node("ComfySwitchNode", (x + 420, y + 290), (340, 100), [("switch", True)], what="HAIR DETAIL? refined : SAM")
    g.link(gets["MATTING_MODEL"], 0, rb, "bg_removal_model")
    g.link(gets["FRAMES"], 0, rb, "image")
    g.link(gets["SAM_MASK"], 0, grow, "mask")
    g.link(rb, 0, a_img, "mask")
    g.link(grow, 0, b_img, "mask")
    g.link(a_img, 0, mult, "image1")
    g.link(b_img, 0, mult, "image2")
    g.link(mult, 0, back, "image")
    g.link(gets["SAM_MASK"], 0, hsw, "on_false")
    g.link(back, 0, hsw, "on_true")
    g.link(gets["HAIR"], 0, hsw, "switch", "BOOLEAN")
    return [rb, grow, a_img, b_img, mult, back, hsw, g.set_("MATTE", hsw, 0, (x + 420, y + 430))]


def outputs_body(g, x, y, gets):
    m_img = g.node("MaskToImage", (x, y), (360, 50), [], what="the matte as images")
    m_vid = g.node("CreateVideo", (x, y + 90), (360, 100), [("fps", 24.0)], what="matte video")
    cut = g.node("JoinImageWithAlpha", (x, y + 230), (360, 70), [], what="cut-out (RGBA)")
    inv = g.node("InvertMask", (x + 400, y + 230), (300, 60), [], what="flip it (Join Image with Alpha expects it flipped)")
    size = g.node("GetImageSize", (x, y + 340), (360, 100), [], what="the frames' size")
    red = g.node("EmptyImage", (x, y + 480), (360, 160), [("width", 512), ("height", 512), ("batch_size", 1), ("color", 0xE00000)], what="a red plate")
    over = g.node("ImageCompositeMasked", (x, y + 680), (360, 160), [("x", 0), ("y", 0), ("resize_source", False)], what="subject over red")
    c_vid = g.node("CreateVideo", (x, y + 880), (360, 100), [("fps", 24.0)], what="check video")
    g.link(gets["MATTE"], 0, m_img, "mask")
    g.link(m_img, 0, m_vid, "images")
    g.link(gets["FPS"], 0, m_vid, "fps", "FLOAT")
    g.link(gets["FRAMES"], 0, cut, "image")
    g.link(gets["MATTE"], 0, inv, "mask")
    g.link(inv, 0, cut, "alpha")
    g.link(gets["FRAMES"], 0, size, "image")
    g.link(size, 0, red, "width", "INT")
    g.link(size, 1, red, "height", "INT")
    g.link(size, 2, red, "batch_size", "INT")
    g.link(red, 0, over, "destination")
    g.link(gets["FRAMES"], 0, over, "source")
    g.link(gets["MATTE"], 0, over, "mask")
    g.link(over, 0, c_vid, "images")
    g.link(gets["FPS"], 0, c_vid, "fps", "FLOAT")
    return [m_img, m_vid, cut, inv, size, red, over, c_vid, g.set_("MATTE_IMAGES", m_img, 0, (x + 400, y)), g.set_("MATTE_VIDEO", m_vid, 0, (x + 400, y + 50)),
            g.set_("CUTOUT", cut, 0, (x + 400, y + 100)), g.set_("CHECK_VIDEO", c_vid, 0, (x + 400, y + 150))]


def matte_result(g, x, y, num):
    gets = [g.get(n, (x, yy)) for n, yy in (("CHECK_VIDEO", 0), ("MATTE_VIDEO", 560), ("MATTE_IMAGES", 1120), ("CUTOUT", 1170))]
    s_check = g.node("SaveVideo", (x + 270, 0), (840, 520), [("filename_prefix", "mattes/check"), ("format", "auto"), ("format.codec", "auto")],
                     what="CHECK: subject over red (saved)")
    s_mv = g.node("SaveVideo", (x + 270, 560), (840, 520), [("filename_prefix", "mattes/matte"), ("format", "auto"), ("format.codec", "auto")],
                  what="the matte video (saved)")
    s_seq = g.node("SaveImageAdvanced", (x + 270, 1120), (400, 340), [("filename_prefix", "mattes/matte_seq/matte"), ("format", "png"),
                   ("format.bit_depth", "16-bit"), ("format.input_color_space", "sRGB")], what="matte PNG sequence (16-bit)")
    s_exr = g.node("SaveImageAdvanced", (x + 270, 1500), (400, 280), [("filename_prefix", "mattes/matte_exr/matte"), ("format", "exr"),
                   ("format.bit_depth", "16-bit float"), ("format.input_color_space", "linear")], what="matte EXR sequence (half float)")
    s_cut = g.node("SaveImage", (x + 710, 1120), (400, 340), [("filename_prefix", "mattes/cutout_seq/cutout")], what="cut-out RGBA sequence")
    g.link(gets[0], 0, s_check, "video")
    g.link(gets[1], 0, s_mv, "video")
    g.link(gets[2], 0, s_seq, "images")
    g.link(gets[2], 0, s_exr, "images")
    g.link(gets[3], 0, s_cut, "images")
    members = gets + [s_check, s_mv, s_seq, s_exr, s_cut]
    g.group(f"{num} Result (everything in output/mattes/)", members, G_RESULT)
    return members


def draw_and_track():
    rows = [("Your video", """**VIDEO**: the shot. A result from **4-video** or **9-shots**, a phone video, a plate. Short clips (2–8 s, up to 1080p) keep it fast: every frame is held in memory. The example is Ada walking into the Waystation hall, from **9-shots**.""", 480,
             [("VIDEO", "LoadVideo", 420, [("file", CLIP_FILE), ("upload", "image")], "the shot", None)]),
            ("What to track", """**TRACK** (default): SAM 3.1 finds the best match for the word and follows it: *woman*, *the man in the coat*, *dog*, *red car*. It tracks **one** object; for several, raise **max_objects** in the two *Track* nodes in **②**.

**By painting**: for one specific thing, or when a word picks the wrong one.
1. Run once: the first frame is saved to `output/mattes/first_frame…`.
2. Load it into **PAINT HERE**, right-click → **Open in MaskEditor**, paint over the subject, **Save**.
3. **USE PAINTED MASK** on, and Run.""", 760,
             [("TRACK", "PrimitiveStringMultiline", 90, [("value", "woman")], "a word or a short phrase", None),
              ("USE_PAINTED_MASK", "PrimitiveBoolean", 70, [("value", False)], "off = TRACK, on = your painting", [("USE_PAINTED", 0)]),
              ("PAINT_HERE", "LoadImage", 400, [("image", FIRST_FRAME), ("upload", "image")], "the first frame + your mask", [("PAINTED", 1)])]),
            ("Edges", """**HAIR DETAIL** on: BiRefNet matting computes soft alpha on every frame, kept only where SAM tracked your subject. Hair, fur and motion blur get real soft edges.

Off: SAM's own mask, clean and solid: fine for hard objects (cars, products).

What the subject holds or wears (a bag, an umbrella) counts as part of them.""", 380,
             [("HAIR_DETAIL", "PrimitiveBoolean", 70, [("value", True)], "soft edges for hair and fur", [("HAIR", 0)])])]
    steps = [
        body_step("Frames", "The video becomes a batch of frames (and its fps). The first frame is saved, so you can paint on it.", ("VIDEO",), frames_body, w=630),
        body_step("Track (SAM 3.1)", """**SAM 3.1** follows your subject through every frame. *By word*: the word is encoded with SAM's own text model and the match is tracked with the same identity in every frame. *Painted*: your mask on frame 1 is what it follows. The switch runs only the chosen tracker.""",
                   ("FRAMES", "TRACK", "USE_PAINTED", "PAINTED", "SAM_MODEL", "SAM_CLIP"), track_body),
        body_step("Edges (BiRefNet matting)", """**BiRefNet matting** gives soft alpha (hair, fur) on every frame but doesn't know *which* thing you want; multiplied by SAM's grown mask, it keeps the soft edges only on your subject. Done as images (*Image Blend, multiply*), so a whole batch at once.""",
                   ("FRAMES", "SAM_MASK", "HAIR", "MATTING_MODEL"), edges_body),
        body_step("Make the outputs", """The matte as a video and as images; the **cut-out** (your frames with the matte as alpha); and the subject over **red** to check for holes and chatter.""",
                   ("MATTE", "FRAMES", "FPS"), outputs_body, w=630),
        matte_result,
    ]
    return house_workflow(
        rows, models_hood(matte_loaders), steps,
        """# Draw and track · a matte through a whole shot

Pick something in a video, by **name** or by **painting it on the first frame**, and **SAM 3.1** follows it through every frame. **HAIR DETAIL** refines the edges with BiRefNet matting for soft, hair-accurate mattes.

You get the **matte** (video, 16-bit PNG and half-float EXR sequences), the subject **cut out** on transparency (RGBA sequence) and a **check** video (subject over red).

## Read it left to right
1. **CONTROL PANEL**: VIDEO, what to TRACK (or paint), HAIR DETAIL.
2. **① Frames → ② Track → ③ Edges → ④ Make the outputs → ⑤ Result** (`output/mattes/`).""",
        next_note="""## Next →

- **Comp the subject on a new background**: the cut-out sequence in Nuke / Resolve, or **6-mattes/bgreplace**.
- **Add fire, smoke or sparks** around it: **6-mattes/elements**.
- **Replace or change the subject**: **8-face-body**.
- **Lens and film look** on the comp: **7-finish/lens-film-finish**.

In Nuke: Read the EXR sequence, Copy its red channel into alpha (or Shuffle), then Premult. The EXR is written *linear*: a matte is data (0 = out, 1 = in).""",
        built="""## How this was built

The tracking is ComfyUI's template **Video Segmentation: SAM3**, switched from per-frame detection (*SAM3 Detect*) to real tracking (**SAM3 Video Track**, the same object identity across frames) and given a painted-mask route.

The edge refinement is the idea from **bgreplace** (BiRefNet matting) made subject-aware: BiRefNet alone mattes *every* foreground thing; multiplied by SAM's mask it mattes only yours.

**Try this**: TRACK *coat* or *brass bell*; *expand* 32 in the grow node for big hair; HAIR DETAIL off vs on in the check video.""",
        license_="SAM License (SAM 3.1, commercial use allowed), MIT (BiRefNet).")


# ============================================================================
# Green screen: key the hair, let BiRefNet hold the body and drop the tracking marks
# ============================================================================

GREEN_CLIP, GREEN_BG = "greenscreen_ada.mp4", "shots_waystation.jpg"
SCREENS = ["Green", "Blue"]

PLATE_GLSL = """#version 300 es
precision highp float;
// The screen without the subject: each pixel averages the screen around it, looking wider only where it has to.
uniform sampler2D u_image0;   // the video
uniform sampler2D u_image1;   // BiRefNet matte
uniform int u_int0;           // 0 = green screen, 1 = blue
in vec2 v_texCoord;
layout(location = 0) out vec4 fragColor0;

float screenness(vec3 c) { return u_int0 == 1 ? c.b - max(c.r, c.g) : c.g - max(c.r, c.b); }

float isScreen(vec2 uv) {
    if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return 0.0;
    float m = texture(u_image1, uv).r;                       // keep clear of the subject and its hair
    for (int i = 0; i < 4; i++) {
        float t = float(i) * 1.5708;
        m = max(m, texture(u_image1, uv + 0.015 * vec2(cos(t), sin(t))).r);
    }
    return m < 0.02 ? smoothstep(0.06, 0.12, screenness(texture(u_image0, uv).rgb)) : 0.0;
}

void main() {
    vec3 found = vec3(0.0);
    float have = 0.0;
    float radius = 0.03;
    for (int ring = 0; ring < 5; ring++) {
        vec3 sum = vec3(0.0);
        float w = 0.0;
        for (int i = 0; i < 64; i++) {
            float t = float(i) * 2.39996323;
            vec2 o = v_texCoord + vec2(cos(t), sin(t)) * sqrt((float(i) + 0.5) / 64.0) * radius;
            float k = isScreen(o);
            sum += texture(u_image0, o).rgb * k;
            w += k;
        }
        float take = (1.0 - have) * smoothstep(0.0, 12.0, w);
        if (w > 0.0) found += sum / w * take;
        have += take;
        radius *= 2.1;
    }
    fragColor0 = vec4(have > 0.0 ? found / have : (u_int0 == 1 ? vec3(0.1, 0.2, 0.6) : vec3(0.2, 0.6, 0.2)), 1.0);
}
"""

KEY_GLSL = """#version 300 es
precision highp float;
uniform sampler2D u_image0;   // the video
uniform sampler2D u_image1;   // the clean screen
uniform sampler2D u_image2;   // BiRefNet matte
uniform sampler2D u_image3;   // the new background
uniform vec2 u_resolution;
uniform int u_int0;           // 0 = green screen, 1 = blue
uniform float u_float0;       // KEY BLACK: below this is background
uniform float u_float1;       // KEY WHITE: above this is solid
uniform float u_float2;       // GROW: pixels around BiRefNet's matte where the key counts
uniform float u_float3;       // DESPILL: 0 = off, 1 = no screen colour left
in vec2 v_texCoord;
layout(location = 0) out vec4 fragColor0;   // the matte
layout(location = 1) out vec4 fragColor1;   // the subject, screen colour removed
layout(location = 2) out vec4 fragColor2;   // over the new background
layout(location = 3) out vec4 fragColor3;   // over red

float screenness(vec3 c) { return u_int0 == 1 ? c.b - max(c.r, c.g) : c.g - max(c.r, c.b); }

vec2 tap(int i, float n, float r) {
    float t = float(i) * 2.39996323;
    return vec2(cos(t), sin(t)) * sqrt((float(i) + 0.5) / n) * r / u_resolution;
}

vec3 despill(vec3 c) {
    if (u_int0 == 1) { float lim = mix(max(c.r, c.g), 0.5 * (c.r + c.g), 0.5); c.b = mix(c.b, min(c.b, lim), u_float3); }
    else             { float lim = mix(max(c.r, c.b), 0.5 * (c.r + c.b), 0.5); c.g = mix(c.g, min(c.g, lim), u_float3); }
    return c;
}

void main() {
    vec2 uv = v_texCoord;
    vec3 plate = texture(u_image0, uv).rgb;
    vec3 screen = texture(u_image1, uv).rgb;

    // The key: how much of the screen's colour is left in this pixel
    float a = 1.0 - max(screenness(plate), 0.0) / max(screenness(screen), 0.05);
    // Where the screen falls into shadow there is little colour left to measure: compare how pure it is instead
    float bright = max(plate.r, max(plate.g, plate.b));
    float pure = screenness(plate) / max(bright, 0.01), pureScreen = screenness(screen) / max(max(screen.r, max(screen.g, screen.b)), 0.01);
    float shade = 1.0 - smoothstep(0.1, 0.25, bright);
    a = min(a, mix(1.0, 1.0 - clamp(pure / max(pureScreen, 0.05), 0.0, 1.0), shade));
    a = clamp((a - u_float0) / max(u_float1 - u_float0, 1e-3), 0.0, 1.0);

    // BiRefNet: solid well inside the subject, nothing far from it (tracking marks, stands, the edge of the screen)
    float inside = 1.0, near = 0.0;
    for (int i = 0; i < 64; i++) inside = min(inside, texture(u_image2, uv + tap(i, 64.0, 14.0)).r);
    for (int i = 0; i < 192; i++) near = max(near, texture(u_image2, uv + tap(i, 192.0, u_float2)).r);
    a = max(a * smoothstep(0.02, 0.15, near), smoothstep(0.9, 0.98, inside));

    // Take the old screen out of the soft edges, then its spill
    vec3 light = min(despill(max(plate - (1.0 - a) * screen, vec3(0.0))), vec3(a));   // never more light than the matte allows
    // The thinnest hairs keep their brightness but not a leftover tint (pink on green screens, yellow on blue)
    light = mix(vec3(dot(light, vec3(0.299, 0.587, 0.114))), light, smoothstep(0.0, 0.6, a));
    vec3 subject = a > 0.004 ? clamp(light / a, 0.0, 1.0) : vec3(0.0);

    fragColor0 = vec4(vec3(a), 1.0);
    fragColor1 = vec4(subject, 1.0);
    fragColor2 = vec4(clamp(light + (1.0 - a) * texture(u_image3, uv).rgb, 0.0, 1.0), 1.0);
    fragColor3 = vec4(clamp(light + (1.0 - a) * vec3(0.75, 0.05, 0.05), 0.0, 1.0), 1.0);
}
"""


def shader(g, pos, size, code, images, floats=(), ints=(), custom=None, what=""):
    """A GLSL Shader node with its inputs linked: images/floats/ints are lists of (node, slot)."""
    socks = ([{"name": f"images.image{i}", "type": "IMAGE", "shape": 7, "label": f"image{i}"} for i in range(len(images))]
             + [{"name": f"floats.u_float{i}", "type": "FLOAT", "shape": 7, "label": f"u_float{i}"} for i in range(len(floats))]
             + [{"name": f"ints.u_int{i}", "type": "INT", "shape": 7, "label": f"u_int{i}"} for i in range(len(ints))])
    mode = [("size_mode", "custom"), ("size_mode.width", custom[0]), ("size_mode.height", custom[1])] if custom else [("size_mode", "from_input")]
    n = g.node("GLSLShader", pos, size, [("fragment_shader", code)] + mode, what=what, sockets=socks)
    for kind, items in (("images.image", images), ("floats.u_float", floats), ("ints.u_int", ints)):
        for i, (src, slot) in enumerate(items):
            g.link(src, slot, n, f"{kind}{i}")
    return n


def green_frames(g, x, y, gets):
    comps = g.node("GetVideoComponents", (x, y), (360, 140), [], what="video → frames + fps")
    size = g.node("GetImageSize", (x, y + 190), (360, 100), [], what="the frames' size and count")
    fit = g.node("ImageScale", (x, y + 340), (360, 190), [("upscale_method", "lanczos"), ("width", 1920), ("height", 1080), ("crop", "center")],
                 what="BACKGROUND fills the frame")
    rep = g.node("RepeatImageBatch", (x, y + 580), (360, 80), [("amount", 1)], what="one copy per frame")
    g.link(gets["VIDEO"], 0, comps, "video")
    g.link(comps, 0, size, "image")
    g.link(gets["BACKGROUND"], 0, fit, "image")
    g.link(size, 0, fit, "width", "INT")
    g.link(size, 1, fit, "height", "INT")
    g.link(fit, 0, rep, "image")
    g.link(size, 2, rep, "amount", "INT")
    return [comps, size, fit, rep, g.set_("FRAMES", comps, 0, (x, y + 710)), g.set_("FPS", comps, 2, (x + 200, y + 710)),
            g.set_("NEW_BG", rep, 0, (x, y + 760))]


def green_guide(g, x, y, gets):
    rb = g.node("RemoveBackground", (x, y), (400, 70), [], what="where the subject is, every frame")
    img = g.node("MaskToImage", (x, y + 120), (400, 50), [], what="as a picture, for the shaders")
    clean = shader(g, (x, y + 220), (400, 420), PLATE_GLSL, [(gets["FRAMES"], 0), (img, 0)], ints=[(gets["SCREEN_INDEX"], 0)], custom=(256, 144),
                   what="the screen without the subject")
    soft = g.node("ImageBlur", (x, y + 690), (400, 90), [("blur_radius", 6), ("sigma", 3.0)], what="smooth: only the lighting stays")
    see = g.node("PreviewImage", (x + 440, y), (360, 420), [], what="the clean screen: no trace of the subject")
    g.link(gets["MATTING_MODEL"], 0, rb, "bg_removal_model")
    g.link(gets["FRAMES"], 0, rb, "image")
    g.link(rb, 0, img, "mask")
    g.link(clean, 0, soft, "image")
    g.link(soft, 0, see, "images")
    return [rb, img, clean, soft, see, g.set_("GUIDE", img, 0, (x + 440, y + 470)), g.set_("CLEAN_SCREEN", soft, 0, (x + 440, y + 520))]


def green_key(g, x, y, gets):
    key = shader(g, (x, y), (460, 560), KEY_GLSL, [(gets[k], 0) for k in ("FRAMES", "CLEAN_SCREEN", "GUIDE", "NEW_BG")],
                 [(gets[k], 0) for k in ("KEY_BLACK", "KEY_WHITE", "GROW", "DESPILL")], [(gets["SCREEN_INDEX"], 0)], what="the key, the despill and the comp")
    mask = g.node("ImageToMask", (x + 500, y), (340, 80), [("channel", "red")], what="matte → mask")
    subj = g.node("SplitImageWithAlpha", (x + 500, y + 130), (340, 60), [], what="the subject's colour (RGB)")
    cut = g.node("JoinImageWithAlpha", (x + 500, y + 240), (340, 70), [], what="cut-out (RGBA)")
    inv = g.node("InvertMask", (x + 500, y + 620), (340, 60), [], what="flip it (Join Image with Alpha expects it flipped)")
    vids = []
    for i, (slot, name, what) in enumerate(((0, "MATTE_VIDEO", "matte video"), (2, "COMP_VIDEO", "comp video"), (3, "CHECK_VIDEO", "check video"))):
        rgb = g.node("SplitImageWithAlpha", (x + 880, y + i * 260), (340, 60), [], what=f"{what}: RGB only")
        v = g.node("CreateVideo", (x + 880, y + i * 260 + 100), (340, 100), [("fps", 24.0)], what=what)
        g.link(key, slot, rgb, "image")
        g.link(rgb, 0, v, "images")
        g.link(gets["FPS"], 0, v, "fps", "FLOAT")
        vids += [rgb, v, g.set_(name, v, 0, (x + 500, y + 460 + i * 50))]
        if slot == 0:
            vids.append(g.set_("MATTE_IMAGES", rgb, 0, (x + 500, y + 410)))
    g.link(key, 0, mask, "image")
    g.link(key, 1, subj, "image")
    g.link(subj, 0, cut, "image")
    g.link(mask, 0, inv, "mask")
    g.link(inv, 0, cut, "alpha")
    return [key, mask, subj, cut, inv, *vids, g.set_("CUTOUT", cut, 0, (x + 500, y + 360))]


def green_result(g, x, y, num, out="green-screen"):
    gets = [g.get(n, (x, yy)) for n, yy in (("COMP_VIDEO", 0), ("CHECK_VIDEO", 560), ("MATTE_VIDEO", 0 + 610), ("MATTE_IMAGES", 1120), ("CUTOUT", 1170))]
    vid = lambda pos, name, what: g.node("SaveVideo", pos, (840, 520), [("filename_prefix", f"{out}/{name}"), ("format", "auto"), ("format.codec", "auto")], what=what)
    comp = vid((x + 270, 0), "comp", "over your BACKGROUND (saved)")
    check = vid((x + 270, 560), "check", "CHECK: subject over red (saved)")
    matte = vid((x + 1150, 0), "matte", "the matte video (saved)")
    seq = g.node("SaveImageAdvanced", (x + 270, 1120), (400, 340), [("filename_prefix", f"{out}/matte_seq/matte"), ("format", "png"),
                 ("format.bit_depth", "16-bit"), ("format.input_color_space", "sRGB")], what="matte PNG sequence (16-bit)")
    cut = g.node("SaveImage", (x + 710, 1120), (400, 340), [("filename_prefix", f"{out}/cutout_seq/cutout")], what="cut-out RGBA sequence, despilled")
    for src, dst, name in zip(gets, (comp, check, matte, seq, cut), ("video", "video", "video", "images", "images")):
        g.link(src, 0, dst, name)
    members = gets + [comp, check, matte, seq, cut]
    g.group(f"{num} Result (everything in output/{out}/)", members, G_RESULT)
    return members


def green_loaders(g, x, y):
    bir = matte_birefnet(g, x, y)
    return [bir, g.set_("MATTING_MODEL", bir, 0, (x + 470, y + 10))]


def green_screen():
    rows = [("Your shot", """**VIDEO**: something filmed on a green or blue screen. Every frame is held in memory: 2–8 s at up to 2K at a time.

**SCREEN**: the colour of the screen.""", 620,
             [("VIDEO", "LoadVideo", 420, [("file", GREEN_CLIP), ("upload", "image")], "the green screen shot", None),
              ("SCREEN", "CustomCombo", 110, combo(SCREENS), "the screen's colour", [("SCREEN_NAME", 0), ("SCREEN_INDEX", 1)])]),
            ("The new background", """**BACKGROUND**: a still to put behind (scaled and cropped to fill). It is only for the comp video: the matte and the cut-out don't depend on it.""", 420,
             [("BACKGROUND", "LoadImage", 400, [("image", GREEN_BG), ("upload", "image")], "what goes behind", None)]),
            ("The key", """Look at the **check** video (over red) and change one at a time:

- Haze or noise in the background → **KEY BLACK** up (0.12).
- See-through patches in the hair → **KEY WHITE** down (0.85).
- Long hair cut off → **GROW** up. Tracking marks showing close to the subject → **GROW** down.
- Green or blue tint on the edges → **DESPILL** 1. Clothes of that colour going grey → lower it.""", 560,
             [("KEY_BLACK", "PrimitiveFloat", 90, [("value", 0.08)], "below this = background", None),
              ("KEY_WHITE", "PrimitiveFloat", 90, [("value", 0.92)], "above this = solid", None),
              ("GROW", "PrimitiveFloat", 90, [("value", 60.0)], "pixels around the subject where the key counts", None),
              ("DESPILL", "PrimitiveFloat", 90, [("value", 1.0)], "0 = off, 1 = no screen colour left", None)])]
    steps = [
        body_step("Frames", "The video becomes a batch of frames, and BACKGROUND is fitted to their size.", ("VIDEO", "BACKGROUND"), green_frames, w=630),
        body_step("Find the subject and the clean screen", """**BiRefNet matting** finds the subject. The first shader then rebuilds the **empty screen** behind it, frame by frame, from the screen around it: that's how an unevenly lit screen still keys. It's small (256 × 144) on purpose: only the lighting matters.""",
                  ("FRAMES", "MATTING_MODEL", "SCREEN_INDEX"), green_guide),
        body_step("Key, despill, comp", """The second shader compares every pixel with the clean screen: **the more of its colour is left, the more transparent**. That measures hair and motion blur instead of guessing them. BiRefNet's matte then does what a key can't: it fills the body (**solid inside**) and removes everything far away (**tracking marks, stands**). Last, the screen's colour is taken out of the edges.""",
                  ("FRAMES", "CLEAN_SCREEN", "GUIDE", "NEW_BG", "KEY_BLACK", "KEY_WHITE", "GROW", "DESPILL", "SCREEN_INDEX", "FPS"), green_key),
        green_result,
    ]
    return house_workflow(
        rows, models_hood(green_loaders), steps,
        """# Green screen · key hair cleanly

A shot on a green or blue screen becomes a **matte**, a despilled **cut-out** and a **comp** over your background. For hair, a real key still beats the AI matting models we tried: it *measures* each strand. BiRefNet helps where keys fail: holes in the body and tracking marks.

**No green screen?** Use **6-mattes/draw-and-track** (one subject, by name) or **6-mattes/bgreplace** (LTX Alpha Gen: the finest hair, minutes per clip).

## Read it left to right
1. **CONTROL PANEL**: VIDEO, SCREEN, BACKGROUND, the key.
2. **① Frames → ② Clean screen → ③ Key → ④ Result** (`output/green-screen/`).""",
        next_note="""## Next →

- **Lens and film look** on the comp: **7-finish/lens-film-finish**.
- **Add smoke, fire, dust**: **6-mattes/elements**.
- **Match the light** of the new background: **2-edit/studio-light** for stills.

In Nuke: the cut-out PNGs are **unpremultiplied** (Read → Premult → Merge). The matte sequence is 16-bit: shuffle its red channel into alpha.""",
        built="""## How this was built

ComfyUI has no keyer, so this is two small **GLSL Shader** nodes (core). Open them to read the code: it's commented.

We compared mattes on a fast hair whip with an uneven screen and tracking marks (81 frames, 2K). BiRefNet V2 and BEN3 cut the hair hard-edged, BiRefNet matting lost the thinnest strands, AlphaAnything cut out parts of the subject. The key kept the most hair.""",
        license_="MIT (BiRefNet matting).")


def build():
    return [(WORKFLOWS / "6-mattes/draw-and-track/Draw and track (SAM 3.1 + BiRefNet).json", draw_and_track()),
            (WORKFLOWS / "6-mattes/green-screen/Green screen (key + BiRefNet).json", green_screen())]
