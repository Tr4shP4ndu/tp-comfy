"""6-mattes/bgreplace: a new background behind someone, without a green screen. It replaced two hand-made
files, BGReplace - Matte and - Comp (in git up to 4af72e2): BiRefNet or LTX-2.5 Alpha Gen makes the matte, one shader does the comp."""
from blocks import LTX_REPO, body_step, combo, house_workflow, math_sockets, models_hood
from specs.mattes import matte_birefnet, shader
from wf import G_RESULT, WORKFLOWS, hf

MATTES = ["BiRefNet (fast)", "LTX Alpha Gen (more strands, slow)"]

SOLID_GLSL = """#version 300 es
precision highp float;

// Solid centre: LTX draws the finest hair, but can leave hair over the face half see-through.
// Well inside the subject (BiRefNet says solid for u_float0 pixels around), the matte becomes 1. The edges stay LTX's.
uniform sampler2D u_image0;  // LTX matte
uniform sampler2D u_image1;  // BiRefNet matte
uniform vec2 u_resolution;
uniform float u_float0;      // distance from the edge, in pixels (0 = off)

in vec2 v_texCoord;
layout(location = 0) out vec4 fragColor0;

void main() {
    float a = texture(u_image0, v_texCoord).r;
    if (u_float0 > 0.5) {
        float inside = 0.0;
        // average of a few "is it solid all around" tests, so the filled area has a soft border
        for (int k = 0; k < 4; k++) {
            float r = u_float0 * (0.55 + 0.3 * float(k)), m = 1.0;
            for (int i = 0; i < 40; i++) {
                float t = float(i) * 2.39996323;
                m = min(m, texture(u_image1, v_texCoord + vec2(cos(t), sin(t)) * sqrt((float(i) + 0.5) / 40.0) * r / u_resolution).r);
            }
            inside += smoothstep(0.93, 0.98, m) * 0.25;
        }
        a = max(a, inside);
    }
    fragColor0 = vec4(vec3(a), 1.0);
}
"""

CHECK_GLSL = """#version 300 es
precision highp float;

// Matte check: the plate over flat red through the matte. Holes and white fringes show up clearly.
uniform sampler2D u_image0;  // plate
uniform sampler2D u_image1;  // matte

in vec2 v_texCoord;
layout(location = 0) out vec4 fragColor0;

void main() {
    vec3 plate = texture(u_image0, v_texCoord).rgb;
    float a = texture(u_image1, v_texCoord).r;
    fragColor0 = vec4(mix(vec3(0.75, 0.05, 0.05), plate, a), 1.0);
}
"""

COMP_GLSL = """#version 300 es
precision highp float;

// BG Replace comp: the plate over a new background, through the matte.
//   u_image0 = plate, u_image1 = matte (white = keep), u_image2 = new background (same size as the plate)
//   fragColor0 = comp, fragColor1 = the matte after black/white point

uniform sampler2D u_image0;
uniform sampler2D u_image1;
uniform sampler2D u_image2;
uniform vec2 u_resolution;

uniform float u_float0;  // matte black point   (0)    raise to clean grey noise out of the background
uniform float u_float1;  // matte white point   (1)    lower to make a soft core solid
uniform float u_float2;  // edge fix            (1)    0 = plain over, 1 = swap the old background out of soft edges
uniform float u_float3;  // edge fix radius px  (12)   how far to look for old-background colour
uniform float u_float4;  // light wrap          (0.15) new background bleeding onto the edges
uniform float u_float5;  // light wrap radius px (24)
uniform float u_float6;  // bg defocus px       (0)    blur the new background
uniform float u_float7;  // bg exposure stops   (0)

in vec2 v_texCoord;
layout(location = 0) out vec4 fragColor0;
layout(location = 1) out vec4 fragColor1;

const int TAPS = 48;
const float GOLDEN_ANGLE = 2.39996323;

float matte(vec2 uv) {
    float a = texture(u_image1, uv).r;
    return clamp((a - u_float0) / max(u_float1 - u_float0, 1e-4), 0.0, 1.0);
}

// Tap i of a golden-angle spiral filling a disc of radius r pixels
vec2 tap(int i, float r) {
    float t = (float(i) + 0.5) / float(TAPS);
    float angle = float(i) * GOLDEN_ANGLE;
    return vec2(cos(angle), sin(angle)) * sqrt(t) * r / u_resolution;
}

vec3 newBackground(vec2 uv, float radius) {
    vec3 c = vec3(0.0);
    if (radius < 0.5) {
        c = texture(u_image2, uv).rgb;
    } else {
        for (int i = 0; i < TAPS; i++) c += texture(u_image2, uv + tap(i, radius)).rgb;
        c /= float(TAPS);
    }
    return c * exp2(u_float7);
}

void main() {
    vec2 uv = v_texCoord;
    vec3 plate = texture(u_image0, uv).rgb;
    float a = matte(uv);
    vec3 bg = newBackground(uv, u_float6);

    vec3 comp = plate * a + bg * (1.0 - a);

    // Edge fix: soft edges still carry the old background (white tiles behind hair).
    // Estimate it from nearby background-only pixels and swap it for the new one:
    //   plate = a*fg + (1-a)*oldBg  ->  a*fg + (1-a)*newBg = over + (1-a)*(plate - oldBg)
    if (u_float2 > 0.0 && a > 0.0 && a < 1.0) {
        vec3 sum = vec3(0.0);
        float weight = 0.0;
        for (int i = 0; i < TAPS; i++) {
            vec2 o = uv + tap(i, u_float3);
            float k = pow(1.0 - matte(o), 4.0);
            sum += texture(u_image0, o).rgb * k;
            weight += k;
        }
        if (weight > 1e-3) {
            vec3 oldBg = sum / weight;
            // Fade in over the first 5% of alpha so background texture does not leak through clean areas
            float amount = u_float2 * smoothstep(0.0, 0.05, a);
            comp = max(comp + amount * (1.0 - a) * (plate - oldBg), vec3(0.0));
        }
    }

    // Light wrap: blurred new background over the inside of the edge
    if (u_float4 > 0.0 && a > 0.0) {
        vec3 wrapBg = vec3(0.0);
        float wrapA = 0.0;
        for (int i = 0; i < TAPS; i++) {
            vec2 o = uv + tap(i, u_float5);
            wrapBg += texture(u_image2, o).rgb;
            wrapA += matte(o);
        }
        wrapBg = wrapBg / float(TAPS) * exp2(u_float7);
        wrapA /= float(TAPS);
        comp = mix(comp, wrapBg, clamp(u_float4 * a * (1.0 - wrapA) * 2.0, 0.0, 1.0));
    }

    fragColor0 = vec4(comp, 1.0);
    fragColor1 = vec4(vec3(a), 1.0);
}
"""


def loaders(g, x, y):
    bir = matte_birefnet(g, x, y)
    unet = g.node("UNETLoader", (x, y + 110), (440, 90), [("unet_name", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads LTX-2.5 (only for Alpha Gen)", models=hf(LTX_REPO, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"))
    lora = g.node("LTXICLoRALoaderModelOnly", (x, y + 250), (440, 110), [("lora_name", "ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors"), ("strength_model", 1.0)],
                  what="teaches LTX to draw mattes", models=hf("Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen", "ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors", "loras"))
    clip = g.node("CLIPLoader", (x, y + 410), (440, 110), [("clip_name", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"), ("type", "ltxv"), ("device", "default")],
                  what="loads its text model (Gemma 4 12B)", models=hf(LTX_REPO, "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, y + 570), (440, 60), [("vae_name", "ltx-2.5-video-vae-bf16.safetensors")], what="the video VAE",
                 models=hf(LTX_REPO, "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"))
    g.link(unet, 0, lora, "model")
    sx = x + 470
    return [bir, unet, lora, clip, vae, g.set_("MATTING_MODEL", bir, 0, (sx, y + 10)), g.set_("LTX_MODEL", lora, 0, (sx, y + 260)),
            g.set_("LTX_DOWNSCALE", lora, 1, (sx, y + 310)), g.set_("LTX_CLIP", clip, 0, (sx, y + 420)), g.set_("LTX_VAE", vae, 0, (sx, y + 580))]


def frames_body(g, x, y, gets):
    cut = g.node("Video Slice", (x, y), (360, 130), [("start_time", 0.0), ("duration", 0.0), ("strict_duration", False)], what="the part of your shot")
    comps = g.node("GetVideoComponents", (x, y + 180), (360, 140), [], what="its frames, sound and frame rate")
    crop = g.node("ImageCrop", (x + 400, y), (360, 170), [("width", 960), ("height", 1080), ("x", 0), ("y", 0)], what="the CROP area")
    pick = g.node("ComfySwitchNode", (x + 400, y + 220), (360, 100), [("switch", False)], what="CROP? the area : the whole frame")
    first = g.node("ImageFromBatch", (x, y + 370), (360, 100), [("batch_index", 0), ("length", 1)], what="the first frame")
    see = g.node("PreviewImage", (x + 400, y + 370), (460, 340), [], what="what gets a new background")
    g.link(gets["VIDEO"], 0, cut, "video")
    g.link(gets["START"], 0, cut, "start_time", "FLOAT")
    g.link(gets["DURATION"], 0, cut, "duration", "FLOAT")
    g.link(cut, 0, comps, "video")
    g.link(comps, 0, crop, "image")
    for key, name in (("CROP_WIDTH", "width"), ("CROP_HEIGHT", "height"), ("CROP_X", "x"), ("CROP_Y", "y")):
        g.link(gets[key], 0, crop, name, "INT")
    g.link(comps, 0, pick, "on_false")
    g.link(crop, 0, pick, "on_true")
    g.link(gets["CROP"], 0, pick, "switch", "BOOLEAN")
    g.link(pick, 0, first, "image")
    g.link(first, 0, see, "images")
    return [cut, comps, crop, pick, first, see, g.set_("FULL_FRAMES", comps, 0, (x, y + 520)), g.set_("AUDIO", comps, 1, (x, y + 570)),
            g.set_("FPS", comps, 2, (x, y + 620)), g.set_("FRAMES", pick, 0, (x, y + 670))]


def background_body(g, x, y, gets):
    flip = g.node("ImageFlip", (x, y), (360, 70), [("flip_method", "y-axis: horizontally")], what="mirrored")
    pick = g.node("ComfySwitchNode", (x, y + 120), (360, 100), [("switch", False)], what="FLIP BACKGROUND? mirrored : as it is")
    size = g.node("GetImageSize", (x, y + 270), (360, 100), [], what="your shot's size and length")
    fit = g.node("ImageScale", (x, y + 420), (360, 190), [("upscale_method", "lanczos"), ("width", 1920), ("height", 1080), ("crop", "center")],
                 what="BACKGROUND fills the frame")
    rep = g.node("RepeatImageBatch", (x + 400, y), (360, 80), [("amount", 1)], what="one copy per frame")
    see = g.node("PreviewImage", (x + 400, y + 180), (460, 340), [], what="the new background, in your shot's shape")
    g.link(gets["BACKGROUND"], 0, flip, "image")
    g.link(gets["BACKGROUND"], 0, pick, "on_false")
    g.link(flip, 0, pick, "on_true")
    g.link(gets["FLIP_BACKGROUND"], 0, pick, "switch", "BOOLEAN")
    g.link(gets["FRAMES"], 0, size, "image")
    g.link(pick, 0, fit, "image")
    g.link(size, 0, fit, "width", "INT")
    g.link(size, 1, fit, "height", "INT")
    g.link(fit, 0, rep, "image")
    g.link(size, 2, rep, "amount", "INT")
    g.link(fit, 0, see, "images")
    return [flip, pick, size, fit, rep, see, g.set_("NEW_BG", rep, 0, (x + 400, y + 110))]


def birefnet_body(g, x, y, gets):
    rb = g.node("RemoveBackground", (x, y), (380, 70), [], what="how solid each pixel is, frame by frame")
    img = g.node("MaskToImage", (x, y + 120), (380, 50), [], what="the matte as pictures")
    g.link(gets["MATTING_MODEL"], 0, rb, "bg_removal_model")
    g.link(gets["FRAMES"], 0, rb, "image")
    g.link(rb, 0, img, "mask")
    return [rb, img, g.set_("BIREFNET_MATTE", img, 0, (x, y + 220))]


def math(g, pos, expression, what, *values):
    n = g.node("ComfyMathExpression", pos, (360, 110), [("expression", expression)], what=what, sockets=math_sockets(len(values)))
    for letter, (src, slot) in zip("abc", values):
        g.link(src, slot, n, f"values.{letter}")
    return n


def batch(g, pos, src, what, index=0, length=1):
    n = g.node("ImageFromBatch", pos, (360, 100), [("batch_index", index), ("length", length)], what=what)
    g.link(src, 0, n, "image")
    return n


def prepare_body(g, x, y, gets):
    c2, c3 = x + 400, x + 800
    small = g.node("ResizeImageMaskNode", (x, y), (360, 130), [("resize_type", "scale shorter dimension"), ("resize_type.shorter_size", 768), ("scale_method", "lanczos")],
                   what="the short side at LTX SIZE")
    fit = g.node("ResizeImageMaskNode", (x, y + 180), (360, 130), [("resize_type", "scale to multiple"), ("resize_type.multiple", 32), ("scale_method", "lanczos")],
                 what="sides in steps of 32, as LTX needs")
    size = g.node("GetImageSize", (x, y + 360), (360, 100), [], what="width, height, number of frames")
    g.link(gets["FRAMES"], 0, small, "input")
    g.link(gets["LTX_SIZE"], 0, small, "resize_type.shorter_size", "INT")
    g.link(small, 0, fit, "input")
    g.link(fit, 0, size, "image")
    total = math(g, (c2, y), "(8*ceil((a-1)/8)+1) if a<=81 else 1+80*ceil((a-1)/80)", "length that fits whole chunks (81, 161, 241 …)", (size, 2))
    chunk = math(g, (c2, y + 160), "min(81, a)", "one chunk: 81 frames at most", (total, 1))
    end = math(g, (c2, y + 320), "max(a-1, 1)", "where the loop stops", (total, 1))
    extra = math(g, (c2, y + 480), "b - a + 1", "how many frames to add at the end", (size, 2), (total, 1))
    last = batch(g, (c3, y), fit, "the last frame", -1)
    rep = g.node("RepeatImageBatch", (c3, y + 150), (360, 80), [("amount", 1)], what="repeated, to fill the last chunk")
    join = g.node("BatchImagesNode", (c3, y + 280), (360, 80), [], what="added to the end",
                  sockets=[{"name": f"images.image{i}", "type": "IMAGE", "shape": 7, "label": f"image{i}"} for i in range(2)])
    trim = batch(g, (c3, y + 410), join, "exactly the length LTX needs")
    g.link(last, 0, rep, "image")
    g.link(extra, 1, rep, "amount", "INT")
    g.link(fit, 0, join, "images.image0")
    g.link(rep, 0, join, "images.image1")
    g.link(total, 1, trim, "length", "INT")
    sets = [g.set_("LTX_FRAMES", trim, 0, (c3, y + 560)), g.set_("CHUNK_LENGTH", chunk, 1, (c3, y + 610)), g.set_("LOOP_END", end, 1, (c3, y + 660)),
            g.set_("LTX_WIDTH", size, 0, (x, y + 510)), g.set_("LTX_HEIGHT", size, 1, (x, y + 560)), g.set_("FRAME_COUNT", size, 2, (x, y + 610))]
    return [small, fit, size, total, chunk, end, extra, last, rep, join, trim, *sets]


def ltx_body(g, x, y, gets):
    c2, c3, c4, c5 = x + 400, x + 800, x + 1200, x + 1600
    pos = g.node("CLIPTextEncode", (x, y), (360, 100), [("text", "")], what="empty on purpose: Alpha Gen needs no prompt")
    neg = g.node("CLIPTextEncode", (x, y + 150), (360, 100), [("text", "worst quality, inconsistent motion, blurry, jittery, distorted")], what="what to avoid")
    cond = g.node("LTXVConditioning", (x, y + 300), (360, 90), [("frame_rate", 24.0)], what="the model's own frame rate (keep 24)")
    pin0 = batch(g, (x, y + 440), gets["LTX_FRAMES"], "a stand-in for the first round")
    start = g.node("StartLoop", (x, y + 590), (360, 260), [("mode", "For"), ("mode.start_iteration_index", 0), ("mode.max_iteration", 4), ("mode.step", 80), ("cache_iterations", False)],
                   what="LOOP START: one round per chunk")
    cut = batch(g, (c2, y), gets["LTX_FRAMES"], "this chunk of your shot")
    empty = g.node("EmptyLTXVLatentVideo", (c2, y + 150), (360, 150), [("width", 768), ("height", 512), ("length", 97), ("batch_size", 1)], what="an empty video to fill")
    guide = g.node("LTXAddVideoICLoRAGuide", (c2, y + 350), (360, 340), [("frame_idx", 0), ("strength", 1.0), ("latent_downscale_factor", 1.0), ("crop", "disabled"),
                   ("use_tiled_encode", True), ("tile_size", 256), ("tile_overlap", 64)], what="shows LTX your shot")
    pin = g.node("LTXVImgToVideoInplace", (c3, y), (360, 150), [("strength", 1.0), ("bypass", False)], what="starts from the last matte of the chunk before")
    noise = g.node("RandomNoise", (c3, y + 200), (360, 90), [("noise_seed", 1234), ("control_after_generate", "fixed")], what="the seed")
    sampler = g.node("KSamplerSelect", (c3, y + 340), (360, 60), [("sampler_name", "euler")], what="the sampler")
    sigmas = g.node("ManualSigmas", (c3, y + 450), (360, 90), [("sigmas", "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")], what="8 steps")
    guider = g.node("CFGGuider", (c3, y + 590), (360, 100), [("cfg", 1.0)], what="CFG 1: the fast model")
    run = g.node("SamplerCustomAdvanced", (c4, y), (360, 120), [], what="draws the matte")
    crop = g.node("LTXVCropGuides", (c4, y + 170), (360, 80), [], what="takes your shot out again")
    dec = g.node("VAEDecodeTiled", (c4, y + 300), (360, 160), [("tile_size", 512), ("overlap", 64), ("temporal_size", 128), ("temporal_overlap", 32)],
                 what="to pictures (lower the tiles if memory runs out)")
    skip = math(g, (c4, y + 510), "1 - a", "skip 1 frame, except in the first round", (start, 1))
    keep = batch(g, (c5, y), dec, "only the new frames")
    last = batch(g, (c5, y + 150), dec, "the last frame", -1)
    nextpin = g.node("LTXVPreprocess", (c5, y + 300), (360, 60), [("img_compression", 18)], what="ready for the next round")
    end = g.node("EndLoop", (c5, y + 410), (360, 110), [("accumulate", True)], what="LOOP END: collects every chunk")
    join = g.node("RebatchImages", (c5, y + 570), (360, 60), [("batch_size", 4096)], what="one long matte")
    final = batch(g, (c5, y + 680), join, "without the added frames")
    for enc in (pos, neg):
        g.link(gets["LTX_CLIP"], 0, enc, "clip")
    g.link(pos, 0, cond, "positive")
    g.link(neg, 0, cond, "negative")
    g.link(pin0, 0, start, "initial_iteration_value")
    g.link(gets["LOOP_END"], 0, start, "mode.max_iteration", "INT")
    g.link(start, 0, cut, "batch_index", "INT")
    g.link(gets["CHUNK_LENGTH"], 0, cut, "length", "INT")
    g.link(gets["LTX_WIDTH"], 0, empty, "width", "INT")
    g.link(gets["LTX_HEIGHT"], 0, empty, "height", "INT")
    g.link(gets["CHUNK_LENGTH"], 0, empty, "length", "INT")
    g.link(cond, 0, guide, "positive")
    g.link(cond, 1, guide, "negative")
    g.link(gets["LTX_VAE"], 0, guide, "vae")
    g.link(empty, 0, guide, "latent")
    g.link(cut, 0, guide, "image")
    g.link(gets["LTX_DOWNSCALE"], 0, guide, "latent_downscale_factor", "FLOAT")
    g.link(gets["LTX_VAE"], 0, pin, "vae")
    g.link(start, 4, pin, "image")
    g.link(guide, 2, pin, "latent")
    g.link(start, 1, pin, "bypass", "BOOLEAN")
    g.link(gets["LTX_MODEL"], 0, guider, "model")
    g.link(guide, 0, guider, "positive")
    g.link(guide, 1, guider, "negative")
    for src, name in ((noise, "noise"), (guider, "guider"), (sampler, "sampler"), (sigmas, "sigmas"), (pin, "latent_image")):
        g.link(src, 0, run, name)
    g.link(guide, 0, crop, "positive")
    g.link(guide, 1, crop, "negative")
    g.link(run, 0, crop, "latent")
    g.link(crop, 2, dec, "samples")
    g.link(gets["LTX_VAE"], 0, dec, "vae")
    g.link(skip, 1, keep, "batch_index", "INT")
    g.link(gets["CHUNK_LENGTH"], 0, keep, "length", "INT")
    g.link(last, 0, nextpin, "image")
    g.link(keep, 0, end, "output_value")
    g.link(nextpin, 0, end, "next_iteration_value")
    g.link(end, 0, join, "images")
    g.link(gets["FRAME_COUNT"], 0, final, "length", "INT")
    return [pos, neg, cond, pin0, start, cut, empty, guide, pin, noise, sampler, sigmas, guider, run, crop, dec, skip, keep, last, nextpin, end, join, final,
            g.set_("LTX_MATTE", final, 0, (c5, y + 830))]


def matte_body(g, x, y, gets):
    size = g.node("GetImageSize", (x, y), (360, 100), [], what="your shot's size")
    back = g.node("ImageScale", (x, y + 150), (360, 190), [("upscale_method", "lanczos"), ("width", 512), ("height", 512), ("crop", "disabled")],
                  what="LTX's matte, back to your shot's size")
    solid = shader(g, (x, y + 390), (360, 300), SOLID_GLSL, [(back, 0), (gets["BIREFNET_MATTE"], 0)], [(gets["SOLID_CENTRE"], 0)], what="fills the inside from BiRefNet")
    rgb = g.node("SplitImageWithAlpha", (x + 400, y), (360, 60), [], what="RGB only")
    ltx = math(g, (x + 400, y + 110), "a == 1", "is MATTE MODEL LTX?", (gets["MATTE_INDEX"], 0))
    pick = g.node("ComfySwitchNode", (x + 400, y + 270), (360, 100), [("switch", False)], what="LTX's matte : BiRefNet's")
    first = batch(g, (x + 400, y + 420), pick, "the first frame of the matte")
    see = g.node("PreviewImage", (x + 800, y), (460, 340), [], what="white = kept, black = replaced")
    g.link(gets["FRAMES"], 0, size, "image")
    g.link(gets["LTX_MATTE"], 0, back, "image")
    g.link(size, 0, back, "width", "INT")
    g.link(size, 1, back, "height", "INT")
    g.link(solid, 0, rgb, "image")
    g.link(gets["BIREFNET_MATTE"], 0, pick, "on_false")
    g.link(rgb, 0, pick, "on_true")
    g.link(ltx, 2, pick, "switch", "BOOLEAN")
    g.link(first, 0, see, "images")
    return [size, back, solid, rgb, ltx, pick, first, see, g.set_("MATTE", pick, 0, (x + 400, y + 570))]


def comp_body(g, x, y, gets):
    edge_r = g.node("PrimitiveFloat", (x, y), (360, 80), [("value", 12.0)], what="how far EDGE FIX looks for the old background (pixels)")
    wrap_r = g.node("PrimitiveFloat", (x, y + 130), (360, 80), [("value", 24.0)], what="how far LIGHT WRAP reaches (pixels)")
    comp = shader(g, (x, y + 260), (360, 430), COMP_GLSL, [(gets[k], 0) for k in ("FRAMES", "MATTE", "NEW_BG")],
                  [(gets["MATTE_BLACK"], 0), (gets["MATTE_WHITE"], 0), (gets["EDGE_FIX"], 0), (edge_r, 0), (gets["LIGHT_WRAP"], 0), (wrap_r, 0),
                   (gets["BG_DEFOCUS"], 0), (gets["BG_EXPOSURE"], 0)], what="your shot over the new background")
    c2, c3 = x + 400, x + 800
    rgb = g.node("SplitImageWithAlpha", (c2, y), (360, 60), [], what="the comp, RGB only")
    levels = g.node("SplitImageWithAlpha", (c2, y + 110), (360, 60), [], what="the matte after black and white point")
    paste = g.node("ImageCompositeMasked", (c2, y + 220), (360, 160), [("x", 0), ("y", 0), ("resize_source", False)], what="back in place in the whole frame")
    use = math(g, (c2, y + 430), "a and b", "CROP on and PASTE BACK on?", (gets["CROP"], 0), (gets["PASTE_BACK"], 0))
    pick = g.node("ComfySwitchNode", (c2, y + 590), (360, 100), [("switch", False)], what="the whole frame : the comp")
    red = shader(g, (c3, y), (360, 300), CHECK_GLSL, [(gets["FRAMES"], 0), (levels, 0)], what="your shot over red, to check")
    redrgb = g.node("SplitImageWithAlpha", (c3, y + 350), (360, 60), [], what="RGB only")
    g.link(comp, 0, rgb, "image")
    g.link(comp, 1, levels, "image")
    g.link(gets["FULL_FRAMES"], 0, paste, "destination")
    g.link(rgb, 0, paste, "source")
    g.link(gets["CROP_X"], 0, paste, "x", "INT")
    g.link(gets["CROP_Y"], 0, paste, "y", "INT")
    g.link(rgb, 0, pick, "on_false")
    g.link(paste, 0, pick, "on_true")
    g.link(use, 2, pick, "switch", "BOOLEAN")
    g.link(red, 0, redrgb, "image")
    return [edge_r, wrap_r, comp, rgb, levels, paste, use, pick, red, redrgb, g.set_("COMPED", pick, 0, (c3, y + 460)), g.set_("COMP_ONLY", rgb, 0, (c3, y + 510)),
            g.set_("MATTE_IMAGES", levels, 0, (c3, y + 560)), g.set_("CHECK", redrgb, 0, (c3, y + 610))]


def result_step(g, x, y, num):
    members = []
    get = lambda name, yy: members.append(g.get(name, (x, yy))) or members[-1]
    fps, sound = get("FPS", 0), get("AUDIO", 50)
    comp, before, after, check, matte = get("COMPED", 100), get("FRAMES", 620), get("COMP_ONLY", 670), get("CHECK", 1240), get("MATTE_IMAGES", 1290)
    both = g.node("ImageStitch", (x + 270, 620), (360, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 8), ("spacing_color", "black")], what="before | after")
    g.link(before, 0, both, "image1")
    g.link(after, 0, both, "image2")
    members.append(both)
    for src, name, what, make, save, size in ((comp, "comp", "THE RESULT, with your sound (saved)", (270, 0), (670, 0), (900, 560)),
                                              (both, "before_after", "before | after (saved)", (270, 840), (670, 620), (900, 560)),
                                              (check, "check", "CHECK: over red, look for holes and fringes (saved)", (270, 1240), (670, 1240), (900, 560)),
                                              (matte, "matte", "the matte video (saved)", (1610, 620), (2010, 620), (900, 560))):
        v = g.node("CreateVideo", (x + make[0], make[1]), (360, 130), [("fps", 24.0)], what=name.replace("_", " and ") + " video")
        s = g.node("SaveVideo", (x + save[0], save[1]), size, [("filename_prefix", f"bgreplace/{name}"), ("format", "auto"), ("format.codec", "auto")], what=what)
        g.link(src, 0, v, "images")
        g.link(fps, 0, v, "fps", "FLOAT")
        if name == "comp":
            g.link(sound, 0, v, "audio")
        g.link(v, 0, s, "video")
        members += [v, s]
    seq = g.node("SaveImageAdvanced", (x + 2010, 1240), (900, 560), [("filename_prefix", "bgreplace/matte_seq/matte"), ("format", "png"), ("format.bit_depth", "16-bit"),
                 ("format.input_color_space", "sRGB")], what="matte PNG sequence (16-bit, for Nuke)")
    g.link(matte, 0, seq, "images")
    members.append(seq)
    g.group(f"{num} Result (everything in output/bgreplace/)", members, G_RESULT)
    return members


def replace_background():
    f = lambda key, value, what: (key, "PrimitiveFloat", 90, [("value", value)], what, None)
    i = lambda key, value, what: (key, "PrimitiveInt", 90, [("value", value), ("control_after_generate", "fixed")], what, None)
    b = lambda key, value, what: (key, "PrimitiveBoolean", 70, [("value", value)], what, None)
    rows = [
        ("Your shot", """**VIDEO**: someone in front of any background: a webcam, a phone, a shot from **4-video**.

**START / DURATION**: the part to use, in seconds. DURATION **0** = to the end. Every frame is held in memory: about 1000 frames of 1080p at a time on a 64 GB machine.""", 640,
         [("VIDEO", "LoadVideo", 420, [("file", "matte_hunter.mp4"), ("upload", "image")], "the shot", None),
          f("START", 0.0, "from (seconds)"), f("DURATION", 0.0, "how long, 0 = to the end")]),
        ("The new background", """**BACKGROUND**: a still to put behind (scaled and cropped to fill).

**FLIP BACKGROUND**: mirrors it, so two speakers don't sit in front of the same wall.

**BG DEFOCUS**: blurs it, in pixels, like a camera focused on the person. **BG EXPOSURE**: brighter or darker, in stops (-1 = half the light).""", 760,
         [("BACKGROUND", "LoadImage", 400, [("image", "sheet_dragon_harbour.jpg"), ("upload", "image")], "what goes behind", None),
          b("FLIP_BACKGROUND", False, "on = mirrored"), f("BG_DEFOCUS", 6.0, "0 = sharp"), f("BG_EXPOSURE", 0.0, "0 = as it is")]),
        ("The matte", """**MATTE MODEL**: *BiRefNet* takes seconds and is good for most shots. *LTX Alpha Gen* draws the matte as a video: more loose strands, but minutes per clip, and on a busy background it can keep bits of it (here: a little of the fire behind the braids). Start with BiRefNet.

Only for LTX: **LTX SIZE** is the short side it works at (768 = faster, 1088 = its best). **SOLID CENTRE** fills see-through patches inside the person, this many pixels in from the edge (0 = off).

Both keep **everything** in the foreground. For one person among others: **6-mattes/draw-and-track**.""", 430,
         [("MATTE_MODEL", "CustomCombo", 110, combo(MATTES), "fast, or more strands", [("MATTE_NAME", 0), ("MATTE_INDEX", 1)]),
          i("LTX_SIZE", 768, "only for LTX: the short side"), f("SOLID_CENTRE", 15.0, "only for LTX: pixels, 0 = off")]),
        ("The edges", """Look at **before | after** and change one at a time:

- An outline of the old background in the hair → **EDGE FIX** 1. It swaps the old colours for the new ones.
- Grey haze around the person → **MATTE BLACK** up (0.05).
- Hair ends or the body fade away → **MATTE WHITE** down. Edges look cut with scissors → up, towards 1.
- Looks pasted on → **LIGHT WRAP** up: the new background's light spills over the edges.""", 560,
         [f("EDGE_FIX", 1.0, "0 = off, 1 = full"), f("LIGHT_WRAP", 0.15, "0 = off"), f("MATTE_BLACK", 0.0, "below this = background"), f("MATTE_WHITE", 0.5, "above this = solid, 1 = the matte as it is")]),
        ("Split screen (optional)", """Two people side by side in one recording? **CROP** on works on one of them only: **X / Y** is the top left corner of the area, **WIDTH / HEIGHT** its size. The preview in **①** shows it. These numbers are the left half of a 1920 × 1080 recording.

**PASTE BACK**: puts the result back in its place in the whole frame.""", 700,
         [b("CROP", False, "off = the whole frame"), i("CROP_X", 0, "from the left"), i("CROP_Y", 0, "from the top"), i("CROP_WIDTH", 960, "width"),
          i("CROP_HEIGHT", 1080, "height"), b("PASTE_BACK", True, "only with CROP")])]
    steps = [
        body_step("Your shot", "The part of the video you chose becomes **frames**. With **CROP** on, only that area goes on.",
                  ("VIDEO", "START", "DURATION", "CROP", "CROP_X", "CROP_Y", "CROP_WIDTH", "CROP_HEIGHT"), frames_body),
        body_step("The new background", "BACKGROUND is mirrored if you asked, then scaled and cropped to your shot's size.", ("BACKGROUND", "FLIP_BACKGROUND", "FRAMES"), background_body),
        body_step("Matte: BiRefNet", "**BiRefNet matting** looks at each frame on its own and finds what's in front. It always runs: with LTX it keeps the body solid.",
                  ("FRAMES", "MATTING_MODEL"), birefnet_body, w=650, h=260),
        body_step("Matte: get ready for LTX", "LTX works on **81 frames at a time**, in sizes that divide by 32. The shot is resized, and the last frame is repeated until the chunks are full. Skipped with BiRefNet.",
                  ("FRAMES", "LTX_SIZE"), prepare_body),
        body_step("Matte: LTX Alpha Gen", """**LTX-2.5** with the **Alpha Gen** LoRA *draws* the matte as a video, looking at your shot. The **loop** goes chunk by chunk, and each chunk starts from the last matte of the one before, so they join without a jump. Skipped with BiRefNet.""",
                  ("LTX_FRAMES", "CHUNK_LENGTH", "LOOP_END", "LTX_WIDTH", "LTX_HEIGHT", "FRAME_COUNT", "LTX_MODEL", "LTX_DOWNSCALE", "LTX_CLIP", "LTX_VAE"), ltx_body),
        body_step("Choose the matte", "**MATTE MODEL** decides. LTX draws more loose strands but can leave the face see-through where hair crosses it, so the inside is filled from BiRefNet.",
                  ("FRAMES", "LTX_MATTE", "BIREFNET_MATTE", "SOLID_CENTRE", "MATTE_INDEX"), matte_body),
        body_step("Comp", """One shader puts the person over the new background. **EDGE FIX** works out what the old background looked like around each strand and takes it out, so there's no pale outline. **LIGHT WRAP** lets the new background shine over the edges.""",
                  ("FRAMES", "FULL_FRAMES", "MATTE", "NEW_BG", "MATTE_BLACK", "MATTE_WHITE", "EDGE_FIX", "LIGHT_WRAP", "BG_DEFOCUS", "BG_EXPOSURE", "CROP", "CROP_X", "CROP_Y", "PASTE_BACK"), comp_body),
        result_step,
    ]
    return house_workflow(
        rows, models_hood(loaders), steps,
        """# Replace the background · no green screen

Put someone in a **new place**, from any video. The workflow finds the person, cuts them out with their hair, and puts your background behind, in one run.

**Filmed on a green or blue screen?** Use **6-mattes/green-screen**.

## Read it left to right
1. **CONTROL PANEL**: VIDEO, BACKGROUND, MATTE MODEL, the edges.
2. **① Your shot → ② Background → ③ ④ ⑤ Matte → ⑥ Choose → ⑦ Comp → ⑧ Result** (`output/bgreplace/`).

The example: the Dragon Hunter walks out of the snow and into the harbour of the dragon bones.""",
        next_note="""## Next →

- **Lens and film look** on the comp: **7-finish/lens-film-finish**.
- **Add smoke, fire, dust**: **6-mattes/elements**.

In Nuke: the matte sequence is 16-bit, shuffle its red channel into alpha.""",
        built="""## How this was built

The LTX part follows Lightricks' chunked Alpha Gen example, on the fast 8-step model so it fits a 24 GB card. The comp is a **GLSL Shader** node: open it to read the code, it's commented.

**Tested** on the example (5 s, 1280 × 736, RTX 3090): BiRefNet about 2 minutes, LTX Alpha Gen under 5.

**Try this**: MATTE WHITE 1 and 0.5, and look at the ends of the braids.""",
        license_="MIT (BiRefNet matting), LTX-2.x Community License (LTX-2.5: free commercial use under $10M yearly revenue).")


def build():
    return [(WORKFLOWS / "6-mattes/bgreplace/Replace the background (no green screen).json", replace_background())]
