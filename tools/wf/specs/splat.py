"""11-3d/image-to-splat: one picture → a Gaussian splat you can orbit all the way round, after tazmannner's ComfyUI-H3-Splat
(v2, MIT): MiniMax H3 films four orbits of a frozen subject, VGGT finds the cameras, gsplat trains the splat.

Two files, the author's two stages: 1 makes the splat, 2 (optional) redraws the orbits at 2 MP and trains it again. Same
models, prompts and settings as the author's workflows 1 and 2 (prompts/splat.json holds the prompts, word for word)."""
import json

from blocks import HERE, body_step, house_workflow, models_hood
from wf import G_RESULT, WORKFLOWS, hf

DIR = WORKFLOWS / "11-3d/image-to-splat"
P = json.loads((HERE / "prompts/splat.json").read_text())
H3, H3I, RELAY = "Comfy-Org/MiniMax-H3", "Comfy-Org/MiniMax-H3-Image", "Comfy-Org/RelayVSR"
LICENSE = ("ComfyUI-H3-Splat, RelayHires, FastDerope: MIT; MiniMax H3: MiniMax Community License (revenue cap); "
           "**VGGT-1B (finds the cameras): CC-BY-NC 4.0, non-commercial**; RelayVSR: Apache 2.0; Real-ESRGAN: BSD-3; BiRefNet, TAEH3: MIT.")
NEEDS = """## Before the first run
- **NVIDIA with 24 GB or more, and patience.** The author measured **18–22 minutes** for this file on an RTX 5090 (32 GB). **We haven't run it on the RTX 3090**: expect it to take much longer, and it may run out of memory.
- **The CUDA compiler (`nvcc`)**, of the same main version as PyTorch's CUDA (13 now). On Manjaro or Arch: `sudo pacman -S cuda` (about 6 GB), then restart ComfyUI. The trainer builds itself once, on the first run.
- The first run also downloads **VGGT-1B** (5 GB)."""


def link_all(g, node, **inputs):
    """inputs: name=(source, slot) or name=(source, slot, widget type)."""
    for name, src in inputs.items():
        g.link(src[0], src[1], node, name.replace("__", "."), *src[2:])


def sock(*items):
    return [{"name": n, "type": t, "label": n.split(".")[-1]} | ({"shape": 7} if "." in n else {}) for n, t in items]


def video(g, pos, prefix, crf, what):
    w = [("frame_rate", 24), ("loop_count", 0), ("filename_prefix", f"h3splat/{prefix}"), ("format", "video/h264-mp4"), ("pix_fmt", "yuv420p"), ("crf", crf),
         ("save_metadata", False), ("trim_to_audio", False), ("pingpong", False), ("save_output", True)]
    n = g.node("VHS_VideoCombine", pos, (320, 340), w, what=what)
    n["widgets_values"] = dict(w, videopreview={"hidden": False, "paused": False, "params": {}})
    n["properties"]["cnr_id"] = "comfyui-videohelpersuite"
    return n


def matte_and_save(g, x, y, frames, gets, name, key):
    """frames (node, slot) → BiRefNet matte → both saved as videos, which is what the trainer reads. Sets TAKE_key and MATTE_key."""
    rb = g.node("RemoveBackground", (x, y), (320, 70), [], what="the subject, every frame")
    img = g.node("MaskToImage", (x, y + 120), (320, 50), [], what="matte as pictures")
    take = video(g, (x + 360, y), name, 10, "saves the orbit")
    matte = video(g, (x + 720, y), f"{name}_matte", 8, "saves its matte")
    link_all(g, rb, bg_removal_model=(gets["MATTING_MODEL"], 0), image=frames)
    g.link(rb, 0, img, "mask")
    g.link(frames[0], frames[1], take, "images")
    g.link(img, 0, matte, "images")
    return [rb, img, take, matte, g.set_(f"TAKE_{key}", take, 0, (x, y + 230)), g.set_(f"MATTE_{key}", matte, 0, (x, y + 280))]


def h3_model(g, x, y, name, what, repo, shift=None):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", name), ("weight_dtype", "default")], what=what,
                  models=hf(repo, f"diffusion_models/{name}", "diffusion_models"))
    att = g.node("ModelAttentionBackend", (x, y + 140), (440, 60), [("attention", "comfy kitchen attention")], what="the faster int8 attention")
    g.link(unet, 0, att, "model")
    if not shift:
        return [unet, att], att
    sh = g.node("MiniMaxH3SigmaShift", (x, y + 250), (440, 90), [("shift_video", 12.0), ("shift_audio", shift)], what="the author's shift")
    g.link(att, 0, sh, "model")
    return [unet, att, sh], sh


def common_loaders(g, x, y):
    clip = g.node("CLIPLoader", (x, y), (440, 110), [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
                  what="loads the text model (Qwen3-VL 32B, int8)", models=hf(H3, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x, y + 160), (440, 60), [("vae_name", "minimax_h3_video_vae_fp16.safetensors")], what="the video VAE (fp16)",
                  models=hf(H3, "vae/minimax_h3_video_vae_fp16.safetensors", "vae"))
    bir = g.node("LoadBackgroundRemovalModel", (x, y + 270), (440, 60), [("bg_removal_name", "BiRefNet-general.safetensors")], what="loads BiRefNet (the mattes)",
                 models=[{"name": "BiRefNet-general.safetensors", "directory": "background_removal",
                          "url": "https://huggingface.co/1038lab/BiRefNet/resolve/main/BiRefNet-general.safetensors"}])
    return [clip, vvae, bir, g.set_("CLIP", clip, 0, (x + 470, y + 10)), g.set_("VIDEO_VAE", vvae, 0, (x + 470, y + 170)),
            g.set_("MATTING_MODEL", bir, 0, (x + 470, y + 280))]


# ============================================================================
# 1 · The splat
# ============================================================================

def splat_loaders(g, x, y):
    out = common_loaders(g, x, y)
    img, img_out = h3_model(g, x + 760, y, "minimax_h3_image_pruned_int8_convrot.safetensors", "MiniMax H3 Image: edits the stills", H3I)
    ivae = g.node("VAELoader", (x + 760, y + 250), (440, 60), [("vae_name", "minimax_h3_image_vae_fp16.safetensors")], what="the image VAE",
                  models=hf(H3I, "vae/minimax_h3_image_vae_fp16.safetensors", "vae"))
    fl, fl_out = h3_model(g, x + 1520, y, "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "MiniMax H3, first and last frame: the first orbit", H3, 3.0)
    ref, ref_out = h3_model(g, x + 2280, y, "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "MiniMax H3, references: the other orbits", H3, 3.0)
    vsr = g.node("UNETLoader", (x + 3040, y), (440, 90), [("unet_name", "relayvsr_x2_lightx2v_int8_convrot.safetensors"), ("weight_dtype", "default")],
                 what="RelayVSR ×2: doubles the orbits' size", models=hf(RELAY, "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors", "diffusion_models"))
    vsrv = g.node("VAELoader", (x + 3040, y + 140), (440, 60), [("vae_name", "relayvsr_flash_vae_x2_fp32.safetensors")], what="RelayVSR's VAE",
                  models=hf(RELAY, "vae/relayvsr_flash_vae_x2_fp32.safetensors", "vae"))
    sets = [g.set_(k, n, 0, (sx, sy)) for k, n, sx, sy in (
        ("IMAGE_MODEL", img_out, x + 1230, y + 10), ("IMAGE_VAE", ivae, x + 1230, y + 260), ("ORBIT_MODEL", fl_out, x + 1990, y + 10),
        ("REF_MODEL", ref_out, x + 2750, y + 10), ("VSR_MODEL", vsr, x + 3510, y + 10), ("VSR_VAE", vsrv, x + 3510, y + 150))]
    return out + img + [ivae] + fl + ref + [vsr, vsrv] + sets


def still(g, x, y, gets, prompt, images, size, what):
    """MiniMax H3 Image at the author's 6 steps: prompt + pictures → one still."""
    cond = g.node("MiniMaxH3ImageConditioning", (x, y), (420, 300), [("prompt", prompt), ("width", 0), ("height", 0)], what=what,
                  sockets=sock(("clip", "CLIP"), ("vae", "VAE"), *[(f"images.image_{i + 1}", "IMAGE") for i in range(len(images))]))
    zero = g.node("ConditioningZeroOut", (x, y + 350), (420, 50), [], what="empty negative")
    ks = g.node("KSampler", (x + 460, y), (360, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", 6), ("cfg", 1.0), ("sampler_name", "euler"),
                                                      ("scheduler", "simple"), ("denoise", 1.0)], what="6 steps")
    dec = g.node("VAEDecode", (x + 460, y + 350), (360, 50), [], what="latent → pixels")
    link_all(g, cond, clip=(gets["CLIP"], 0), vae=(gets["IMAGE_VAE"], 0), width=(size, 0, "INT"), height=(size, 1, "INT"))
    for i, src in enumerate(images):
        g.link(src[0], src[1], cond, f"images.image_{i + 1}")
    g.link(cond, 0, zero, "conditioning")
    link_all(g, ks, model=(gets["IMAGE_MODEL"], 0), positive=(cond, 0), negative=(zero, 0), latent_image=(cond, 1), seed=(gets["SEED"], 0, "INT"))
    link_all(g, dec, samples=(ks, 0), vae=(gets["IMAGE_VAE"], 0))
    return [cond, zero, ks, dec], dec


def sample_video(g, x, y, gets, model, positive, latent):
    """The author's sampler: 20 steps, euler, beta57, CFG 1. beta57 is RES4LYF's name for the beta scheduler at 0.5 / 0.7: core's node does it."""
    zero = g.node("ConditioningZeroOut", (x, y), (320, 50), [], what="empty negative")
    noise = g.node("RandomNoise", (x, y + 100), (320, 90), [("noise_seed", 42), ("control_after_generate", "fixed")], what="SEED")
    samp = g.node("KSamplerSelect", (x, y + 240), (320, 60), [("sampler_name", "euler")], what="euler")
    sig = g.node("BetaSamplingScheduler", (x, y + 350), (320, 110), [("steps", 20), ("alpha", 0.5), ("beta", 0.7)], what="20 steps (the author's beta57)")
    cfg = g.node("CFGGuider", (x + 360, y), (320, 100), [("cfg", 1.0)], what="CFG 1")
    run = g.node("SamplerCustomAdvanced", (x + 360, y + 150), (320, 120), [], what="films the orbit")
    dec = g.node("VAEDecode", (x + 360, y + 350), (320, 50), [], what="latent → frames")
    g.link(positive, 0, zero, "conditioning")
    g.link(gets["SEED"], 0, noise, "noise_seed", "INT")
    g.link(gets[model], 0, sig, "model")
    link_all(g, cfg, model=(gets[model], 0), positive=(positive, 0), negative=(zero, 0))
    link_all(g, run, noise=(noise, 0), guider=(cfg, 0), sampler=(samp, 0), sigmas=(sig, 0), latent_image=latent)
    link_all(g, dec, samples=(run, 0), vae=(gets["VIDEO_VAE"], 0))
    return [zero, noise, samp, sig, cfg, run, dec], dec


def fit(g, x, y, src, mp, what):
    sc = g.node("ImageScaleToTotalPixels", (x, y), (340, 110), [("upscale_method", "lanczos"), ("megapixels", mp), ("resolution_steps", 32)], what=what)
    sz = g.node("GetImageSize", (x, y + 160), (340, 80), [], what="its size")
    g.link(src, 0, sc, "image")
    g.link(sc, 0, sz, "image")
    return sc, sz


def void_body(g, x, y, gets):
    sc, sz = fit(g, x, y, gets["PICTURE"], 2.0, "2 megapixels")
    nodes, dec = still(g, x + 380, y, gets, P["void"], [(sc, 0)], sz, "the subject alone, floating in plain grey")
    keep = g.node("SaveImage", (x + 1240, y), (420, 520), [("filename_prefix", "h3splat/clean_void")], what="CHECK: whole subject, no floor, no shadow (file 2 needs it)")
    g.link(dec, 0, keep, "images")
    one, one_s = fit(g, x, y + 480, dec, 1.0, "1 megapixel, for the stills and the first orbit")
    half, half_s = fit(g, x + 380, y + 480, dec, 0.5, "half a megapixel, for the other orbits")
    return [sc, sz, *nodes, keep, one, one_s, half, half_s, g.set_("CLEAN", dec, 0, (x + 760, y + 480)), g.set_("CLEAN_1MP", one, 0, (x + 760, y + 530)),
            g.set_("WIDTH", one_s, 0, (x + 760, y + 580)), g.set_("HEIGHT", one_s, 1, (x + 760, y + 630)),
            g.set_("HALF_WIDTH", half_s, 0, (x + 760, y + 680)), g.set_("HALF_HEIGHT", half_s, 1, (x + 760, y + 730))]


def eye_body(g, x, y, gets):
    i2v = g.node("MiniMaxH3ImageToVideo", (x, y), (440, 460), [("prompt", P["eye"]), ("width", 832), ("height", 1248), ("length", 124)],
                 what="once around at eye level, starting and ending on the same picture")
    link_all(g, i2v, clip=(gets["CLIP"], 0), vae=(gets["VIDEO_VAE"], 0), width=(gets["WIDTH"], 0, "INT"), height=(gets["HEIGHT"], 0, "INT"),
             first_frame=(gets["CLEAN_1MP"], 0), last_frame=(gets["CLEAN_1MP"], 0))
    nodes, dec = sample_video(g, x + 480, y, gets, "ORBIT_MODEL", i2v, (i2v, 1))
    return [i2v, *nodes, *matte_and_save(g, x + 1200, y, (dec, 0), gets, "ring1_eye", "1")]


def train_node(g, pos, name, steps, cap, last, what, takes):
    return g.node("H3TrainGaussianSplat", pos, (460, 560), [("name", name), ("strategy", "mcmc"), ("steps", steps), ("sh_degree", 1), ("cap_max", cap),
                                                            *last], what=what, sockets=sock(*[(f"{k}_{i}", "VHS_FILENAMES") for i in range(1, takes + 1) for k in ("take", "matte")]))


def guide_body(g, x, y, gets):
    proxy = train_node(g, (x, y), "coarse_proxy", 6000, 200000, LAST(124), "a rough splat from the first orbit (about a minute on a 5090)", 1)
    guides = g.node("H3SplatCameraGuides", (x + 500, y), (420, 260), [("splat", "v_pose"), ("length", 124), ("guide_mode", "depth_clay"), ("high_elevation", 45.0),
                                                                     ("overhead_peak", 84.0), ("low_elevation", -42.0)], what="films it as grey clay from above and below")
    refs = g.node("H3SplatReferenceViews", (x + 500, y + 310), (420, 220), [("head_size", 0.34)], what="stills: front, right, back, left")
    link_all(g, proxy, take_1=(gets["TAKE_1"], 0), matte_1=(gets["MATTE_1"], 0))
    g.link(proxy, 3, guides, "run_dir")
    link_all(g, refs, run_dir=(proxy, 3), picture=(gets["CLEAN"], 0))
    sets = [g.set_(k, n, s, (x + 960, y + i * 50)) for i, (k, n, s) in enumerate(
        [("HIGH_GUIDE", guides, 0), ("HIGH_STILL", guides, 1), ("OVERHEAD_GUIDE", guides, 2), ("OVERHEAD_STILL", guides, 3), ("UNDER_GUIDE", guides, 4),
         ("UNDER_STILL", guides, 5), ("FRONT", refs, 0), ("RIGHT", refs, 1), ("BACK", refs, 2), ("LEFT", refs, 3)])]
    return [proxy, guides, refs, *sets]


def LAST(per_ring):
    """The trainer's last two settings, by whatever names the node gives them (order as in the author's workflows)."""
    from wf import OBJECT_INFO
    spec = OBJECT_INFO["H3TrainGaussianSplat"]["input"]
    names = [k for sec in ("required", "optional") for k, v in spec.get(sec, {}).items() if isinstance(v[0], list) or v[0] in ("INT", "FLOAT", "STRING", "BOOLEAN")]
    return list(zip(names[5:7], (0.15, per_ring)))


def ring(title, note, key, num, still_prompt, prompt, name):
    def body(g, x, y, gets):
        nodes, dec = still(g, x, y, gets, P[still_prompt], [(gets[k], 0) for k in ("FRONT", "RIGHT", "BACK", f"{key}_STILL")], gets["_SIZE"], "the first frame, redrawn sharp from that angle")
        r2v = g.node("MiniMaxH3ReferenceToVideo", (x + 860, y), (440, 480), [("prompt", P[prompt]), ("width", 576), ("height", 864), ("length", 124), ("ref_image_size", "match")],
                     what="the orbit: your subject, the clay's camera",
                     sockets=sock(("clip", "CLIP"), ("vae", "VAE"), *[(f"ref_images.ref_image_{i}", "IMAGE") for i in range(4)], ("ref_videos.ref_video_0", "IMAGE")))
        link_all(g, r2v, clip=(gets["CLIP"], 0), vae=(gets["VIDEO_VAE"], 0), width=(gets["HALF_WIDTH"], 0, "INT"), height=(gets["HALF_HEIGHT"], 0, "INT"),
                 ref_videos__ref_video_0=(gets[f"{key}_GUIDE"], 0), **{f"ref_images__ref_image_{i}": (gets[k], 0) for i, k in enumerate(("FRONT", "RIGHT", "BACK", "LEFT"))})
        pins, pos = [], r2v
        for i, (frame, what) in enumerate(((0, "pins the first frame"), (-1, "pins the last frame"))):
            pin = g.node("MiniMaxH3AddGuide", (x + 1340, y + i * 220), (320, 170), [("frame_idx", frame)], what=what)
            link_all(g, pin, positive=(pos, 0), latent=(r2v, 1), vae=(gets["VIDEO_VAE"], 0), image=(dec, 0))
            pins.append(pin)
            pos = pin
        vids, frames = sample_video(g, x + 1700, y, gets, "REF_MODEL", pos, (r2v, 1))
        vx = x
        vc = g.node("RelayVSRConditioning", (vx, y + 560), (320, 60), [], what="the small orbit goes in")
        vz = g.node("ConditioningZeroOut", (vx, y + 670), (320, 50), [], what="empty negative")
        vk = g.node("KSampler", (vx + 360, y + 560), (360, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", 1), ("cfg", 1.0), ("sampler_name", "euler"),
                                                                ("scheduler", "simple"), ("denoise", 1.0)], what="twice the size, in 1 step")
        vd = g.node("VSRDecode", (vx + 760, y + 560), (320, 110), [("detail", 0.5)], what="half the added detail")
        link_all(g, vc, model=(gets["VSR_MODEL"], 0), images=(frames, 0))
        g.link(vc, 0, vz, "conditioning")
        link_all(g, vk, model=(gets["VSR_MODEL"], 0), positive=(vc, 0), negative=(vz, 0), latent_image=(vc, 1))
        link_all(g, vd, vae=(gets["VSR_VAE"], 0), samples=(vk, 0), images=(frames, 0))
        return [*nodes, r2v, *pins, *vids, vc, vz, vk, vd, *matte_and_save(g, x + 1140, y + 560, (vd, 0), gets, name, num)]

    def step(g, x, y, n):
        names = ("CLIP", "IMAGE_MODEL", "IMAGE_VAE", "VIDEO_VAE", "REF_MODEL", "VSR_MODEL", "VSR_VAE", "MATTING_MODEL", "SEED", "FRONT", "RIGHT", "BACK", "LEFT",
                 f"{key}_STILL", f"{key}_GUIDE", "HALF_WIDTH", "HALF_HEIGHT", "CLEAN_1MP")

        def inner(g, bx, by, gets):
            size = g.node("GetImageSize", (bx, by), (300, 80), [], what="the stills' size")
            g.link(gets["CLEAN_1MP"], 0, size, "image")
            return [size, *body(g, bx + 340, by, {**gets, "_SIZE": size})]
        return body_step(title, note, names, inner)(g, x, y, n)
    return step


def train_body(g, x, y, gets):
    tr = train_node(g, (x, y), "fullsphere", 30000, 450000, LAST(170), "all four orbits → one splat", 4)
    for i in range(1, 5):
        link_all(g, tr, **{f"take_{i}": (gets[f"TAKE_{i}"], 0), f"matte_{i}": (gets[f"MATTE_{i}"], 0)})
    link_all(g, tr, steps=(gets["TRAIN_STEPS"], 0, "INT"), cap_max=(gets["MAX_SPLATS"], 0, "INT"))
    return [tr, *[g.set_(k, tr, s, (x + 500, y + s * 50)) for s, k in ((0, "VIEWS"), (1, "COVERAGE"), (3, "SPLAT_FOLDER"), (4, "SPLAT_FILE"))]]


def splat_result(g, x, y, num):
    gets = {k: g.get(k, (x, y + i * 50)) for i, k in enumerate(("SPLAT_FILE", "SPLAT_FOLDER", "VIEWS", "COVERAGE"))}
    view = g.node("H3PreviewGaussianSplat", (x + 270, y), (900, 900), [("upright_ply_path", "")], what="YOUR SPLAT: drag to orbit, scroll to zoom")
    path = g.node("PreviewAny", (x + 270, y + 950), (900, 110), [], what="its folder: copy this into file 2")
    seen = g.node("PreviewImage", (x + 1210, y), (640, 500), [], what="five heights")
    cov = g.node("PreviewImage", (x + 1210, y + 560), (640, 500), [], what="camera check: the four rings should each go all the way round")
    g.link(gets["SPLAT_FILE"], 0, view, "upright_ply_path", "STRING")
    g.link(gets["SPLAT_FOLDER"], 0, path, "source")
    g.link(gets["VIEWS"], 0, seen, "images")
    g.link(gets["COVERAGE"], 0, cov, "images")
    out = [*gets.values(), view, path, seen, cov]
    g.group(f"{num} Result (output/h3splat/fullsphere_…/v_pose/splat_upright.ply)", out, G_RESULT)
    return out


def splat():
    rows = [("Your picture", """**PICTURE**: one person, creature or object, **whole and clearly lit**, nothing cut off by the frame. A portrait-shaped picture suits a standing person.

The model invents what the picture doesn't show: the back, the top, the soles.""", 520,
             [("PICTURE", "LoadImage", 460, [("image", "splat_hunter.png"), ("upload", "image")], "one subject, whole", None)]),
            ("The splat", """**MAX SPLATS**: how many coloured dots it may use. More = finer and a bigger file.

**TRAIN STEPS**: 30000 is the author's setting. 15000 is a quicker look. Training is only part of the time: filming the four orbits happens either way.""", 300,
             [("MAX_SPLATS", "PrimitiveInt", 100, [("value", 450000), ("control_after_generate", "fixed")], "the most dots it may use", None),
              ("TRAIN_STEPS", "PrimitiveInt", 100, [("value", 30000), ("control_after_generate", "fixed")], "how long it trains", None)]),
            ("New take or the same one?", """**SEED**: change it if the back or the underside came out wrong.""", 240,
             [("SEED", "PrimitiveInt", 100, [("value", 42), ("control_after_generate", "fixed")], "same number = same take", None)])]
    steps = [
        body_step("Alone in the void", """**MiniMax H3 Image** cuts everything away but the subject, and puts it in a plain grey space with **no floor and no shadow**, so the camera can go underneath. **Look at this picture first**: if something is missing here, stop the run and change the picture or the SEED.""",
                  ("PICTURE", "CLIP", "IMAGE_MODEL", "IMAGE_VAE", "SEED"), void_body),
        body_step("First orbit, at eye level", """**MiniMax H3** films one turn around the frozen subject: 124 frames, starting and ending on the same picture. BiRefNet cuts it out of every frame.""",
                  ("CLIP", "VIDEO_VAE", "ORBIT_MODEL", "MATTING_MODEL", "SEED", "WIDTH", "HEIGHT", "CLEAN_1MP"), eye_body),
        body_step("A rough splat, to guide the camera", """A quick splat from that one orbit. It's filmed again as **grey clay** from above, overhead and below: the video model follows the clay's camera exactly and takes the looks from the stills.""",
                  ("TAKE_1", "MATTE_1", "CLEAN"), guide_body),
        ring("Second orbit, from above (+45°)", "The clay's first frame is redrawn as a sharp photo and pinned to both ends of the orbit, then H3 films it at half a megapixel and **RelayVSR** doubles its size.",
             "HIGH", "2", "high_a", "high", "ring2_high"),
        ring("Third orbit, overhead (+65° to 84°)", "The same steps, looking down on the subject: hair, shoulders, the top of a hat.", "OVERHEAD", "3", "over_a", "over", "ring3_overhead"),
        ring("Fourth orbit, from below (−42°)", "The same steps, looking up: chin, coat lining, soles. This is what the floorless void is for.", "UNDER", "4", "under_a", "under", "ring4_under"),
        body_step("Train the splat", """**VGGT** works out where the camera was in every frame, then **gsplat** places and adjusts hundreds of thousands of soft dots until they match all four orbits.""",
                  tuple(f"{k}_{i}" for i in range(1, 5) for k in ("TAKE", "MATTE")) + ("TRAIN_STEPS", "MAX_SPLATS"), train_body),
        splat_result,
    ]
    return house_workflow(
        rows, models_hood(splat_loaders), steps,
        f"""# Image to splat · 1 · make it

One picture becomes a **Gaussian splat**: a 3D subject made of soft coloured dots, photographic from every side, underneath included. The model films your subject from four heights, then a splat is trained on that footage.

**Splat or mesh?** A splat looks like a photo and is hard to edit, light or print. For games, 3D printing or Blender modelling, use **11-3d/image-to-3d** (a mesh).

{NEEDS}

## Read it left to right
1. **CONTROL PANEL**: PICTURE, the splat, SEED.
2. **① Alone in the void** → **② to ⑥** the four orbits → **⑦ Train** → **⑧ Result**.""",
        next_note="""## Next →

- **Sharper**: file **2 · Polish** in this folder redraws the orbits at 2 megapixels and trains again. Copy the folder shown in **⑧** into it.
- **Look at any splat**: *Preview Splat* (ComfyUI core).
- **A mesh from it**: *Get Splat* → *Extract Mesh from Splat* (core).
- **In Blender 5.3+**: import the `.ply` as a splat. Cut things out of it, or make splats from your own footage: **docs/SPLATS.md**.""",
        built="""## How this was built

tazmannner's **ComfyUI-H3-Splat** v2, workflow 1 (*image to fullsphere splat*, MIT), in the house layout. Same models, prompts, sizes and steps; the only new thing is the control panel. (*beta57*, a scheduler from another node pack, is written here as ComfyUI's own beta scheduler at 0.5 / 0.7: the same steps.)

Built and checked against the author's file on 2026-12-27, **not run here**: it's too slow for a quick test on an RTX 3090.""",
        license_=LICENSE)


# ============================================================================
# 2 · Polish
# ============================================================================

def polish_loaders(g, x, y):
    out = common_loaders(g, x, y)
    unet = g.node("UNETLoader", (x + 760, y), (440, 90), [("unet_name", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="MiniMax H3, references", models=hf(H3, "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", "diffusion_models"))
    att = g.node("ModelAttentionBackend", (x + 760, y + 140), (440, 60), [("attention", "comfy kitchen attention")], what="the faster int8 attention")
    lora = g.node("LoraLoaderModelOnly", (x + 760, y + 250), (440, 110), [("lora_name", "minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors"), ("strength_model", 0.8)],
                  what="DMAD: 4 steps instead of 20", models=hf("Kijai/MiniMax-H3-experimental", "loras/minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors", "loras"))
    sh = g.node("MiniMaxH3SigmaShift", (x + 760, y + 410), (440, 90), [("shift_video", 12.0), ("shift_audio", 2.0)], what="the author's shift")
    tae = g.node("FastDeropeTAELoader", (x + 1520, y), (440, 60), [("tae_name", "taeh3_full.safetensors")], what="a tiny VAE, to read the frames quickly",
                 models=[{"name": "taeh3_full.safetensors", "directory": "vae_approx", "url": "https://github.com/madebyollin/taehv/raw/main/safetensors/taeh3.safetensors"}])
    esr = g.node("UpscaleModelLoader", (x + 1520, y + 110), (440, 60), [("model_name", "RealESRGAN_x2plus.pth")], what="Real-ESRGAN ×2, before the redraw",
                 models=[{"name": "RealESRGAN_x2plus.pth", "directory": "upscale_models", "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"}])
    g.link(unet, 0, att, "model")
    g.link(att, 0, lora, "model")
    g.link(lora, 0, sh, "model")
    return out + [unet, att, lora, sh, tae, esr, g.set_("REF_MODEL", sh, 0, (x + 1230, y + 10)), g.set_("TAE", tae, 0, (x + 1990, y + 10)),
                  g.set_("UPSCALER", esr, 0, (x + 1990, y + 120))]


RINGS = [("Eye level", "p1", "polished_1_eye", 0.82), ("From above", "p2", "polished_2_high45", 0.82), ("Overhead", "p3", "polished_3_overhead", 0.82),
         ("From below", "p4", "polished_4_under", 0.82), ("Close-up of the head", "p5", "polished_5_head", 0.85)]


def film_body(g, x, y, gets):
    big, big_s = fit(g, x, y, gets["CLEAN_PICTURE"], 2.0, "the final size, 2 megapixels")
    small, small_s = fit(g, x, y + 300, gets["CLEAN_PICTURE"], 0.9, "the size it's filmed at")
    orbit = g.node("H3RenderSplatOrbit", (x + 380, y), (440, 260), [("splat", "v_pose"), ("width", 768), ("height", 1152), ("ring_length", 124), ("waving_head_ring", True)],
                   what="films your splat: four orbits and the head")
    refs = g.node("H3SplatReferenceViews", (x + 380, y + 310), (440, 220), [("head_size", 0.34)], what="stills: face, head from 6 sides, body from 4")
    link_all(g, orbit, run_dir=(gets["SPLAT_FOLDER"], 0), width=(small_s, 0, "INT"), height=(small_s, 1, "INT"))
    link_all(g, refs, run_dir=(gets["SPLAT_FOLDER"], 0), picture=(gets["CLEAN_PICTURE"], 0))
    items = [(f"ORBIT_{i + 1}", orbit, i) for i in range(5)] + [("FACE", refs, 4), ("HEADS", refs, 5), ("SHEET", refs, 6), ("BIG_WIDTH", big_s, 0), ("BIG_HEIGHT", big_s, 1),
                                                               ("WIDTH", small_s, 0), ("HEIGHT", small_s, 1)]
    return [big, big_s, small, small_s, orbit, refs, *[g.set_(k, n, s, (x + 860, y + i * 45)) for i, (k, n, s) in enumerate(items)]]


def polish_ring(i, title, prompt, name, sigma):
    def body(g, x, y, gets):
        r2v = g.node("MiniMaxH3ReferenceToVideo", (x, y), (440, 440), [("prompt", P[prompt]), ("width", 768), ("height", 1152), ("length", 124), ("ref_image_size", "match")],
                     what="who it is, from the stills", sockets=sock(("clip", "CLIP"), ("vae", "VAE"), *[(f"ref_images.ref_image_{k}", "IMAGE") for k in range(3)]))
        link_all(g, r2v, clip=(gets["CLIP"], 0), vae=(gets["VIDEO_VAE"], 0), width=(gets["WIDTH"], 0, "INT"), height=(gets["HEIGHT"], 0, "INT"),
                 **{f"ref_images__ref_image_{k}": (gets[n], 0) for k, n in enumerate(("FACE", "HEADS", "SHEET"))})
        from wf import OBJECT_INFO
        spec = OBJECT_INFO["H3RelayHires"]["input"]
        names = [k for sec in ("required", "optional") for k, v in spec.get(sec, {}).items() if isinstance(v[0], list) or v[0] in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO")]
        k = names.index("seed") + 1
        names[k:k] = ["control_after_generate"]
        hi = g.node("H3RelayHires", (x + 480, y), (440, 480), list(zip(names, (1152, 1728, "lanczos", sigma, 3, 4, 108, "fixed", 8, False))), what="redraws the orbit at 2 megapixels")
        dec = g.node("VAEDecode", (x + 480, y + 530), (440, 50), [], what="latent → frames")
        link_all(g, hi, model=(gets["REF_MODEL"], 0), positive=(r2v, 0), latent=(r2v, 1), images=(gets[f"ORBIT_{i}"], 0), vae=(gets["TAE"], 0),
                 width=(gets["BIG_WIDTH"], 0, "INT"), height=(gets["BIG_HEIGHT"], 0, "INT"), upscale_model=(gets["UPSCALER"], 0), assist_vae=(gets["VIDEO_VAE"], 0))
        link_all(g, dec, samples=(hi, 0), vae=(gets["VIDEO_VAE"], 0))
        return [r2v, hi, dec, *matte_and_save(g, x + 960, y, (dec, 0), gets, name, str(i))]
    return body_step(title, "H3 redraws this orbit of your splat sharper, with the stills as a guide to the face and clothes. BiRefNet cuts it out again, which also removes stray dots.",
                     ("CLIP", "VIDEO_VAE", "REF_MODEL", "TAE", "UPSCALER", "MATTING_MODEL", f"ORBIT_{i}", "FACE", "HEADS", "SHEET", "WIDTH", "HEIGHT", "BIG_WIDTH", "BIG_HEIGHT"), body)


def finetune_body(g, x, y, gets):
    ft = g.node("H3FinetuneSplat", (x, y), (460, 620), [("steps", 30000), ("cap_max", 650000), ("init", "v_pose"), ("out", "v_polished"), ("sh_degree", 1), ("pose_refine", False)],
                what="trains it again on the sharp orbits", sockets=sock(("run_dir", "STRING"), *[(f"{k}_{i}", "VHS_FILENAMES") for i in range(1, 6) for k in ("refined", "matte")]))
    g.link(gets["SPLAT_FOLDER"], 0, ft, "run_dir")
    for i in range(1, 6):
        link_all(g, ft, **{f"refined_{i}": (gets[f"TAKE_{i}"], 0), f"matte_{i}": (gets[f"MATTE_{i}"], 0)})
    g.link(gets["MAX_SPLATS"], 0, ft, "cap_max", "INT")
    return [ft, g.set_("VIEWS", ft, 0, (x + 500, y)), g.set_("SPLAT_FILE", ft, 3, (x + 500, y + 50))]


def polish_result(g, x, y, num):
    f, v = g.get("SPLAT_FILE", (x, y)), g.get("VIEWS", (x, y + 50))
    view = g.node("H3PreviewGaussianSplat", (x + 270, y), (900, 900), [("upright_ply_path", "")], what="YOUR SPLAT, polished: drag to orbit, scroll to zoom")
    seen = g.node("PreviewImage", (x + 1210, y), (640, 500), [], what="five heights")
    g.link(f, 0, view, "upright_ply_path", "STRING")
    g.link(v, 0, seen, "images")
    g.group(f"{num} Result (…/v_polished/splat_upright.ply)", [f, v, view, seen], G_RESULT)
    return [f, v, view, seen]


def polish():
    rows = [("The splat from file 1", """**SPLAT FOLDER**: copy it from **⑧ Result** of file 1 (*its folder*). It looks like `/…/output/h3splat/fullsphere_1227_140000`.""", 260,
             [("SPLAT_FOLDER", "PrimitiveString", 80, [("value", "paste the folder from file 1 here")], "the folder of your splat", None)]),
            ("Its clean picture", """**CLEAN PICTURE**: the grey-void picture file 1 saved as `output/h3splat/clean_void_…png`. Drag it onto the node. It must be from the **same run**.""", 520,
             [("CLEAN_PICTURE", "LoadImage", 460, [("image", "splat_hunter.png"), ("upload", "image")], "clean_void from the same run", None)]),
            ("The splat", """**MAX SPLATS**: 650000 is the author's setting for the polished splat.""", 240,
             [("MAX_SPLATS", "PrimitiveInt", 100, [("value", 650000), ("control_after_generate", "fixed")], "the most dots it may use", None)])]
    steps = [body_step("Film the splat", """Your splat is filmed along its own four orbits, plus a **close-up of the head**, and stills are taken for the face and clothes.""",
                       ("SPLAT_FOLDER", "CLEAN_PICTURE"), film_body),
             *[polish_ring(i + 1, *r) for i, r in enumerate(RINGS)],
             body_step("Train it again", """The splat from file 1 is the starting point, and the five sharp orbits are the new target.""",
                       ("SPLAT_FOLDER", "MAX_SPLATS") + tuple(f"{k}_{i}" for i in range(1, 6) for k in ("TAKE", "MATTE")), finetune_body),
             polish_result]
    return house_workflow(
        rows, models_hood(polish_loaders), steps,
        f"""# Image to splat · 2 · polish

Makes a splat from file **1** sharper: MiniMax H3 redraws its orbits at **2 megapixels**, then the splat is trained again on them.

**Only polish a splat you already like.** This sharpens the face, hair and cloth. It doesn't fix a wrong pose or a strange back.

{NEEDS}

## Read it left to right
1. **CONTROL PANEL**: the folder and the clean picture from file 1.
2. **① Film the splat** → **② to ⑥** five orbits redrawn → **⑦ Train it again** → **⑧ Result**.""",
        next_note="""## Next →

- **Into Blender, or cutting things out of a splat**: **docs/SPLATS.md**.
- **A mesh from it**: *Get Splat* → *Extract Mesh from Splat* (ComfyUI core).""",
        built="""## How this was built

tazmannner's **ComfyUI-H3-Splat** v2, workflow 2 (*polish splat max quality*, MIT), in the house layout, with the same models, prompts and settings. In the author's test, it brought the splat closer to the footage: 19.98 → 23.40 dB PSNR.

Built and checked against the author's file on 2026-12-27, **not run here**.""",
        license_=LICENSE)


def build():
    return [(DIR / "1 Image to splat (MiniMax H3).json", splat()), (DIR / "2 Polish the splat (MiniMax H3).json", polish())]
