"""3-passes: utility passes for VFX and AI (depth, geometry/normals, lines, pose, segmentation, Marigold normals/albedo)."""
from blocks import (G_FLOW, MATH1, QUALITY_NOTE, final_loaders, final_step, quality_rows, body_step, combo, defaults, depth_loader, flow_note, helper_row, helper_text, house_workflow, lookup, prompt_step, qwen21_loaders,
                    models_hood, shot_hood, str_sockets)
from wf import G_RESULT, WORKFLOWS, hf



def save_png(g, pos, name, size=(440, 330), title=None, mode=0):
    return g.node("SaveImage", pos, size, [("filename_prefix", f"passes/{name}")], title=title or f"{name}.png", mode=mode)


def save_exr(g, pos, name, size=(440, 330), mode=0):
    """32-bit float, linear (data passes: no colour transform)."""
    return g.node("SaveImageAdvanced", pos, size,
                  [("filename_prefix", f"passes/{name}"), ("format", "exr"), ("format.bit_depth", "32-bit float"),
                   ("format.input_color_space", "linear")], title=f"{name}.exr (32-bit float, for Nuke)", mode=mode)


PASSES_SOURCE = "passes_scout.jpg"


def passes_loaders(g, x, y):
    dp = g.node("DepthPro2Loader", (x, y), (440, 130), [("model", "depthpro2-h"), ("precision", "bf16"), ("device", "auto")],
                what="loads Depth Pro 2, depth in metres (downloads on first use)")
    moge = g.node("LoadMoGeModel", (x, y + 180), (440, 60), [("model_name", "moge_3_vitg_fp16.safetensors")], what="loads MoGe 3, the scene in 3D",
                  models=hf("Comfy-Org/MoGe", "geometry_estimation/moge_3_vitg_fp16.safetensors", "geometry_estimation"))
    sam = g.node("CheckpointLoaderSimple", (x, y + 290), (440, 110), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")],
                 what="loads SAM 3.1, finds what you name",
                 models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
    mari = g.node("UNETLoader", (x, y + 450), (440, 90), [("unet_name", "qwen_image_edit_2509_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads Qwen Edit 2509, Marigold's base (MARIGOLD on only)",
                  models=hf("Comfy-Org/marigold-v2-0", "diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors", "diffusion_models"))
    m = [dp, moge, sam, mari, g.set_("DEPTH_MODEL", dp, 0, (x + 470, y + 10)), g.set_("MOGE_MODEL", moge, 0, (x + 470, y + 190)),
         g.set_("SAM_MODEL", sam, 0, (x + 470, y + 300)), g.set_("SAM_CLIP", sam, 1, (x + 470, y + 350)), g.set_("MARIGOLD_BASE", mari, 0, (x + 470, y + 460))]
    return m + pose_loaders(g, x, g.bottom(m) + 80)


def depth_body(g, x, y, gets):
    dp = g.node("DepthPro2Estimate", (x, y), (380, 200), defaults("DepthPro2Estimate", estimate_focal_length=True), what="how far away everything is")
    col = g.node("DepthPro2Colorize", (x, y + 240), (380, 90), [("colormap", "turbo")], what="a colour view (near = red)")
    png = save_png(g, (x + 420, y), "depth", title="depth.png (grey, white = near)")
    z = g.node("DepthPro2SaveFloat", (x + 420, y + 380), (440, 170), [("filename_prefix", "passes/depth_z"), ("format", "exr"), ("sky_value", 1000.0)],
               what="depth_z.exr: metres, channel Z, for Nuke")
    pv = g.node("PreviewImage", (x + 420, y + 600), (440, 330), [], what="colour view")
    g.link(gets["DEPTH_MODEL"], 0, dp, "model")
    g.link(gets["IMAGE"], 0, dp, "image")
    g.link(dp, 1, col, "depth")
    g.link(dp, 0, png, "images")
    g.link(dp, 1, z, "depth")
    g.link(dp, 2, z, "focal_length_px", "FLOAT")
    g.link(col, 0, pv, "images")
    return [dp, col, png, z, pv, g.set_("DEPTH_GREY", dp, 0, (x, y + 380))]


def moge_body(g, x, y, gets):
    inf = g.node("MoGeInference", (x, y), (380, 230), [("resolution_level", 9), ("fov_x_degrees", 0.0), ("batch_size", 4), ("force_projection", True),
                                                       ("apply_mask", True), ("refine_steps", 3)], what="the scene in 3D")
    normals = g.node("MoGeRender", (x, y + 270), (380, 60), [("output", "normal_opengl")], what="normals (OpenGL)")
    png = save_png(g, (x + 420, y), "normals_moge", title="normals_moge.png")
    exr = save_exr(g, (x + 420, y + 380), "normals_moge")
    g.link(gets["MOGE_MODEL"], 0, inf, "moge_model")
    g.link(gets["IMAGE"], 0, inf, "image")
    g.link(inf, 0, normals, "moge_geometry")
    g.link(normals, 0, png, "images")
    g.link(normals, 0, exr, "images")
    return [inf, normals, png, exr, g.set_("NORMALS", normals, 0, (x, y + 370))]


def lines_pose_body(g, x, y, gets):
    canny = g.node("Canny", (x, y), (380, 110), [("low_threshold", 0.2), ("high_threshold", 0.5)], what="every edge")
    resize = g.node("ResizeImageMaskNode", (x, y + 150), (380, 130), [("resize_type", "scale longer dimension"), ("resize_type.longer_size", 1024),
                                                                      ("scale_method", "area")], what="long side 1024")
    det = g.node("RTDETR_detect", (x, y + 320), (380, 130), [("threshold", 0.4), ("class_name", "person"), ("max_detections", 10)], what="finds the people")
    ext = g.node("SDPoseKeypointExtractor", (x, y + 490), (380, 100), [("batch_size", 16)], what="reads each one's pose")
    draw = g.node("SDPoseDrawKeypoints", (x, y + 630), (380, 250), [("draw_body", True), ("draw_hands", True), ("draw_face", True), ("draw_feet", True),
                                                                    ("stick_width", 4), ("face_point_size", 2), ("score_threshold", 0.3), ("draw_head", True)],
                  what="draws the skeletons")
    lp = save_png(g, (x + 420, y), "lines_canny", title="lines_canny.png")
    pp = save_png(g, (x + 420, y + 380), "pose_sdpose", title="pose_sdpose.png")
    g.link(gets["IMAGE"], 0, canny, "image")
    g.link(gets["IMAGE"], 0, resize, "input")
    g.link(gets["PERSON_FINDER"], 0, det, "model")
    g.link(resize, 0, det, "image")
    g.link(gets["POSE_MODEL"], 0, ext, "model")
    g.link(gets["POSE_VAE"], 0, ext, "vae")
    g.link(resize, 0, ext, "image")
    g.link(det, 0, ext, "bboxes")
    g.link(ext, 0, draw, "keypoints")
    g.link(canny, 0, lp, "images")
    g.link(draw, 0, pp, "images")
    return [canny, resize, det, ext, draw, lp, pp, g.set_("LINES", canny, 0, (x, y + 920)), g.set_("POSE", draw, 0, (x + 200, y + 920))]


def segment_body(g, x, y, gets):
    txt = g.node("CLIPTextEncode", (x, y), (380, 100), [("text", "")], what="SEGMENT, for SAM")
    det = g.node("SAM3_Detect", (x, y + 140), (380, 160), [("threshold", 0.5), ("refine_iterations", 2), ("individual_masks", False)], what="finds it: the mask")
    as_img = g.node("MaskToImage", (x, y + 340), (380, 50), [], what="mask → image")
    cut = g.node("JoinImageWithAlpha", (x, y + 430), (380, 70), [], what="cut-out (alpha = mask)")
    inv = g.node("InvertMask", (x, y + 620), (380, 60), [], what="flip it (Join Image with Alpha expects it flipped)")
    png = save_png(g, (x + 420, y), "mask_sam3", title="mask_sam3.png")
    cpng = save_png(g, (x + 420, y + 380), "cutout_sam3", title="cutout_sam3.png (RGBA)")
    g.link(gets["SAM_CLIP"], 0, txt, "clip")
    g.link(gets["SEGMENT"], 0, txt, "text", "STRING")
    g.link(gets["SAM_MODEL"], 0, det, "model")
    g.link(gets["IMAGE"], 0, det, "image")
    g.link(txt, 0, det, "conditioning")
    g.link(gets["THRESHOLD"], 0, det, "threshold", "FLOAT")
    g.link(det, 0, as_img, "mask")
    g.link(as_img, 0, png, "images")
    g.link(gets["IMAGE"], 0, cut, "image")
    g.link(det, 0, inv, "mask")
    g.link(inv, 0, cut, "alpha")
    g.link(cut, 0, cpng, "images")
    return [txt, det, as_img, cut, inv, png, cpng, g.set_("MASK_IMAGE", as_img, 0, (x, y + 540))]


def marigold_body(g, x, y, gets):
    nodes = []
    outs = []
    for k, kind in enumerate(("normals", "albedo")):
        yy = y + k * 720
        lora_file = f"marigold_v2_{kind}.safetensors"
        lora = g.node("LoraLoaderModelOnly", (x, yy), (340, 90), [("lora_name", lora_file), ("strength_model", 1.0)], what=f"Marigold {kind} LoRA",
                      models=hf("Comfy-Org/marigold-v2-0", f"loras/{lora_file}", "loras"))
        shift = g.node("ModelSamplingAuraFlow", (x, yy + 130), (340, 80), [("shift", 1.73), ("sampling", "img_to_img_velocity")], what="sampling shift")
        cond = g.node("ConditioningLoader", (x, yy + 250), (340, 60), [("conditioning_name", f"marigold_v2_{kind}_conditioning.safetensors")],
                      what=f"the {kind} conditioning (from a file)",
                      models=hf("Comfy-Org/marigold-v2-0", f"embeddings/marigold_v2_{kind}_conditioning.safetensors", "embeddings"))
        vae = g.node("VAELoader", (x, yy + 350), (340, 60), [("vae_name", f"marigold_v2_{kind}_vae.safetensors")], what=f"the {kind} VAE",
                     models=hf("Comfy-Org/marigold-v2-0", f"vae/marigold_v2_{kind}_vae.safetensors", "vae"))
        enc = g.node("VAEEncode", (x, yy + 450), (340, 50), [], what="your image as a latent")
        guider = g.node("BasicGuider", (x + 380, yy), (300, 60), [], what="model + conditioning")
        noise = g.node("DisableNoise", (x + 380, yy + 100), (300, 40), [], what="no random noise")
        sampler = g.node("KSamplerSelect", (x + 380, yy + 180), (300, 60), [("sampler_name", "euler")], what="euler")
        sigmas = g.node("ManualSigmas", (x + 380, yy + 280), (300, 80), [("sigmas", "0.5, 0")], what="one step (0.5 → 0)")
        sca = g.node("SamplerCustomAdvanced", (x + 380, yy + 400), (300, 120), [], what=f"predicts the {kind}")
        dec = g.node("VAEDecode", (x + 720, yy), (300, 50), [], what="latent → pixels")
        post = g.node("MarigoldV2PostProcess", (x + 720, yy + 90), (300, 60), [("prediction", kind)], what=f"cleans up the {kind}")
        g.link(gets["MARIGOLD_BASE"], 0, lora, "model")
        g.link(lora, 0, shift, "model")
        g.link(shift, 0, guider, "model")
        g.link(cond, 0, guider, "conditioning")
        g.link(gets["IMAGE"], 0, enc, "pixels")
        g.link(vae, 0, enc, "vae")
        g.link(noise, 0, sca, "noise")
        g.link(guider, 0, sca, "guider")
        g.link(sampler, 0, sca, "sampler")
        g.link(sigmas, 0, sca, "sigmas")
        g.link(enc, 0, sca, "latent_image")
        g.link(sca, 0, dec, "samples")
        g.link(vae, 0, dec, "vae")
        g.link(dec, 0, post, "image")
        nodes += [lora, shift, cond, vae, enc, guider, noise, sampler, sigmas, sca, dec, post]
        outs.append(post)
    sx = x + 1060
    for k, (kind, post) in enumerate(zip(("normals", "albedo"), outs)):
        yy = y + k * 720
        sw = g.node("ComfySwitchNode", (sx, yy), (300, 100), [("switch", False)], what=f"MARIGOLD on? {kind} : your image")
        pv = g.node("PreviewImage", (sx, yy + 140), (440, 380), [], what=f"Marigold {kind} (right-click → Save Image)")
        g.link(gets["IMAGE"], 0, sw, "on_false")
        g.link(post, 0, sw, "on_true")
        g.link(gets["MARIGOLD"], 0, sw, "switch", "BOOLEAN")
        g.link(sw, 0, pv, "images")
        nodes += [sw, pv]
    return nodes


def contact_step(g, x, y, num):
    names = ("IMAGE", "DEPTH_GREY", "NORMALS", "LINES", "POSE", "MASK_IMAGE")
    gets = [g.get(n, (x, y + i * 50)) for i, n in enumerate(names)]
    st = lambda d, yy, what: g.node("ImageStitch", (x + 270, yy), (320, 170), [("direction", d), ("match_image_size", True), ("spacing_width", 8),
                                                                              ("spacing_color", "black")], what=what)
    a1, a2 = st("right", 0, "image | depth"), st("right", 210, "… | normals")
    b1, b2 = st("right", 420, "lines | pose"), st("right", 630, "… | mask")
    both = st("down", 840, "row 1 over row 2")
    save = g.node("SaveImage", (x + 630, 0), (1000, 760), [("filename_prefix", "passes/contact")], what="every pass at a glance (saved)")
    g.link(gets[0], 0, a1, "image1")
    g.link(gets[1], 0, a1, "image2")
    g.link(a1, 0, a2, "image1")
    g.link(gets[2], 0, a2, "image2")
    g.link(gets[3], 0, b1, "image1")
    g.link(gets[4], 0, b1, "image2")
    g.link(b1, 0, b2, "image1")
    g.link(gets[5], 0, b2, "image2")
    g.link(a2, 0, both, "image1")
    g.link(b2, 0, both, "image2")
    g.link(both, 0, save, "images")
    members = gets + [a1, a2, b1, b2, both, save]
    g.group(f"{num} Result · all passes at a glance (each one is saved in its own step too)", members, G_RESULT)
    return members


def build_passes():
    rows = [("Your image", """**SOURCE IMAGE**: any photo, render or frame. The example is a scout of the frozen wastes in front of a dragon's skull, made with **1-create/cinematic** (a whole person, real depth and strong outlines, so every pass has something to show).

Passes work at any size; the models resize inside and give each pass back at the image's size (pose: long side 1024).""", 520,
             [("SOURCE_IMAGE", "LoadImage", 420, [("image", PASSES_SOURCE), ("upload", "image")], "the picture to take apart", [("IMAGE", 0)])]),
            ("What to segment", """**SEGMENT**: one word or a short phrase: *person*, *spear*, *torch*, *the dragon skull*. SAM 3.1 finds every match and cuts it out.

**THRESHOLD**: lower finds more (and more false hits), higher is stricter.""", 330,
             [("SEGMENT", "PrimitiveStringMultiline", 110, [("value", "person")], "what SAM cuts out", None),
              ("THRESHOLD", "PrimitiveFloat", 90, [("value", 0.5)], "0.3 more … 0.7 stricter", None)]),
            ("Marigold", """**MARIGOLD** on: two extra passes from **Marigold v2**: finer **normals** and the **albedo** (the surface colour without light and shadow, for relighting). It runs Qwen Edit 2509 (20 GB), about 15 s more.

Its two passes show in **⑤** as previews: right-click → *Save Image* to keep them. MoGe's normals in **②** are always saved, as PNG and EXR.""", 330,
             [("MARIGOLD", "PrimitiveBoolean", 70, [("value", False)], "normals and albedo from Marigold v2", None)])]
    steps = [
        body_step("Depth (Depth Pro 2)", """**Depth**: how far away each pixel is, white = near. *Depth Pro 2* measures it in **metres**, with the sharpest edges (hair, fingers): `depth.png` for AI guides and previews, `depth_z.exr` (metres, channel *Z*) for ZDefocus, fog and depth mattes in Nuke.""",
                  ("IMAGE", "DEPTH_MODEL"), depth_body),
        body_step("Normals (MoGe 3)", """**Normals**: which way each surface faces, as colour (OpenGL: red = x, green = y, blue = z), from *MoGe 3*'s 3D estimate of the scene. In Nuke or Blender: **relight** the image with new lights. Saved as PNG and 32-bit EXR.""",
                  ("IMAGE", "MOGE_MODEL"), moge_body),
        body_step("Lines and pose", """**Lines** (*Canny*): every outline, white on black: for line-guided AI and roto reference. **Pose**: *RT-DETR* finds the people, *SDPose* reads body, hands, face and feet: for pose-guided AI and motion transfer.""",
                  ("IMAGE", "POSE_MODEL", "POSE_VAE", "PERSON_FINDER"), lines_pose_body),
        body_step("Segment (SAM 3.1)", """**Segment**: a mask of whatever you typed in **SEGMENT**, and a cut-out with that mask as alpha: a fast garbage matte or roto start (refine it in **6-mattes**), or where an edit should work (**2-edit/edit**).""",
                  ("IMAGE", "SEGMENT", "THRESHOLD", "SAM_MODEL", "SAM_CLIP"), segment_body),
        body_step("Normals and albedo (Marigold v2, MARIGOLD on)", """**Marigold v2** (MARIGOLD on): Qwen Edit 2509 with Marigold's LoRAs predicts **normals** (finer than MoGe's on small detail) and **albedo** (colour without lighting) in one deterministic step each: no random noise, so the same image always gives the same pass. Off, the switches stop here and nothing runs.""",
                  ("IMAGE", "MARIGOLD", "MARIGOLD_BASE"), marigold_body),
        contact_step,
    ]
    return house_workflow(
        rows, models_hood(passes_loaders), steps,
        """# Passes · depth, normals, lines, pose, masks

One image in, the **utility passes** out: the extra images VFX and AI pipelines use to understand a picture's shape, outlines, people and objects.

| Pass | Model | What it's for |
|---|---|---|
| **Depth** | Depth Pro 2 | fog, defocus, depth mattes (metres), depth-guided AI |
| **Normals** | MoGe 3 | relighting, matching CG to the plate |
| **Lines** | Canny | line-guided AI, roto reference |
| **Pose** | SDPose | pose-guided AI, motion transfer |
| **Segment** | SAM 3.1 | a mask of anything you name |
| **Normals / albedo** | Marigold v2 | relighting (MARIGOLD on) |

## Read it left to right
1. **CONTROL PANEL**: SOURCE IMAGE, what to SEGMENT, MARIGOLD on or off.
2. **① Depth → ② Normals → ③ Lines and pose → ④ Segment → ⑤ Marigold → ⑥ Result** (all passes on one sheet).

Every pass is saved to `output/passes/`; depth and normals also as **32-bit float EXR** (linear) for Nuke / Resolve / Blender. About 20 s for all of them (RTX 3090).""",
        next_note="""## Next →

- **Use the passes**: redraw the same composition from its depth, lines or pose, and depth fog: **3-passes/use-the-passes**.
- **Depth for a whole clip**, position pass and point cloud: **3-passes/depth-pro**.
- **Refine the SAM mask** into a hair-accurate matte: **6-mattes**.
- **Change what's in the mask**: **2-edit/edit**.""",
        built="""## How this was built

Each step is one of ComfyUI's **Image Tools** templates, unpacked into the house layout with one shared input (**IMAGE**):

- **Depth Pro 2** (community pack *ComfyUI-DepthPro2*) replaces Depth Anything 3: real metres and cleaner edges, and the same depth the lens finish uses everywhere else in the library.
- **MoGe 3** (*Geometry Estimation*): MoGeInference → MoGeRender normals.
- **SDPose** (*Pose Detection: SDPose Multi-Person*): RT-DETR boxes → SDPose keypoints → draw.
- **SAM 3.1** (*Image Segmentation: SAM3*): your word, encoded with SAM's own CLIP → SAM3 Detect.
- **Marigold v2** (*Surface Normal / Albedo Estimation*): Qwen Edit 2509 + LoRA, DisableNoise + ManualSigmas = one step. The MARIGOLD switch is lazy, so off, none of it loads.

**Try this**: SEGMENT *spear* or *the dragon skull*; MARIGOLD on and compare its normals with MoGe's; Canny thresholds 0.1 / 0.3 for finer lines.""",
        license_="Depth Pro 2 (Apple sample-code and research licences), MIT (MoGe 3, SDPose), SAM License (SAM 3.1), Apache 2.0 (Marigold v2).")


GUIDES = [
    ("Depth", "Generate a new photograph that follows the first image exactly: it is a depth map (bright = near, dark = far). Keep its composition, perspective, camera angle and every shape in the same place, at the same distance. The new scene:"),
    ("Lines", "Generate a new photograph that follows the first image exactly: it is a line drawing of the scene's edges. Keep every outline, the composition and the perspective. The new scene:"),
    ("Pose", "Generate a photograph of the people in exactly the poses of the stick-figure skeletons in the first image, at the same positions and sizes in the frame. The new scene:"),
]
GUIDE_LIBRARY = "\n".join(f"GUIDE · {n}:: {t}" for n, t in GUIDES)
HALL = "guided_throne.jpg"


def pose_loaders(g, x, y):
    ckpt = g.node("CheckpointLoaderSimple", (x, y), (440, 110), [("ckpt_name", "sdpose_wholebody_fp16.safetensors")],
                  what="loads SDPose, reads body, hands and face (GUIDE Pose only)",
                  models=hf("Comfy-Org/SDPose", "checkpoints/sdpose_wholebody_fp16.safetensors", "checkpoints"))
    det = g.node("UNETLoader", (x, y + 160), (440, 90), [("unet_name", "rt_detr_v4-x-hgnet_fp16.safetensors"), ("weight_dtype", "default")],
                 what="loads RT-DETR, finds the people (GUIDE Pose only)",
                 models=hf("Comfy-Org/SDPose", "diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors", "diffusion_models"))
    return [ckpt, det, g.set_("POSE_MODEL", ckpt, 0, (x + 470, y + 10)), g.set_("POSE_VAE", ckpt, 2, (x + 470, y + 60)),
            g.set_("PERSON_FINDER", det, 0, (x + 470, y + 170))]


def guide_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("IMAGE", "GUIDE_INDEX", "DEPTH_MODEL", "POSE_MODEL", "POSE_VAE", "PERSON_FINDER"))}
    c1, c2, c3 = x + 270, x + 690, x + 1110
    depth = g.node("DepthPro2Estimate", (c1, y0), (380, 200), defaults("DepthPro2Estimate", estimate_focal_length=True), what="Depth: Depth Pro 2 (near = bright)")
    free = g.node("VRAM_Debug", (c1, y0 + 760), (380, 200), [("empty_cache", True), ("gc_collect", True), ("unload_all_models", True)], what="frees the GPU for the depth model")
    g.link(gets["IMAGE"], 0, free, "image_pass")
    canny = g.node("Canny", (c1, y0 + 240), (380, 120), [("low_threshold", 0.15), ("high_threshold", 0.35)], what="Lines: the edges (Canny)")
    resize = g.node("ResizeImageMaskNode", (c2, y0), (380, 130), [("resize_type", "scale longer dimension"), ("resize_type.longer_size", 1024),
                                                                   ("scale_method", "area")], what="Pose: long side 1024")
    det = g.node("RTDETR_detect", (c2, y0 + 170), (380, 130), [("threshold", 0.4), ("class_name", "person"), ("max_detections", 10)], what="finds the people")
    ext = g.node("SDPoseKeypointExtractor", (c2, y0 + 340), (380, 100), [("batch_size", 16)], what="reads each one's pose")
    draw = g.node("SDPoseDrawKeypoints", (c2, y0 + 480), (380, 250), [("draw_body", True), ("draw_hands", True), ("draw_face", True), ("draw_feet", True),
                                                                      ("stick_width", 4), ("face_point_size", 2), ("score_threshold", 0.3), ("draw_head", True)],
                  what="Pose: the skeletons")
    is_depth = g.node("ComfyMathExpression", (c3, y0), (360, 110), [("expression", "a == 0")], what="GUIDE is Depth?", sockets=MATH1)
    is_lines = g.node("ComfyMathExpression", (c3, y0 + 150), (360, 110), [("expression", "a == 1")], what="GUIDE is Lines?", sockets=MATH1)
    sw_lp = g.node("ComfySwitchNode", (c3, y0 + 300), (360, 100), [("switch", False)], what="lines or pose")
    sw_d = g.node("ComfySwitchNode", (c3, y0 + 440), (360, 100), [("switch", False)], what="depth, or the other one")
    g.link(gets["DEPTH_MODEL"], 0, depth, "model")
    g.link(free, 1, depth, "image")
    g.link(gets["IMAGE"], 0, canny, "image")
    g.link(gets["IMAGE"], 0, resize, "input")
    g.link(gets["PERSON_FINDER"], 0, det, "model")
    g.link(resize, 0, det, "image")
    g.link(gets["POSE_MODEL"], 0, ext, "model")
    g.link(gets["POSE_VAE"], 0, ext, "vae")
    g.link(resize, 0, ext, "image")
    g.link(det, 0, ext, "bboxes")
    g.link(ext, 0, draw, "keypoints")
    g.link(gets["GUIDE_INDEX"], 0, is_depth, "values.a", "INT")
    g.link(gets["GUIDE_INDEX"], 0, is_lines, "values.a", "INT")
    g.link(draw, 0, sw_lp, "on_false")
    g.link(canny, 0, sw_lp, "on_true")
    g.link(is_lines, 2, sw_lp, "switch", "BOOLEAN")
    g.link(sw_lp, 0, sw_d, "on_false")
    g.link(depth, 0, sw_d, "on_true")
    g.link(is_depth, 2, sw_d, "switch", "BOOLEAN")
    note = flow_note(g, x, y, c3 + 360 - x, """The three guides, from your image: **Depth** (*Depth Pro 2*: how far away everything is), **Lines** (*Canny*: every edge), **Pose** (*RT-DETR* finds the people, *SDPose* reads body, hands and face). Two lazy switches pass on only the GUIDE you picked; lines and pose don't run unless picked. The depth always runs: the fog uses it.""")
    members = [note, *gets.values(), free, depth, canny, resize, det, ext, draw, is_depth, is_lines, sw_lp, sw_d,
               g.set_("GUIDE_IMAGE", sw_d, 0, (c3, y0 + 580)), g.set_("DEPTH", depth, 0, (c1, y0 + 400))]
    g.group(f"{num} Make the guide", members, G_FLOW)
    return members


def guided_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
            enumerate(("GUIDE", "GUIDE_LIBRARY", "FINAL_PROMPT", "GUIDE_IMAGE", "SEED", "QWEN_MODEL", "QWEN_CLIP", "QWEN_VAE"))}
    bx = x + 270
    nodes, words = lookup(g, bx, y0, "GUIDE", gets["GUIDE"], gets["GUIDE_LIBRARY"], "the guide's instruction")
    fmt = g.node("StringFormat", (bx, y0 + 280), (710, 150), [("f_string", "{a} {b}")], what="the guide's instruction + your scene", sockets=str_sockets(2))
    cx = bx + 750
    enc = g.node("TextEncodeQwenImage21", (cx, y0), (400, 220), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                 what="the guide (image 1) + the prompt",
                 sockets=[{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                          {"name": "vae", "type": "VAE", "shape": 7}])
    ks = g.node("KSampler", (cx, y0 + 260), (400, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 1.0),
                                                           ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], what="draws it (25 steps)")
    dec = g.node("VAEDecode", (cx, y0 + 600), (400, 60), [], what="latent → pixels")
    g.link(words, 0, fmt, "values.a")
    g.link(gets["FINAL_PROMPT"], 0, fmt, "values.b")
    g.link(gets["QWEN_CLIP"], 0, enc, "clip")
    g.link(gets["GUIDE_IMAGE"], 0, enc, "images.image_1")
    g.link(gets["QWEN_VAE"], 0, enc, "vae")
    g.link(fmt, 0, enc, "prompt", "STRING")
    g.link(gets["QWEN_MODEL"], 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(enc, 1, ks, "negative")
    g.link(enc, 2, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["QWEN_VAE"], 0, dec, "vae")
    note = flow_note(g, x, y, cx + 400 - x, """**Qwen Image 2.1** gets the guide as *image 1* and an instruction that says what it is (*a depth map… keep every shape in place*), from **GUIDE LIBRARY**, followed by your scene. It was trained to follow depth, edges and poses this way, so no ControlNet is needed. The guide also sets the new image's size. 25 steps at CFG 1, about 40 s.""")
    members = [note, *gets.values(), *nodes, fmt, enc, ks, dec, g.set_("DRAFT", dec, 0, (cx, y0 + 700))]
    g.group(f"{num} Make the new image (Qwen Image 2.1)", members, G_FLOW)
    return members


def fog_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("IMAGE", "DEPTH", "FOG_AMOUNT", "FOG_COLOUR"))}
    c1, c2 = x + 270, x + 650
    to_mask = g.node("ImageToMask", (c1, y0), (340, 90), [("channel", "red")], what="depth → mask (near = white)")
    inv = g.node("InvertMask", (c1, y0 + 130), (340, 60), [], what="inverted: far = white")
    isz = g.node("GetImageSize", (c1, y0 + 230), (340, 100), [], what="the image's size")
    solid = g.node("SolidMask", (c1, y0 + 370), (340, 130), [("value", 0.7), ("width", 512), ("height", 512)], what="FOG AMOUNT everywhere")
    mul = g.node("MaskComposite", (c1, y0 + 540), (340, 170), [("x", 0), ("y", 0), ("operation", "multiply")], what="far × amount")
    fog = g.node("EmptyImage", (c2, y0), (340, 170), [("width", 512), ("height", 512), ("batch_size", 1), ("color", 0xB8C4D0)], what="a plate of the fog colour")
    comp = g.node("ImageCompositeMasked", (c2, y0 + 210), (340, 170), [("x", 0), ("y", 0), ("resize_source", False)], what="fog over the image")
    g.link(gets["DEPTH"], 0, to_mask, "image")
    g.link(to_mask, 0, inv, "mask")
    g.link(gets["IMAGE"], 0, isz, "image")
    g.link(gets["FOG_AMOUNT"], 0, solid, "value", "FLOAT")
    g.link(isz, 0, solid, "width", "INT")
    g.link(isz, 1, solid, "height", "INT")
    g.link(inv, 0, mul, "destination")
    g.link(solid, 0, mul, "source")
    g.link(isz, 0, fog, "width", "INT")
    g.link(isz, 1, fog, "height", "INT")
    g.link(gets["FOG_COLOUR"], 0, fog, "color", "INT")
    g.link(gets["IMAGE"], 0, comp, "destination")
    g.link(fog, 0, comp, "source")
    g.link(mul, 0, comp, "mask")
    note = flow_note(g, x, y, c2 + 340 - x, "**Depth fog**, no AI: the depth becomes a mask, inverted so far = white, multiplied by **FOG AMOUNT**; a plate of **FOG COLOUR** is laid over your image through it. What Nuke does with a depth channel.")
    members = [note, *gets.values(), to_mask, inv, isz, solid, mul, fog, comp, g.set_("FOGGED", comp, 0, (c2, y0 + 420))]
    g.group(f"{num} Depth fog (compositing)", members, G_FLOW)
    return members


def passes_result(g, x, y, num):
    gets = [g.get(n, (x, yy)) for n, yy in (("NEW_IMAGE", 0), ("IMAGE", 760), ("NEW_IMAGE", 810), ("GUIDE_IMAGE", 1480), ("FOGGED", 1530))]
    save = g.node("SaveImage", (x + 270, 0), (900, 700), [("filename_prefix", "use-the-passes/guided")], what="saved to output/use-the-passes/")
    cmp_ = g.node("ImageCompare", (x + 270, 760), (900, 660), [], what="your image / the new image (drag)")
    pv = g.node("PreviewImage", (x + 270, 1480), (440, 380), [], what="the guide it followed")
    fsave = g.node("SaveImage", (x + 730, 1480), (440, 380), [("filename_prefix", "use-the-passes/fog")], what="depth fog (saved)")
    g.link(gets[0], 0, save, "images")
    g.link(gets[1], 0, cmp_, "image_a")
    g.link(gets[2], 0, cmp_, "image_b")
    g.link(gets[3], 0, pv, "images")
    g.link(gets[4], 0, fsave, "images")
    members = gets + [save, cmp_, pv, fsave]
    g.group(f"{num} Result", members, G_RESULT)
    return members


def use_the_passes():
    rows = [("Your image", """**SOURCE IMAGE**: the picture whose structure is kept: a still, a frame of your film, a set photo, a render. The example is a throne hall built from a dragon's bones, made with **1-create/cinematic**.""", 520,
             [("SOURCE_IMAGE", "LoadImage", 420, [("image", HALL), ("upload", "image")], "the picture to redraw", [("IMAGE", 0)])]),
            ("The new image", """**PROMPT**: what the new image should be. With the **PROMPT HELPER** on, an idea is enough (*abandoned and half flooded*): the helper looks at your image and writes the full description, keeping every element in its place.

**GUIDE**: what is kept.
- **Depth**: the 3D layout, where things are and how far: the most freedom for materials, era and light.
- **Lines**: every outline: the closest to the original drawing (restyle, era change, sketch → render).
- **Pose**: only the people's poses and places; everything else is new.

""" + QUALITY_NOTE + """

**SEED**: another take.""", 900,
             [("PROMPT", "PrimitiveStringMultiline", 200, [("value", "the same throne hall a thousand years later, roofless and drowned, clear turquoise water over the floor, moss and white blossom on the bones, the columns and the great horned skull of old bone, golden morning light falling through the ribs")],
               "the new image (an idea is enough with the helper)", None),
              ("GUIDE", "CustomCombo", 110, combo([n for n, _ in GUIDES]), "what to keep: depth, lines or pose", [("GUIDE", 0), ("GUIDE_INDEX", 1)]),
              *quality_rows(),
              ("SEED", "PrimitiveInt", 100, [("value", 7), ("control_after_generate", "fixed")], "a new number = a new take", None)]),
            helper_row("Type an idea (*the same hall as the bridge of an alien starship*) and it **looks at your image** and writes the new scene with every element in the same place.", default="Qwen"),
            ("Depth fog", """**FOG AMOUNT**: 0 = none, 1 = the far distance fully fogged.

**FOG COLOUR**: pale blue-grey reads as haze, warm orange as dust, dark blue as night mist.

The fog goes on **your** image (it uses its depth): the VFX use of a depth pass, no AI.""", 420,
             [("FOG_AMOUNT", "PrimitiveFloat", 90, [("value", 0.7)], "0 none … 1 thick", None),
              ("FOG_COLOUR", "PrimitiveInt", 100, [("value", 0xB8C4D0), ("control_after_generate", "fixed")], "the fog's colour", None)])]
    def loaders(g, x, y):
        m = qwen21_loaders(g, x, y, why="the new image", full=True)
        m += depth_loader(g, x, g.bottom(m) + 80)
        m += pose_loaders(g, x, g.bottom(m) + 80)
        return m + final_loaders(g, x, g.bottom(m) + 80)
    return house_workflow(
        rows, shot_hood(loaders, helper=helper_text("guided_helper"), finish=False,
                        texts=[("GUIDE_LIBRARY", GUIDE_LIBRARY, "GUIDE LIBRARY: what the model is told each guide is")]),
        [guide_step, lambda g, x, y, n: prompt_step(g, x, y, title=f"{n} Write the prompt", image="IMAGE", canvas=False, what_for="the new image"),
         guided_step, final_step("DRAFT", "NEW_IMAGE"), fog_step, passes_result],
        """# Use the passes · guided images and depth fog

What passes are **for**, in two uses:

**Redraw a shot with a guide (AI).** Keep the structure of your image (its **depth**, its **lines** or its people's **poses**) and change everything else: another era, a ruin, a set extension, a look-dev variation, a sketch turned into a render. **Qwen Image 2.1** follows the guide directly.

**Depth fog (VFX, no AI).** Fog that thickens with distance, from the depth pass, with plain compositing nodes.

## Read it left to right
1. **CONTROL PANEL**: SOURCE IMAGE, PROMPT (an idea is enough), GUIDE, the helper, the fog.
2. **① Make the guide** → **② Write the prompt** (the helper looks at your image) → **③ Make the new image** (~40 s) → **④ Depth fog** → **⑤ Result** (`output/use-the-passes/`).""",
        next_note="""## Next →

- **Make it move**: **4-video** with the new image as the start frame.
- **All the passes, saved as EXR**: **3-passes/passes**.
- **Fix a detail**: **2-edit/edit**.""",
        built="""## How this was built

It replaces our older Z-Image-Turbo + Fun Union ControlNet version. We tested the modern models on the same interior (2026-12-18):

- **Qwen Image 2.1** follows all three guides when it gets the guide as an image with an instruction that names it: depth (a flooded ruin in exactly the same layout), lines (every outline kept, restyled), pose (the person in the same place and pose).
- **FLUX 3 Klein** follows depth as well, but copies a line drawing's look literally and loses the pose's position, so it isn't used here.

The guides are the passes from **3-passes/passes** (Depth Pro 2, Canny, SDPose); the fog uses only core compositing nodes.

**Try this**: *the same hall as the bridge of a colossal alien starship, black metal ribs, glowing amber consoles instead of the braziers, a nebula behind the tall windows*; the same with GUIDE *Lines*; GUIDE *Pose* on a frame with a person; FOG COLOUR warm orange.""",
        license_="Qwen Research License (Qwen Image 2.1: research and non-commercial use); Depth Pro 2 (Apple sample-code and research licences); MIT (SDPose).")


def dp_depth_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("IMAGE", "VIDEO", "IS_VIDEO", "DP_MODEL", "FOCAL_MM"))}
    c1 = x + 270
    comps = g.node("GetVideoComponents", (c1, y0), (380, 140), [], what="video → frames")
    pick = g.node("ComfySwitchNode", (c1, y0 + 180), (380, 100), [("switch", False)], what="IS VIDEO? frames : image")
    dp = g.node("DepthPro2Video", (c1, y0 + 320), (380, 260), [("window", 16), ("overlap", 4), ("estimate_focal_length", True), ("mode", "buffered"),
                                                               ("focal_length_mm", 0.0), ("max_size", 0)], what="depth, 16 frames at a time")
    g.link(gets["VIDEO"], 0, comps, "video")
    g.link(gets["IMAGE"], 0, pick, "on_false")
    g.link(comps, 0, pick, "on_true")
    g.link(gets["IS_VIDEO"], 0, pick, "switch", "BOOLEAN")
    g.link(gets["DP_MODEL"], 0, dp, "model")
    g.link(pick, 0, dp, "images")
    g.link(gets["FOCAL_MM"], 0, dp, "focal_length_mm", "FLOAT")
    sets = [g.set_("FRAMES", pick, 0, (c1, y0 + 620)), g.set_("DEPTH_GREY", dp, 0, (c1 + 200, y0 + 620)), g.set_("DEPTH_M", dp, 1, (c1, y0 + 670)),
            g.set_("FOCAL_PX", dp, 2, (c1 + 200, y0 + 670)), g.set_("SKY", dp, 3, (c1, y0 + 720))]
    note = flow_note(g, x, y, 650, """**Depth Pro 2 Video** looks at 16 frames at a time (4 shared between windows) with **one focal length** for the whole clip, so the depth doesn't flicker. A still is a one-frame video, so the same node serves both; IS VIDEO only picks the frames.""")
    members = [note, *gets.values(), comps, pick, dp, *sets]
    g.group(f"{num} Depth (Depth Pro 2)", members, G_FLOW)
    return members


def dp_exr_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("DEPTH_M", "FOCAL_PX", "SKY_M", "SKY"))}
    c1, c2 = x + 270, x + 690
    zexr = g.node("DepthPro2SaveFloat", (c1, y0), (380, 170), [("filename_prefix", "depthpro/z/depth"), ("format", "exr"), ("sky_value", 1000.0)],
                  what="Z depth EXR (metres, channel Z)")
    pos = g.node("DepthPro2PositionPass", (c1, y0 + 210), (380, 170), [("max_depth", 0.0), ("cx_offset", 0.0), ("cy_offset", 0.0)],
                 what="position: X, Y, Z of every pixel")
    pexr = g.node("SaveImageAdvanced", (c1, y0 + 420), (380, 300), [("filename_prefix", "depthpro/position/P"), ("format", "exr"),
                  ("format.bit_depth", "32-bit float"), ("format.input_color_space", "linear")], what="position EXR (32-bit, metres)")
    color = g.node("DepthPro2Colorize", (c2, y0), (380, 90), [("colormap", "turbo")], what="a colour view (near = red)")
    skyimg = g.node("MaskToImage", (c2, y0 + 130), (380, 50), [], what="sky mask as an image")
    g.link(gets["DEPTH_M"], 0, zexr, "depth")
    g.link(gets["FOCAL_PX"], 0, zexr, "focal_length_px", "FLOAT")
    g.link(gets["SKY_M"], 0, zexr, "sky_value", "FLOAT")
    g.link(gets["DEPTH_M"], 0, pos, "depth")
    g.link(gets["FOCAL_PX"], 0, pos, "focal_length_px", "FLOAT")
    g.link(gets["SKY_M"], 0, pos, "max_depth", "FLOAT")
    g.link(pos, 0, pexr, "images")
    g.link(gets["DEPTH_M"], 0, color, "depth")
    g.link(gets["SKY"], 0, skyimg, "mask")
    sets = [g.set_("POSITION", pos, 0, (c2, y0 + 230)), g.set_("VALID", pos, 1, (c2 + 200, y0 + 230)), g.set_("COLOR", color, 0, (c2, y0 + 280)),
            g.set_("SKY_IMAGES", skyimg, 0, (c2 + 200, y0 + 280))]
    note = flow_note(g, x, y, c2 + 380 - x, """**The EXRs**: *Save Float* writes the metres to channel **Z**, with the focal length in the header (sky = FAR LIMIT, since infinity breaks comp maths). The **position pass** turns depth + focal length into every pixel's X, Y, Z (a pinhole camera), 32-bit, linear.""")
    members = [note, *gets.values(), zexr, pos, pexr, color, skyimg, *sets]
    g.group(f"{num} EXR files: Z depth and position", members, G_FLOW)
    return members


def dp_ply_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("POSITION", "VALID", "FRAMES"))}
    c1 = x + 270
    f_pos = g.node("ImageFromBatch", (c1, y0), (360, 100), [("batch_index", 0), ("length", 1)], what="first frame: position")
    v_img = g.node("MaskToImage", (c1, y0 + 140), (360, 50), [], what="valid → image")
    f_val = g.node("ImageFromBatch", (c1, y0 + 230), (360, 100), [("batch_index", 0), ("length", 1)], what="first frame: valid")
    v_msk = g.node("ImageToMask", (c1, y0 + 370), (360, 80), [("channel", "red")], what="→ mask")
    f_rgb = g.node("ImageFromBatch", (c1, y0 + 490), (360, 100), [("batch_index", 0), ("length", 1)], what="first frame: colour")
    ply = g.node("DepthPro2SavePLY", (c1, y0 + 630), (360, 120), [("filename_prefix", "depthpro/points")], what="point cloud (PLY, coloured)")
    g.link(gets["POSITION"], 0, f_pos, "image")
    g.link(gets["VALID"], 0, v_img, "mask")
    g.link(v_img, 0, f_val, "image")
    g.link(f_val, 0, v_msk, "image")
    g.link(gets["FRAMES"], 0, f_rgb, "image")
    g.link(f_pos, 0, ply, "position")
    g.link(v_msk, 0, ply, "valid")
    g.link(f_rgb, 0, ply, "image")
    note = flow_note(g, x, y, 630, """**Point cloud**: the first frame's positions, coloured by your image, as a PLY. Points past FAR LIMIT are dropped. Open it in Blender (*File → Import → Stanford PLY*), Houdini or MeshLab.""")
    members = [note, *gets.values(), f_pos, v_img, f_val, v_msk, f_rgb, ply]
    g.group(f"{num} Point cloud", members, G_FLOW)
    return members


def dp_result_step(g, x, y, num):
    gets = [g.get(n, (x, yy)) for n, yy in (("FRAMES", 0), ("COLOR", 50), ("DEPTH_GREY", 760), ("SKY_IMAGES", 810))]
    st = g.node("ImageStitch", (x + 270, 0), (320, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 0), ("spacing_color", "white")],
                what="your image | depth")
    pv = g.node("PreviewImage", (x + 630, 0), (900, 700), [], what="your image | depth (near = red)")
    sc = g.node("SaveImage", (x + 270, 760), (400, 360), [("filename_prefix", "depthpro/color/depth")], what="colour depth (saved)")
    sg = g.node("SaveImage", (x + 700, 760), (400, 360), [("filename_prefix", "depthpro/grey/depth")], what="grey depth, white = near (saved)")
    ss = g.node("SaveImage", (x + 1130, 760), (400, 360), [("filename_prefix", "depthpro/sky/sky")], what="sky mask (saved)")
    g.link(gets[0], 0, st, "image1")
    g.link(gets[1], 0, st, "image2")
    g.link(st, 0, pv, "images")
    g.link(gets[1], 0, sc, "images")
    g.link(gets[2], 0, sg, "images")
    g.link(gets[3], 0, ss, "images")
    members = gets + [st, pv, sc, sg, ss]
    g.group(f"{num} Result (the EXR and PLY files are in output/depthpro/)", members, G_RESULT)
    return members


def depth_pro():
    rows = [("Your source", """**IMAGE** (default) or, with **IS VIDEO** on, **VIDEO**: a still, a render, a frame or a whole clip (from **4-video**, **6-mattes** or your own footage). The depth keeps the source's size.

The examples: a knight at a broken bridge (from an arm's length to mountains, good for metres), and a rider coming through a forest of dragon bones, from **1-create/cinematic** and animated with **4-video** (MiniMax H3).""", 900,
             [("IMAGE", "LoadImage", 400, [("image", "depthpro_bridge.jpg"), ("upload", "image")], "a still", [("IMAGE", 0)]),
              ("VIDEO", "LoadVideo", 300, [("file", "depthpro_rider.mp4"), ("upload", "image")], "a clip (IS VIDEO on)", [("VIDEO", 0)]),
              ("IS_VIDEO", "PrimitiveBoolean", 70, [("value", False)], "off = IMAGE, on = VIDEO", None)]),
            ("Lens and model", """**FOCAL LENGTH**: the lens as a **35 mm equivalent** (a 50 mm on full frame is 50; phones store it in EXIF as *FocalLengthIn35mmFilm*). **0** = let the model estimate it. Metres scale with it, so a known lens gives true distances.

**FAR LIMIT**: sky and anything past this many metres. In the Z EXR the sky is written as this value; the position pass and point cloud drop points beyond it. 0 = no limit.

**DEPTH MODEL**: **H** is the sharpest (default); **S** is ~20× smaller for quick tests. Keep *precision* **bf16**.""", 640,
             [("FOCAL_LENGTH", "PrimitiveFloat", 90, [("value", 0.0)], "mm, 0 = estimate", [("FOCAL_MM", 0)]),
              ("FAR_LIMIT", "PrimitiveFloat", 90, [("value", 1000.0)], "metres", [("SKY_M", 0)]),
              ("DEPTH_MODEL", "DepthPro2Loader", 130, [("model", "depthpro2-h"), ("precision", "bf16"), ("device", "auto")], "H sharpest, S fastest",
               [("DP_MODEL", 0)])])]
    return house_workflow(
        rows, None, [dp_depth_step, dp_exr_step, dp_ply_step, dp_result_step],
        """# Depth Pro 2 · metric depth for compositing

Apple's **Depth Pro 2** gives depth in **metres**, not just near and far, with the sharpest edges of any depth model in the library (hair, fingers, railings), and it stays steady through a clip.

What you get, for a still or every frame of a clip:

- **Z depth EXR** (32-bit float, metres, channel *Z*): ZDefocus, fog, depth mattes in Nuke / Fusion / Resolve.
- **Position pass EXR** (X, Y, Z in metres, camera space): relight, project, place 3D things.
- **Sky mask** PNGs: a ready-made holdout.
- **Point cloud** (PLY, coloured) of the first frame: Blender, Houdini, MeshLab.
- **Previews**: colour (*turbo*) and grey (white = near).

## Read it left to right
1. **CONTROL PANEL**: IMAGE or VIDEO, the lens, the model.
2. **① Depth → ② EXR files → ③ Point cloud → ④ Result**. Files in `output/depthpro/`.

A still takes ~3 s (~10 s the first time); 5 s of video ~45 s, most of it writing two EXRs per frame (model H, RTX 3090).""",
        next_note="""## Next →

- **Defocus or fog in Nuke**: Read `depthpro/z/` (channel Z, metres) → ZDefocus, or a Grade keyed by depth.
- **Depth fog and depth-guided images in ComfyUI**: **3-passes/use-the-passes**.
- **Lens defocus with this depth**: the FINISH PANEL in **1-create**, **4-video** and **7-finish/lens-film-finish**.
- **A matte of one subject instead**: **6-mattes/draw-and-track**.""",
        built="""## How this was built

No ComfyUI template yet: built from the pack's own *v2depth* example. The pack's **Estimate** node treats a batch as unrelated photos; the **Video** node treats it as one shot, so one Video node serves both a still and a clip, and IS VIDEO only chooses the frames.

**The test** (RTX 3090): S, L and H download on first use (H is 3.5 GB). S and H were sharp; H placed small things at the right distance where S didn't. L returned empty depth with *auto* precision (fp16 overflows), so *precision* is **bf16**.

**Compared with 3-passes/passes**: that one gives every pass of a still; this one is the depth to hand a compositor: real metres, clean edges, a whole clip without flicker.

**Try this**: FOCAL LENGTH 24 vs 85 and compare the Z values; *colormap* gray; DEPTH MODEL S vs H on hair.""",
        license_="Apple Depth Pro 2: Apple sample-code licence for the code and Apple ML research licence for the weights (research use); check before client work.")


def layers_loaders(g, x, y):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "qwen_image_layered_fp8mixed.safetensors"), ("weight_dtype", "default")],
                  what="loads Qwen-Image-Layered, the model that splits",
                  models=hf("Comfy-Org/Qwen-Image-Layered_ComfyUI", "split_files/diffusion_models/qwen_image_layered_fp8mixed.safetensors", "diffusion_models"))
    shift = g.node("ModelSamplingAuraFlow", (x, y + 140), (440, 80), [("shift", 1.0), ("sampling", "flow")], what="its sampling shift")
    clip = g.node("CLIPLoader", (x, y + 270), (440, 110), [("clip_name", "qwen_2.5_vl_7b_fp8_scaled.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  what="loads its text encoder (Qwen 2.5 VL 7B)",
                  models=hf("Comfy-Org/HunyuanVideo_1.5_repackaged", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, y + 430), (440, 60), [("vae_name", "qwen_image_layered_vae.safetensors")], what="loads the layered VAE (RGBA)",
                 models=hf("Comfy-Org/Qwen-Image-Layered_ComfyUI", "split_files/vae/qwen_image_layered_vae.safetensors", "vae"))
    g.link(unet, 0, shift, "model")
    return [unet, shift, clip, vae, g.set_("LAYERED_MODEL", shift, 0, (x + 470, y + 150)), g.set_("LAYERED_CLIP", clip, 0, (x + 470, y + 280)),
            g.set_("LAYERED_VAE", vae, 0, (x + 470, y + 440))]


def layers_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
            enumerate(("IMAGE", "SIZE", "LAYERS", "FINAL_DESCRIPTION", "SEED", "LAYERED_MODEL", "LAYERED_CLIP", "LAYERED_VAE"))}
    c1, c2, c3 = x + 270, x + 670, x + 1070
    scale = g.node("ImageScaleToMaxDimension", (c1, y0), (360, 100), [("upscale_method", "lanczos"), ("largest_size", 640)], what="long side → SIZE")
    size_ = g.node("GetImageSize", (c1, y0 + 140), (360, 100), [], what="its size")
    enc = g.node("VAEEncode", (c1, y0 + 280), (360, 50), [], what="the image as a latent")
    lat = g.node("EmptyQwenImageLayeredLatentImage", (c1, y0 + 370), (360, 130), [("width", 640), ("height", 640), ("layers", 4), ("batch_size", 1)],
                 what="one empty frame per layer")
    pos = g.node("CLIPTextEncode", (c2, y0), (360, 120), [("text", "")], what="the description")
    neg = g.node("CLIPTextEncode", (c2, y0 + 160), (360, 120), [("text", "")], what="empty negative")
    rp = g.node("ReferenceLatent", (c2, y0 + 320), (360, 50), [], what="+ the image (positive)")
    rn = g.node("ReferenceLatent", (c2, y0 + 410), (360, 50), [], what="+ the image (negative)")
    ks = g.node("KSampler", (c3, y0), (360, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 20), ("cfg", 2.5), ("sampler_name", "euler"),
                                                  ("scheduler", "simple"), ("denoise", 1.0)], what="splits it (20 steps)")
    cut = g.node("LatentCut", (c3, y0 + 340), (360, 130), [("dim", "t"), ("index", 1), ("amount", 16384)], what="drops frame 0 (the flat image)")
    tob = g.node("LatentCutToBatch", (c3, y0 + 510), (360, 100), [("dim", "t"), ("slice_size", 1)], what="layers → a batch")
    dec = g.node("VAEDecode", (c3, y0 + 650), (360, 50), [], what="latent → RGBA pixels")
    g.link(gets["IMAGE"], 0, scale, "image")
    g.link(gets["SIZE"], 0, scale, "largest_size", "INT")
    g.link(scale, 0, size_, "image")
    g.link(scale, 0, enc, "pixels")
    g.link(gets["LAYERED_VAE"], 0, enc, "vae")
    g.link(size_, 0, lat, "width", "INT")
    g.link(size_, 1, lat, "height", "INT")
    g.link(gets["LAYERS"], 0, lat, "layers", "INT")
    g.link(gets["LAYERED_CLIP"], 0, pos, "clip")
    g.link(gets["FINAL_DESCRIPTION"], 0, pos, "text", "STRING")
    g.link(gets["LAYERED_CLIP"], 0, neg, "clip")
    g.link(pos, 0, rp, "conditioning")
    g.link(enc, 0, rp, "latent")
    g.link(neg, 0, rn, "conditioning")
    g.link(enc, 0, rn, "latent")
    g.link(gets["LAYERED_MODEL"], 0, ks, "model")
    g.link(rp, 0, ks, "positive")
    g.link(rn, 0, ks, "negative")
    g.link(lat, 0, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(ks, 0, cut, "samples")
    g.link(cut, 0, tob, "samples")
    g.link(tob, 0, dec, "samples")
    g.link(gets["LAYERED_VAE"], 0, dec, "vae")
    note = flow_note(g, x, y, c3 + 360 - x, """The image is shrunk to SIZE and encoded by the **layered VAE**, which works in RGBA. **Reference Latent** attaches it to both prompts (*decompose this*). The empty latent has one extra frame per layer along *t*, like a short video whose frames are layers. After 20 steps, **Latent Cut** drops frame 0 (the flat image) and each other frame becomes a layer with alpha.""")
    members = [note, *gets.values(), scale, size_, enc, lat, pos, neg, rp, rn, ks, cut, tob, dec,
               g.set_("LAYER_IMAGES", dec, 0, (c3, y0 + 750)), g.set_("SOURCE", scale, 0, (c3 + 200, y0 + 750))]
    g.group(f"{num} Split into layers (Qwen-Image-Layered)", members, G_FLOW)
    return members


def layers_result(g, x, y, num):
    gets = [g.get("SOURCE", (x, 0)), g.get("LAYER_IMAGES", (x, 50))]
    pv = g.node("PreviewImage", (x + 270, 0), (440, 440), [], what="your image (as worked on)")
    sv = g.node("SaveImage", (x + 740, 0), (900, 760), [("filename_prefix", "layers/layer")], what="the layers, RGBA, back to front (saved)")
    g.link(gets[0], 0, pv, "images")
    g.link(gets[1], 0, sv, "images")
    members = gets + [pv, sv]
    g.group(f"{num} Result", members, G_RESULT)
    return members


def layers():
    rows = [("Your image", """**IMAGE**: the picture to take apart. A clear foreground and background work best: a person in a room, a product on a table, a poster. The example, a knight facing a dragon in front of a far citadel, is made with **1-create/cinematic**.""", 520,
             [("IMAGE", "LoadImage", 420, [("image", "layers_dragon.jpg"), ("upload", "image")], "the picture to split", None)]),
            ("Layers", """**LAYERS**: how many, the background included. **3** suits the example (land and sky, dragon, knight). More = finer pieces (and slower); ask for too many and some come back empty.

**DESCRIPTION**: one sentence about the *whole* picture, including what's partly hidden. It helps the model paint what's behind each element; it does **not** choose what goes on which layer. With the **PROMPT HELPER** on it's written for you: the helper **looks at your image**, and anything you type here is added as a hint.

**SIZE**: 640 (the model's sweet spot) or 1024 (more detail, ~2.5× slower).

**SEED**: another split of the same image. A piece of somebody left behind in the background? Change the SEED.""", 760,
             [("LAYERS", "PrimitiveInt", 90, [("value", 3)], "how many layers", None),
              ("DESCRIPTION", "PrimitiveStringMultiline", 140, [("value", "")], "the whole picture (optional with the helper)", None),
              ("SIZE", "PrimitiveInt", 90, [("value", 640)], "640 or 1024", None),
              ("SEED", "PrimitiveInt", 100, [("value", 11), ("control_after_generate", "fixed")], "another split", None)]),
            helper_row("Leave DESCRIPTION empty and it **looks at your image** and lists every element, back to front, including what's partly hidden.")]
    return house_workflow(
        rows, shot_hood(layers_loaders, helper=helper_text("layers_helper"), finish=False),
        [lambda g, x, y, n: prompt_step(g, x, y, title=f"{n} Describe the picture", image="IMAGE", canvas=False, prompt="DESCRIPTION",
                                        out="FINAL_DESCRIPTION", what_for="the description"),
         layers_step, layers_result],
        """# Layers · split one image into RGBA layers

**Qwen-Image-Layered** takes a flat picture and returns it as separate **transparent layers** (background, people, objects, text), like a Photoshop file painted from scratch. Each layer is a PNG with alpha; stacked in order, they rebuild the image.

In VFX: move or remove a foreground element without painting the background behind it (the background layer is *filled in*), give a still **parallax** (2.5D camera moves), or hand a designer editable pieces.

## Read it left to right
1. **CONTROL PANEL**: IMAGE, LAYERS, the helper.
2. **① Describe the picture** (the helper looks at it) → **② Split into layers** → **③ Result**.

About 1 minute on the RTX 3090. Layers in `output/layers/`, numbered back to front.""",
        next_note="""## Next →

- **Parallax / 2.5D**: the layers on cards in Nuke, Blender or After Effects, and move the camera.
- **Depth for the cards**: **3-passes/depth-pro**.
- **Change one layer**: **2-edit/edit**, then stack them again.
- **Make it move**: **4-video** with the recomposed image.""",
        built="""## How this was built

ComfyUI's template **Qwen-Image-Layered: Image to Layers**, unpacked into the house layout. Changed: the fp8 model (20 GB instead of 41 GB, fits the 3090); LAYERS, SIZE and SEED as controls; and the **prompt helper** writes the description from the image itself, the way the model's authors recommend (a caption of the whole picture).

**Layer order**: layer 1 is the back (filled in), the last is the front. The split is the model's own judgement; SEED gives another one.

**Try this**: LAYERS 2 (just foreground and background) vs 6; SIZE 1024; steps 50 and CFG 4 in the KSampler (the original settings: better, ~2.5× slower).""",
        license_="Apache 2.0 (Qwen-Image-Layered).")


def build():
    return [(WORKFLOWS / "3-passes/passes/Passes - depth, normals, lines, pose, masks.json", build_passes()),
            (WORKFLOWS / "3-passes/use-the-passes/Use the passes - guided images and depth fog.json", use_the_passes()),
            (WORKFLOWS / "3-passes/depth-pro/Depth Pro 2 - metric depth, position, point cloud.json", depth_pro()),
            (WORKFLOWS / "3-passes/layers/Layers (Qwen-Image-Layered).json", layers())]
