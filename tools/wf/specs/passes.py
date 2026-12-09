"""3-passes: utility passes for VFX and AI (depth, geometry/normals, lines, pose, segmentation, Marigold normals/albedo)."""
from wf import G_RESULT, G_STEP, USER, WORKFLOWS, Graph, add_teaching_notes, hf

STREET = "passes_street.jpg"
G_PASS = "#3f7f7f"


def save_png(g, pos, name, size=(440, 330), title=None, mode=0):
    return g.node("SaveImage", pos, size, [("filename_prefix", f"passes/{name}")], title=title or f"{name}.png", mode=mode)


def save_exr(g, pos, name, size=(440, 330), mode=0):
    """32-bit float, linear (data passes: no colour transform)."""
    return g.node("SaveImageAdvanced", pos, size,
                  [("filename_prefix", f"passes/{name}"), ("format", "exr"), ("format.bit_depth", "32-bit float"),
                   ("format.input_color_space", "linear")], title=f"{name}.exr (32-bit float, for Nuke)", mode=mode)


def build_passes():
    g = Graph()
    X, CX = 0, 430

    g.note((-660, -60), (600, 1180), """# Passes · depth, normals, lines, pose, masks

One image in, the **utility passes** out: the extra images VFX and AI pipelines use to understand a picture's shape, outlines, people and objects.

| Pass | Model | What it's for |
|---|---|---|
| **Depth** | Depth Anything 3 | fog, defocus, relight, 2.5D camera moves, depth-guided AI |
| **Geometry** | MoGe 3 | metric depth, surface normals, a 3D point cloud / mesh |
| **Lines** | Canny (core) | edges for line-guided AI (ControlNet), roto reference |
| **Pose** | SDPose | body, hands, face skeleton: motion transfer, pose-guided AI |
| **Segment** | SAM 3.1 | a mask of anything you name: "person", "umbrella", "car" |
| **Normals / albedo** | Marigold v2 | relighting: surface direction and colour without lighting |

## How to use it
1. **① Source image**: load your picture (a library result: right-click → swap in *Load Image (from Outputs)*).
2. **② What to segment**: type the thing SAM should cut out.
3. Press **Run**. Each pass appears in its own group and is saved to `output/passes/`.

Depth and normals are also written as **32-bit float EXR** (linear) for Nuke / Resolve / Blender.

**Marigold** is off by default (its model is 20 GB and slower): right-click its group → **Set Group Nodes to Always** to switch it on.""", title="START HERE")

    # ① Source image
    n1 = g.note((X, 0), (400, 360), """**Source image.** Any photo or render.

- Click **choose file to upload**, or drag an image onto the node.
- To use a result from another workflow: double-click the canvas → **Load Image (from Outputs)**, and connect it in place of this one.

Passes work at any size; the models resize internally and give the result back at the original size.""", title="Your image")
    load = g.node("LoadImage", (CX, 0), (520, 420), [("image", STREET), ("upload", "image")], title="SOURCE IMAGE", style=USER)
    s_img = g.set_("IMAGE", load, 0, (CX, 450))
    g.group("① Source image", [n1, load, s_img], G_STEP)

    # ② What to segment
    y = 640
    n2 = g.note((X, y), (400, 260), """**What to segment.** One word or a short phrase: *person*, *umbrella*, *car*, *the woman's coat*. SAM 3.1 finds every match.

**THRESHOLD**: lower finds more (and more false hits), higher is stricter.""", title="Segmentation prompt")
    seg = g.node("PrimitiveStringMultiline", (CX, y), (520, 120), [("value", "person")], title="SEGMENT", style=USER)
    thr = g.node("PrimitiveFloat", (CX, y + 160), (520, 80), [("value", 0.5)], title="THRESHOLD", style=USER)
    s_seg = g.set_("SEGMENT", seg, 0, (CX, y + 270))
    s_thr = g.set_("THRESHOLD", thr, 0, (CX + 260, y + 270))
    g.group("② What to segment", [n2, seg, thr, s_seg, s_thr], G_STEP)

    PX = 1100   # pass groups: two columns
    COLW = 1500

    def pass_group(col, row_y, title, note_text, build_nodes, h_note=420):
        x = PX + col * COLW
        note = g.note((x, row_y), (400, h_note), note_text, title="What it's for")
        nodes = build_nodes(x + 430, row_y)
        g.group(title, [note] + nodes, G_PASS)

    # --- Depth Anything 3
    def depth(x, y):
        gi = g.get("IMAGE", (x, y))
        load_m = g.node("LoadDA3Model", (x, y + 50), (340, 90), [("model_name", "depth_anything_3_mono_large.safetensors"), ("weight_dtype", "default")],
                        models=hf("Comfy-Org/Depth-Anything-3", "geometry_estimation/depth_anything_3_mono_large.safetensors", "geometry_estimation"))
        inf = g.node("DA3Inference", (x, y + 180), (340, 130), [("resolution", 1008), ("resize_method", "upper_bound_resize"), ("mode", "mono")],
                     title="Depth Anything 3 (resolution 1008)")
        rnd = g.node("DA3Render", (x, y + 350), (340, 110), [("output", "depth"), ("output.normalization", "v2_style"), ("output.apply_sky_clip", False)],
                     title="Render: depth (near = white)")
        png = save_png(g, (x + 380, y), "depth_da3")
        exr = save_exr(g, (x + 380, y + 380), "depth_da3")
        g.link(load_m, 0, inf, "da3_model")
        g.link(gi, 0, inf, "image")
        g.link(inf, 0, rnd, "da3_geometry")
        g.link(rnd, 0, png, "images")
        g.link(rnd, 0, exr, "images")
        return [gi, load_m, inf, rnd, png, exr]
    pass_group(0, 0, "Depth · Depth Anything 3", """**Depth**: how far each pixel is. White = near, black = far.

In VFX: **fog and atmosphere** (more haze further away), **depth of field** (ZDefocus in Nuke), **relighting** falloff, a **2.5D camera move** (project the image on its own depth).

In AI: a **depth-guided** generation keeps this exact layout while changing everything else (see **3-passes/use-the-passes**).

Depth Anything 3 is fast and sharp. This depth is *relative* (0–1 for the whole frame); for real distances use MoGe below.""", depth)

    # --- MoGe 3
    def moge(x, y):
        gi = g.get("IMAGE", (x, y))
        load_m = g.node("LoadMoGeModel", (x, y + 50), (340, 60), [("model_name", "moge_3_vitg_fp16.safetensors")],
                        models=hf("Comfy-Org/MoGe", "geometry_estimation/moge_3_vitg_fp16.safetensors", "geometry_estimation"))
        inf = g.node("MoGeInference", (x, y + 150), (340, 230),
                     [("resolution_level", 9), ("fov_x_degrees", 0.0), ("batch_size", 4), ("force_projection", True), ("apply_mask", True),
                      ("refine_steps", 3)], title="MoGe 3 (geometry)")
        normals = g.node("MoGeRender", (x, y + 420), (340, 60), [("output", "normal_opengl")], title="Render: normals (OpenGL)")
        mdepth = g.node("MoGeRender", (x, y + 520), (340, 60), [("output", "depth")], title="Render: depth")
        png = save_png(g, (x + 380, y), "normals_moge")
        exr = save_exr(g, (x + 380, y + 380), "normals_moge")
        dexr = save_exr(g, (x + 380, y + 760), "depth_moge")
        g.link(load_m, 0, inf, "moge_model")
        g.link(gi, 0, inf, "image")
        g.link(inf, 0, normals, "moge_geometry")
        g.link(inf, 0, mdepth, "moge_geometry")
        g.link(normals, 0, png, "images")
        g.link(normals, 0, exr, "images")
        g.link(mdepth, 0, dexr, "images")
        return [gi, load_m, inf, normals, mdepth, png, exr, dexr]
    pass_group(1, 0, "Geometry · MoGe 3", """**Geometry**: MoGe 3 estimates the scene in 3D.

- **Normals**: the direction each surface faces, as colour (red = x, green = y, blue = z, OpenGL convention). In Nuke/Blender: **relight** the image with new lights.
- **Depth**: a second opinion on depth, from the same 3D estimate (normalised 0–1 here, like Depth Anything's).

MoGe's real strength is **3D**: it recovers the camera's field of view and a metric point cloud you can turn into a mesh (**Convert MoGe Point Map to Mesh**, see the *MoGe: Perspective Geometry* template) for camera projection and matching CG to the plate.""", moge)

    # --- Lines + Pose
    def lines(x, y):
        gi = g.get("IMAGE", (x, y))
        canny = g.node("Canny", (x, y + 50), (340, 110), [("low_threshold", 0.2), ("high_threshold", 0.5)], title="Detect Edges (Canny)")
        png = save_png(g, (x + 380, y), "lines_canny")
        g.link(gi, 0, canny, "image")
        g.link(canny, 0, png, "images")
        return [gi, canny, png]
    pass_group(0, 1250, "Lines · Canny", """**Lines**: the outlines of everything, as white lines on black.

In AI: **line-guided** generation (ControlNet / IC-LoRA "canny") keeps the drawing and repaints everything else: restyle a shot, turn a sketch into a render.

In VFX: a quick reference for roto and for matching edges.

**low / high threshold**: lower = more, finer lines; higher = only strong edges.""", lines, h_note=360)

    def pose(x, y):
        gi = g.get("IMAGE", (x, y))
        ckpt = g.node("CheckpointLoaderSimple", (x, y + 50), (340, 100), [("ckpt_name", "sdpose_wholebody_fp16.safetensors")],
                      models=hf("Comfy-Org/SDPose", "checkpoints/sdpose_wholebody_fp16.safetensors", "checkpoints"))
        resize = g.node("ResizeImageMaskNode", (x, y + 190), (340, 130), [("resize_type", "scale longer dimension"), ("resize_type.longer_size", 1024),
                                                                          ("scale_method", "area")], title="Resize (long side 1024)")
        det_m = g.node("UNETLoader", (x, y + 800), (340, 90), [("unet_name", "rt_detr_v4-x-hgnet_fp16.safetensors"), ("weight_dtype", "default")],
                       title="Person detector (RT-DETR v4)",
                       models=hf("Comfy-Org/SDPose", "diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors", "diffusion_models"))
        det = g.node("RTDETR_detect", (x, y + 940), (340, 130), [("threshold", 0.4), ("class_name", "person"), ("max_detections", 10)],
                     title="Find people (boxes)")
        ext = g.node("SDPoseKeypointExtractor", (x, y + 360), (340, 100), [("batch_size", 16)])
        draw = g.node("SDPoseDrawKeypoints", (x, y + 500), (340, 250),
                      [("draw_body", True), ("draw_hands", True), ("draw_face", True), ("draw_feet", True), ("stick_width", 4),
                       ("face_point_size", 2), ("score_threshold", 0.5), ("draw_head", True)])
        png = save_png(g, (x + 380, y), "pose_sdpose")
        g.link(gi, 0, resize, "input")
        g.link(ckpt, 0, ext, "model")
        g.link(ckpt, 2, ext, "vae")
        g.link(resize, 0, ext, "image")
        g.link(det_m, 0, det, "model")
        g.link(resize, 0, det, "image")
        g.link(det, 0, ext, "bboxes")
        g.link(ext, 0, draw, "keypoints")
        g.link(draw, 0, png, "images")
        return [gi, ckpt, resize, det_m, det, ext, draw, png]
    pass_group(1, 1250, "Pose · SDPose", """**Pose**: a stick-figure skeleton of every person: body, hands, face and feet (*whole-body*). A detector (RT-DETR) first finds each person, then SDPose reads their pose.

In AI: **pose-guided** generation and **motion transfer**: drive a new character with this pose (Wan Animate, MiniMax H3 ControlNet, LTX IC-LoRA), frame by frame for video.

In VFX: a reference for body tracking and roto.""", pose, h_note=360)

    # --- Segment (SAM 3.1)
    def segment(x, y):
        gi = g.get("IMAGE", (x, y))
        gs = g.get("SEGMENT", (x, y + 50))
        gt = g.get("THRESHOLD", (x, y + 100))
        ckpt = g.node("CheckpointLoaderSimple", (x, y + 150), (340, 100), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")],
                      models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
        txt = g.node("CLIPTextEncode", (x, y + 290), (340, 100), [("text", "")], title="What to find")
        det = g.node("SAM3_Detect", (x, y + 430), (340, 160), [("threshold", 0.5), ("refine_iterations", 2), ("individual_masks", False)])
        as_img = g.node("MaskToImage", (x, y + 630), (340, 50), [])
        cut = g.node("JoinImageWithAlpha", (x, y + 720), (340, 70), [], title="Cut-out (alpha = mask)")
        png = save_png(g, (x + 380, y), "mask_sam3")
        cut_png = save_png(g, (x + 380, y + 380), "cutout_sam3", title="cutout_sam3.png (RGBA)")
        g.link(ckpt, 1, txt, "clip")
        g.link(gs, 0, txt, "text", "STRING")
        g.link(ckpt, 0, det, "model")
        g.link(gi, 0, det, "image")
        g.link(txt, 0, det, "conditioning")
        g.link(gt, 0, det, "threshold", "FLOAT")
        g.link(det, 0, as_img, "mask")
        g.link(as_img, 0, png, "images")
        g.link(gi, 0, cut, "image")
        g.link(det, 0, cut, "alpha")
        g.link(cut, 0, cut_png, "images")
        return [gi, gs, gt, ckpt, txt, det, as_img, cut, png, cut_png]
    pass_group(0, 2600, "Segment · SAM 3.1", """**Segment**: a mask of whatever you typed in **SEGMENT**, plus a cut-out with that mask as alpha.

In VFX: a fast **garbage matte / roto start** (refine edges later in **6-mattes**), isolating an element to grade or replace.

In AI: tells an edit or inpaint exactly **where** to work (see **2-edit/edit**, Masked mode).

SAM 3.1 understands words: *person*, *umbrella*, *traffic light*, *the red car*.""", segment, h_note=400)

    # --- Marigold v2 (muted by default)
    def marigold(x, y):
        nodes = []
        unet = g.node("UNETLoader", (x, y + 50), (340, 90), [("unet_name", "qwen_image_edit_2509_int8_convrot.safetensors"), ("weight_dtype", "default")],
                      title="Base model (Qwen Edit 2509)", mode=2,
                      models=hf("Comfy-Org/marigold-v2-0", "diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors", "diffusion_models"))
        gi = g.get("IMAGE", (x, y))
        nodes += [gi, unet]
        for k, kind in enumerate(("normals", "albedo")):
            yy = y + 180 + k * 700
            lora_file = {"normals": "marigold_v2_normals.safetensors", "albedo": "marigold_v2_albedo.safetensors"}[kind]
            lora = g.node("LoraLoaderModelOnly", (x, yy), (340, 90), [("lora_name", lora_file), ("strength_model", 1.0)], title=f"Marigold {kind} LoRA",
                          mode=2, models=hf("Comfy-Org/marigold-v2-0", f"loras/{lora_file}", "loras"))
            shift = g.node("ModelSamplingAuraFlow", (x, yy + 130), (340, 80), [("shift", 1.73), ("sampling", "img_to_img_velocity")], mode=2)
            cond = g.node("ConditioningLoader", (x, yy + 250), (340, 60), [("conditioning_name", f"marigold_v2_{kind}_conditioning.safetensors")], mode=2,
                          models=hf("Comfy-Org/marigold-v2-0", f"embeddings/marigold_v2_{kind}_conditioning.safetensors", "embeddings"))
            vae = g.node("VAELoader", (x, yy + 350), (340, 60), [("vae_name", f"marigold_v2_{kind}_vae.safetensors")], mode=2,
                         models=hf("Comfy-Org/marigold-v2-0", f"vae/marigold_v2_{kind}_vae.safetensors", "vae"))
            enc = g.node("VAEEncode", (x, yy + 450), (340, 50), [], mode=2)
            guider = g.node("BasicGuider", (x + 380, yy), (300, 60), [], mode=2)
            noise = g.node("DisableNoise", (x + 380, yy + 100), (300, 40), [], mode=2)
            sampler = g.node("KSamplerSelect", (x + 380, yy + 180), (300, 60), [("sampler_name", "euler")], mode=2)
            sigmas = g.node("ManualSigmas", (x + 380, yy + 280), (300, 80), [("sigmas", "0.5, 0")], title="One step (sigma 0.5 → 0)", mode=2)
            sca = g.node("SamplerCustomAdvanced", (x + 380, yy + 400), (300, 120), [], mode=2)
            dec = g.node("VAEDecode", (x + 720, yy), (300, 50), [], mode=2)
            post = g.node("MarigoldV2PostProcess", (x + 720, yy + 90), (300, 60), [("prediction", kind)], mode=2)
            png = save_png(g, (x + 720, yy + 190), f"{kind}_marigold", size=(400, 300), mode=2)
            if kind == "normals":
                out = save_exr(g, (x + 1140, yy + 190), "normals_marigold", size=(360, 300), mode=2)
            g.link(unet, 0, lora, "model")
            g.link(lora, 0, shift, "model")
            g.link(shift, 0, guider, "model")
            g.link(cond, 0, guider, "conditioning")
            g.link(gi, 0, enc, "pixels")
            g.link(vae, 0, enc, "vae")
            g.link(noise, 0, sca, "noise")
            g.link(guider, 0, sca, "guider")
            g.link(sampler, 0, sca, "sampler")
            g.link(sigmas, 0, sca, "sigmas")
            g.link(enc, 0, sca, "latent_image")
            g.link(sca, 0, dec, "samples")
            g.link(vae, 0, dec, "vae")
            g.link(dec, 0, post, "image")
            g.link(post, 0, png, "images")
            nodes += [lora, shift, cond, vae, enc, guider, noise, sampler, sigmas, sca, dec, post, png]
            if kind == "normals":
                g.link(post, 0, out, "images")
                nodes.append(out)
        return nodes
    pass_group(1, 2600, "Normals & albedo · Marigold v2 (off: right-click → Set Group Nodes to Always)", """**Marigold v2** (off by default: 20 GB model, ~13 s): right-click this group's title → **Set Group Nodes to Always** to switch it on.

- **Normals**: like MoGe's, often finer on small surface detail.
- **Albedo**: the surface colour *without* light and shadow. In VFX: **relighting** (albedo × new lighting) and texture extraction.

Built on the Qwen Image Edit 2509 model with Marigold's LoRAs: one sampling step from the image itself (no random noise), which is why it's deterministic.""", marigold, h_note=500)

    spec = {
        "license": "Apache 2.0 (Depth Anything 3, Marigold v2), MIT (MoGe 3, SDPose), SAM License (SAM 3.1).",
        "built_note": """## How this was built

Each pass group is one of ComfyUI's **Image Tools** templates, unpacked from its subgraph and given a shared input:

- **Depth Anything 3** (*Depth Estimation: Depth Anything 3*): LoadDA3Model → DA3Inference (resolution raised 504 → 1008 for sharper edges) → DA3Render (*v2_style* normalisation).
- **MoGe 3** (*Geometry Estimation: MoGe 3*): LoadMoGeModel → MoGeInference → two MoGeRender nodes (normals, depth).
- **Canny**: a core node, no model.
- **SDPose** (*Pose Detection: SDPose Multi-Person*): RT-DETR finds the people (boxes), the SDPose checkpoint (MODEL + VAE) reads each one's keypoints → draw.
- **SAM 3.1** (*Image Segmentation: SAM3*): the checkpoint gives MODEL and CLIP; your word is encoded with that CLIP → SAM3 Detect → mask.
- **Marigold v2** (*Surface Normal / Albedo Estimation*): Qwen Edit 2509 + LoRA, conditioning from a file, DisableNoise + ManualSigmas = one deterministic step.

The source image reaches every group through one named link (**IMAGE**).

**Try this**: DA3 resolution 1008 → 504 (faster, softer); SEGMENT *umbrella*; MoGe render *depth_colored*.""",
        "next_note": """## Next →

- **Use the passes**: restyle the same composition from depth / lines / pose: **3-passes/use-the-passes**.
- **Refine the SAM mask** into a hair-accurate matte: **6-mattes**.
- **Change what's in the mask**: **2-edit/edit** (Masked mode).
- EXR files: `output/passes/*.exr`, 32-bit float, linear.""",
    }
    add_teaching_notes(g, spec, hood_y=3800, right_x=PX + 2 * COLW + 40)
    return g


def build():
    return [(WORKFLOWS / "3-passes/passes/Passes - depth, normals, lines, pose, masks.json", build_passes())]
