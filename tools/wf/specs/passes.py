"""3-passes: utility passes for VFX and AI (depth, geometry/normals, lines, pose, segmentation, Marigold normals/albedo)."""
from wf import G_HOOD, G_RESULT, G_STEP, USER, WORKFLOWS, Graph, add_teaching_notes, hf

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


def use_the_passes():
    g = Graph()
    X, CX = 0, 430
    g.note((-660, -60), (600, 1150), """# Use the passes

What passes are **for**, in two demos:

**1 · Re-imagine a shot with a guide (AI).** A *ControlNet* makes the image model follow a guide image while it draws from your prompt. Pick the guide:
- **Depth**: keeps the 3D layout: where things are and how far away.
- **Lines**: keeps every outline: the closest match to the original drawing.
- **Pose**: keeps only the people's poses; everything else is new.

**2 · Depth fog (VFX, no AI).** Fog that thickens with distance, made from the depth pass with plain compositing nodes: the same thing Nuke does with a depth channel.

## How to use it
1. **① Source image**: any picture with a clear composition.
2. **② Guide and prompt**: pick GUIDE, write what the *new* image should be, set STRENGTH.
3. **③ Fog**: FOG AMOUNT and colour.
4. **Run**. Saved to `output/use-the-passes/`.""", title="START HERE")

    n1 = g.note((X, 0), (400, 360), """**Source image.** Its composition is what gets kept. The default is the street photo from **3-passes/passes**.

Use your own: **choose file to upload**, or swap in **Load Image (from Outputs)**.""", title="Your image")
    load = g.node("LoadImage", (CX, 0), (520, 400), [("image", STREET), ("upload", "image")], title="SOURCE IMAGE", style=USER)
    s_img = g.set_("IMAGE", load, 0, (CX, 430))
    g.group("① Source image", [n1, load, s_img], G_STEP)

    y = 580
    n2 = g.note((X, y), (400, 560), """**GUIDE**: which pass steers the new image (see START HERE).

**PROMPT**: describe the *new* image. Keep the same subjects in roughly the same places; change style, time of day, world, materials.

**STRENGTH**: how strictly the guide is followed. **0.8** is a good start; 1.0 = very strict; 0.5 = loose. Pose usually wants 1.0.""",
               title="Guide and prompt")
    guide = g.node("CustomCombo", (CX, y), (520, 150), [("choice", "Depth"), ("index", 0), ("option1", "Depth"), ("option2", "Lines"),
                                                         ("option3", "Pose"), ("option4", "")], title="GUIDE", style=USER)
    prompt = g.node("PrimitiveStringMultiline", (CX, y + 190), (520, 200),
                    [("value", "A rainy crossing in a neon-lit cyberpunk city at night, pink and cyan signs reflecting on the wet street, "
                               "a young woman in the foreground holding a glowing transparent umbrella, crowds walking away, cinematic, photorealistic.")],
                    title="PROMPT", style=USER)
    strength = g.node("PrimitiveFloat", (CX, y + 430), (520, 80), [("value", 0.8)], title="STRENGTH", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 550), (520, 90), [("value", 7), ("control_after_generate", "randomize")], title="SEED", style=USER)
    s_g = g.set_("GUIDE", guide, 1, (CX, y + 680))
    s_p = g.set_("PROMPT", prompt, 0, (CX + 260, y + 680))
    s_s = g.set_("STRENGTH", strength, 0, (CX, y + 730))
    s_seed = g.set_("SEED", seed, 0, (CX + 260, y + 730))
    g.group("② Guide and prompt", [n2, guide, prompt, strength, seed, s_g, s_p, s_s, s_seed], G_STEP)

    y = 1460
    n3 = g.note((X, y), (400, 280), """**FOG AMOUNT**: 0 = none, 1 = the far distance fully fogged.

**FOG COLOUR**: click the swatch. Pale blue-grey reads as haze; warm orange as dust; dark blue as night mist.""", title="Depth fog")
    amount = g.node("PrimitiveFloat", (CX, y), (520, 80), [("value", 0.7)], title="FOG AMOUNT", style=USER)
    colour = g.node("PrimitiveInt", (CX, y + 120), (520, 90), [("value", 0xB8C4D0), ("control_after_generate", "fixed")], title="FOG COLOUR", style=USER)
    s_a = g.set_("FOG_AMOUNT", amount, 0, (CX, y + 250))
    s_c = g.set_("FOG_COLOUR", colour, 0, (CX + 260, y + 250))
    g.group("③ Depth fog", [n3, amount, colour, s_a, s_c], G_STEP)

    # ---- guides (lazy: only the chosen one is computed, except depth which the fog also uses)
    HY = 2550
    gi = g.get("IMAGE", (0, HY))
    da3m = g.node("LoadDA3Model", (0, HY + 50), (340, 90), [("model_name", "depth_anything_3_mono_large.safetensors"), ("weight_dtype", "default")],
                  models=hf("Comfy-Org/Depth-Anything-3", "geometry_estimation/depth_anything_3_mono_large.safetensors", "geometry_estimation"))
    da3 = g.node("DA3Inference", (0, HY + 180), (340, 130), [("resolution", 1008), ("resize_method", "upper_bound_resize"), ("mode", "mono")])
    depth = g.node("DA3Render", (0, HY + 350), (340, 110), [("output", "depth"), ("output.normalization", "v2_style"), ("output.apply_sky_clip", False)],
                   title="Depth guide")
    canny = g.node("Canny", (380, HY + 50), (340, 110), [("low_threshold", 0.15), ("high_threshold", 0.4)], title="Lines guide")
    ckpt = g.node("CheckpointLoaderSimple", (380, HY + 200), (340, 100), [("ckpt_name", "sdpose_wholebody_fp16.safetensors")],
                  models=hf("Comfy-Org/SDPose", "checkpoints/sdpose_wholebody_fp16.safetensors", "checkpoints"))
    resize = g.node("ResizeImageMaskNode", (380, HY + 340), (340, 130), [("resize_type", "scale longer dimension"), ("resize_type.longer_size", 1024),
                                                                          ("scale_method", "area")])
    det_m = g.node("UNETLoader", (760, HY + 50), (340, 90), [("unet_name", "rt_detr_v4-x-hgnet_fp16.safetensors"), ("weight_dtype", "default")],
                   models=hf("Comfy-Org/SDPose", "diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors", "diffusion_models"))
    det = g.node("RTDETR_detect", (760, HY + 180), (340, 130), [("threshold", 0.4), ("class_name", "person"), ("max_detections", 10)])
    ext = g.node("SDPoseKeypointExtractor", (760, HY + 350), (340, 100), [("batch_size", 16)])
    draw = g.node("SDPoseDrawKeypoints", (760, HY + 490), (340, 250),
                  [("draw_body", True), ("draw_hands", True), ("draw_face", True), ("draw_feet", True), ("stick_width", 4),
                   ("face_point_size", 2), ("score_threshold", 0.5), ("draw_head", True)], title="Pose guide")
    gg = g.get("GUIDE", (1140, HY))
    m_sockets = [{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"}, {"name": "values.b", "type": "FLOAT,INT,BOOLEAN", "label": "b"}]
    is_depth = g.node("ComfyMathExpression", (1140, HY + 50), (320, 110), [("expression", "a == 0")], title="GUIDE is Depth?", sockets=m_sockets)
    is_lines = g.node("ComfyMathExpression", (1140, HY + 200), (320, 110), [("expression", "a == 1")], title="GUIDE is Lines?", sockets=m_sockets)
    sw_lp = g.node("ComfySwitchNode", (1140, HY + 350), (320, 100), [("switch", False)], title="Lines? lines : pose")
    sw_d = g.node("ComfySwitchNode", (1140, HY + 490), (320, 100), [("switch", False)], title="Depth? depth : (lines or pose)")
    fit = g.node("ImageScaleToTotalPixels", (1140, HY + 630), (320, 160), [("upscale_method", "lanczos"), ("megapixels", 1.0), ("resolution_steps", 16)],
                 title="Guide → 1 MP")
    g.link(da3m, 0, da3, "da3_model")
    g.link(gi, 0, da3, "image")
    g.link(da3, 0, depth, "da3_geometry")
    g.link(gi, 0, canny, "image")
    g.link(gi, 0, resize, "input")
    g.link(det_m, 0, det, "model")
    g.link(resize, 0, det, "image")
    g.link(ckpt, 0, ext, "model")
    g.link(ckpt, 2, ext, "vae")
    g.link(resize, 0, ext, "image")
    g.link(det, 0, ext, "bboxes")
    g.link(ext, 0, draw, "keypoints")
    g.link(gg, 0, is_depth, "values.a")
    g.link(gg, 0, is_lines, "values.a")
    g.link(draw, 0, sw_lp, "on_false")
    g.link(canny, 0, sw_lp, "on_true")
    g.link(is_lines, 2, sw_lp, "switch", "BOOLEAN")
    g.link(sw_lp, 0, sw_d, "on_false")
    g.link(depth, 0, sw_d, "on_true")
    g.link(is_depth, 2, sw_d, "switch", "BOOLEAN")
    g.link(sw_d, 0, fit, "image")
    s_guide = g.set_("GUIDE_IMAGE", fit, 0, (1140, HY + 830))
    s_depth = g.set_("DEPTH", depth, 0, (0, HY + 500))
    g.group("Guides: depth, lines, pose (only the chosen one runs)",
            [gi, da3m, da3, depth, canny, ckpt, resize, det_m, det, ext, draw, gg, is_depth, is_lines, sw_lp, sw_d, fit, s_guide, s_depth], G_HOOD)

    # ---- Z-Image-Turbo + Fun Union ControlNet
    MX = 1560
    unet = g.node("UNETLoader", (MX, HY), (400, 90), [("unet_name", "z_image_turbo_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf("Comfy-Org/z_image_turbo", "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors", "diffusion_models"))
    patch = g.node("ModelPatchLoader", (MX, HY + 130), (400, 60), [("name", "Z-Image-Turbo-Fun-Controlnet-Union.safetensors")], title="ControlNet (Fun Union)",
                   models=[{"name": "Z-Image-Turbo-Fun-Controlnet-Union.safetensors", "directory": "model_patches",
                            "url": "https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union/resolve/main/Z-Image-Turbo-Fun-Controlnet-Union.safetensors"}])
    clip = g.node("CLIPLoader", (MX, HY + 230), (400, 110), [("clip_name", "qwen_3_4b_fp8_mixed.safetensors"), ("type", "lumina2"), ("device", "default")],
                  models=hf("Comfy-Org/z_image_turbo", "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (MX, HY + 380), (400, 60), [("vae_name", "ae.safetensors")], models=hf("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", "vae"))
    gguide, gp, gst, gsd = (g.get(n, (MX + 440, HY + i * 50)) for i, n in enumerate(("GUIDE_IMAGE", "PROMPT", "STRENGTH", "SEED")))
    ctrl = g.node("QwenImageDiffsynthControlnet", (MX + 700, HY), (360, 160), [("strength", 0.8)], title="Apply the guide to the model")
    shift = g.node("ModelSamplingAuraFlow", (MX + 700, HY + 200), (360, 80), [("shift", 3.0), ("sampling", "flow")])
    enc = g.node("CLIPTextEncode", (MX + 700, HY + 320), (360, 100), [("text", "")], title="Encode prompt")
    zero = g.node("ConditioningZeroOut", (MX + 700, HY + 460), (360, 50), [])
    size = g.node("GetImageSize", (MX + 700, HY + 550), (360, 90), [], title="Guide size")
    latent = g.node("EmptySD3LatentImage", (MX + 700, HY + 680), (360, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)])
    ks = g.node("KSampler", (MX + 1100, HY), (360, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 8), ("cfg", 1.0),
                                                           ("sampler_name", "res_multistep"), ("scheduler", "simple"), ("denoise", 1.0)], title="Sample · 8 steps")
    dec = g.node("VAEDecode", (MX + 1100, HY + 340), (360, 50), [])
    g.link(unet, 0, ctrl, "model")
    g.link(patch, 0, ctrl, "model_patch")
    g.link(vae, 0, ctrl, "vae")
    g.link(gguide, 0, ctrl, "image")
    g.link(gst, 0, ctrl, "strength", "FLOAT")
    g.link(ctrl, 0, shift, "model")
    g.link(clip, 0, enc, "clip")
    g.link(gp, 0, enc, "text", "STRING")
    g.link(enc, 0, zero, "conditioning")
    g.link(gguide, 0, size, "image")
    g.link(size, 0, latent, "width", "INT")
    g.link(size, 1, latent, "height", "INT")
    g.link(shift, 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(zero, 0, ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(gsd, 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    s_new = g.set_("NEW_IMAGE", dec, 0, (MX + 1100, HY + 430))
    g.group("Model · Z-Image-Turbo + Fun Union ControlNet", [unet, patch, clip, vae, gguide, gp, gst, gsd, ctrl, shift, enc, zero, size, latent, ks, dec, s_new], G_HOOD)

    # ---- depth fog: plain compositing
    FX = 3100
    fi, fd, fa, fc = (g.get(n, (FX, HY + i * 50)) for i, n in enumerate(("IMAGE", "DEPTH", "FOG_AMOUNT", "FOG_COLOUR")))
    to_mask = g.node("ImageToMask", (FX + 260, HY), (320, 80), [("channel", "red")], title="Depth → mask (near = white)")
    inv = g.node("InvertMask", (FX + 260, HY + 120), (320, 50), [], title="Invert (far = white)")
    isz = g.node("GetImageSize", (FX + 260, HY + 210), (320, 90), [])
    solid = g.node("SolidMask", (FX + 260, HY + 340), (320, 130), [("value", 0.7), ("width", 512), ("height", 512)], title="FOG AMOUNT everywhere")
    mul = g.node("MaskComposite", (FX + 260, HY + 510), (320, 160), [("x", 0), ("y", 0), ("operation", "multiply")], title="far × amount")
    fog = g.node("EmptyImage", (FX + 620, HY), (320, 160), [("width", 512), ("height", 512), ("batch_size", 1), ("color", 0xB8C4D0)], title="Fog colour plate")
    comp = g.node("ImageCompositeMasked", (FX + 620, HY + 200), (320, 160), [("x", 0), ("y", 0), ("resize_source", False)], title="Fog over the image")
    g.link(fd, 0, to_mask, "image")
    g.link(to_mask, 0, inv, "mask")
    g.link(fi, 0, isz, "image")
    g.link(fa, 0, solid, "value", "FLOAT")
    g.link(isz, 0, solid, "width", "INT")
    g.link(isz, 1, solid, "height", "INT")
    g.link(inv, 0, mul, "destination")
    g.link(solid, 0, mul, "source")
    g.link(isz, 0, fog, "width", "INT")
    g.link(isz, 1, fog, "height", "INT")
    g.link(fc, 0, fog, "color", "INT")
    g.link(fi, 0, comp, "destination")
    g.link(fog, 0, comp, "source")
    g.link(mul, 0, comp, "mask")
    s_fog = g.set_("FOGGED", comp, 0, (FX + 620, HY + 400))
    g.group("Depth fog (compositing, no AI)", [fi, fd, fa, fc, to_mask, inv, isz, solid, mul, fog, comp, s_fog], G_HOOD)

    # ---- results
    RX = 1460
    r_new, r_src, r_new2, r_guide, r_fog = (g.get(n, (RX, yy)) for n, yy in
                                            (("NEW_IMAGE", 0), ("IMAGE", 760), ("NEW_IMAGE", 810), ("GUIDE_IMAGE", 1440), ("FOGGED", 1440 + 480)))
    save = g.node("SaveImage", (RX + 260, 0), (900, 700), [("filename_prefix", "use-the-passes/guided")], title="NEW IMAGE (saved)")
    cmp_ = g.node("ImageCompare", (RX + 260, 760), (900, 620), [], title="Source / new image (drag)")
    pv = g.node("PreviewImage", (RX + 260, 1440), (440, 440), [], title="The guide it followed")
    fsave = g.node("SaveImage", (RX + 720, 1440), (440, 440), [("filename_prefix", "use-the-passes/fog")], title="Depth fog (saved)")
    g.link(r_new, 0, save, "images")
    g.link(r_src, 0, cmp_, "image_a")
    g.link(r_new2, 0, cmp_, "image_b")
    g.link(r_guide, 0, pv, "images")
    g.link(r_fog, 0, fsave, "images")
    g.group("④ Results", [r_new, r_src, r_new2, r_guide, r_fog, save, cmp_, pv, fsave], G_RESULT)

    g.note((-660, HY - 60), (600, 520), """## Under the hood

- **Guides**: the three passes from *3-passes/passes*. Two math nodes turn the GUIDE dropdown into yes/no answers and two **lazy switches** pass only the chosen guide on, so the others don't run. The guide is scaled to 1 megapixel, which also sets the new image's size.
- **Model**: Z-Image-Turbo with the **Fun Union ControlNet**, a *model patch* that makes it follow a guide image (depth, lines, pose, and more) at STRENGTH.
- **Depth fog**: depth → mask, inverted so far = white, multiplied by FOG AMOUNT, then a flat fog colour is composited through it.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Apache 2.0 (Z-Image-Turbo, Fun Union ControlNet, Depth Anything 3), MIT (SDPose).",
        "built_note": """## How this was built

The model part is ComfyUI's template **Z-Image-Turbo Fun Union ControlNet**, unpacked:

- **ModelPatchLoader** loads the ControlNet; **QwenImageDiffsynthControlnet** applies it to the model together with the guide image and STRENGTH. (The template uses the bf16 model; the int8 one here works the same and is half the size.)
- **GetImageSize → EmptySD3LatentImage**: the new image takes the guide's size.
- The rest is the normal Z-Image pipeline (8 steps, cfg 1).

The guides are the groups from **3-passes/passes**; the fog uses only core compositing nodes (Tutorial 06's toolkit).

**Try this**: GUIDE *Lines* + PROMPT *a watercolor painting of …*; STRENGTH 0.5 vs 1.0; GUIDE *Pose* with a completely different scene; FOG COLOUR warm orange.""",
        "next_note": """## Next →

- **Make it move**: **4-video** (image to video, with depth/pose control).
- **More passes**: **3-passes/passes**.
- **Edit details** of the new image: **2-edit/edit**.

Results: `output/use-the-passes/`.""",
    }, hood_y=HY, right_x=RX + 1200)
    return g


def depth_pro():
    g = Graph()
    CX = 430
    g.note((-660, -60), (600, 1250), """# Depth Pro 2 · metric depth for compositing

Apple's **Depth Pro 2** gives depth in **metres**, not just near/far, with the sharpest edges of any depth model in the library (hair, umbrella spokes, fingers), and it stays steady through a video.

What you get, for a still or every frame of a clip:

- **Z depth EXR** (32-bit float, metres, channel *Z*): for ZDefocus, fog, depth mattes in Nuke / Fusion / Resolve.
- **Position pass EXR** (X, Y, Z in metres, camera space): relight, project, place 3D things.
- **Sky mask** PNGs: a ready-made holdout.
- **Point cloud** (PLY, coloured) of the first frame: open it in Blender, Houdini or MeshLab.
- **Preview** PNGs: colour (*turbo*) and grey (white = near).

## How to use it
1. **① Source**: an image, or flip **IS VIDEO** and load a clip.
2. **② Lens**: the focal length if you know it, else 0.
3. **Run**. Files in `output/depthpro/`. A still takes ~3 s (~10 s the first time); 5 s of video ~45 s, most of it writing two EXRs per frame (model H, RTX 3090).""", title="START HERE")
    n1 = g.note((0, 0), (400, 420), """**IMAGE** (default) or, with **IS VIDEO** on, **VIDEO**.

Any photo or render; for video, results from **4-video**, **6-mattes** or your own footage. The depth keeps the source's size.""", title="Your source")
    img = g.node("LoadImage", (CX, 0), (480, 400), [("image", STREET), ("upload", "image")], title="IMAGE", style=USER)
    vid = g.node("LoadVideo", (CX + 520, 0), (480, 400), [("file", "depth_clip.mp4"), ("upload", "image")], title="VIDEO", style=USER)
    is_v = g.node("PrimitiveBoolean", (CX, 440), (480, 70), [("value", False)], title="IS VIDEO", style=USER)
    sets = [g.set_("IMAGE", img, 0, (CX, 550)), g.set_("VIDEO", vid, 0, (CX + 520, 440)), g.set_("IS_VIDEO", is_v, 0, (CX + 260, 550))]
    g.group("① Source", [n1, img, vid, is_v] + sets, G_STEP)

    y = 720
    n2 = g.note((0, y), (400, 560), """**FOCAL LENGTH**: the lens, as a **35 mm-equivalent** (phones store it in EXIF as *FocalLengthIn35mmFilm*; a 50 mm on full frame is 50). **0** = let the model estimate it. Depth in metres scales with it, so a known lens gives true distances.

**FAR LIMIT**: sky and anything past this many metres (**1000**). In the Z EXR, sky is written as this value (infinity breaks some comp maths); the position pass and point cloud drop points beyond it (very far pixels can come out at absurd distances). 0 = no limit.

**DEPTH MODEL** (a node, not a value): **H** is the sharpest and the default; **S** is ~20× smaller for quick tests. *precision* stays **bf16** (the L model breaks in fp16).""", title="Lens and model")
    focal = g.node("PrimitiveFloat", (CX, y), (480, 80), [("value", 0.0)], title="FOCAL LENGTH (mm, 0 = estimate)", style=USER)
    sky = g.node("PrimitiveFloat", (CX, y + 120), (480, 80), [("value", 1000.0)], title="FAR LIMIT (m)", style=USER)
    model = g.node("DepthPro2Loader", (CX, y + 240), (480, 130), [("model", "depthpro2-h"), ("precision", "bf16"), ("device", "auto")],
                   title="DEPTH MODEL", style=USER)
    sets2 = [g.set_("FOCAL_MM", focal, 0, (CX, y + 410)), g.set_("SKY_M", sky, 0, (CX + 260, y + 410)), g.set_("DP_MODEL", model, 0, (CX, y + 460))]
    g.group("② Lens", [n2, focal, sky, model] + sets2, G_STEP)

    HY = 1440
    gi, gv, giv, gm, gfm = (g.get(n, (0, HY + i * 50)) for i, n in enumerate(("IMAGE", "VIDEO", "IS_VIDEO", "DP_MODEL", "FOCAL_MM")))
    comps = g.node("GetVideoComponents", (260, HY), (340, 140), [], title="Video → frames")
    pick = g.node("ComfySwitchNode", (260, HY + 180), (340, 100), [("switch", False)], title="IS VIDEO? frames : image")
    dp = g.node("DepthPro2Video", (260, HY + 320), (340, 260), [("window", 16), ("overlap", 4), ("estimate_focal_length", True), ("mode", "buffered"),
                                                               ("focal_length_mm", 0.0), ("max_size", 0)], title="Depth Pro 2 (frames together)")
    g.link(gv, 0, comps, "video")
    g.link(gi, 0, pick, "on_false")
    g.link(comps, 0, pick, "on_true")
    g.link(giv, 0, pick, "switch", "BOOLEAN")
    g.link(gm, 0, dp, "model")
    g.link(pick, 0, dp, "images")
    g.link(gfm, 0, dp, "focal_length_mm", "FLOAT")
    dsets = [g.set_("FRAMES", pick, 0, (260, HY + 620)), g.set_("DEPTH_GREY", dp, 0, (520, HY + 620)), g.set_("DEPTH_M", dp, 1, (260, HY + 670)),
             g.set_("FOCAL_PX", dp, 2, (520, HY + 670)), g.set_("SKY", dp, 3, (260, HY + 720))]
    g.group("Depth · Depth Pro 2", [gi, gv, giv, gm, gfm, comps, pick, dp] + dsets, G_HOOD)

    x = 860
    gd, gfp, gsk, gfr, gsm = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("DEPTH_M", "FOCAL_PX", "SKY_M", "FRAMES", "SKY")))
    zexr = g.node("DepthPro2SaveFloat", (x + 260, HY), (380, 170), [("filename_prefix", "depthpro/z/depth"), ("format", "exr"), ("sky_value", 1000.0)],
                  title="Z depth EXR (metres)")
    pos = g.node("DepthPro2PositionPass", (x + 260, HY + 210), (380, 170), [("max_depth", 0.0), ("cx_offset", 0.0), ("cy_offset", 0.0)], title="Position pass (X, Y, Z)")
    pexr = g.node("SaveImageAdvanced", (x + 260, HY + 420), (380, 300), [("filename_prefix", "depthpro/position/P"), ("format", "exr"),
                  ("format.bit_depth", "32-bit float"), ("format.input_color_space", "linear")], title="Position EXR (32-bit, metres)")
    color = g.node("DepthPro2Colorize", (x + 260, HY + 760), (380, 90), [("colormap", "turbo")], title="Colour preview")
    skyimg = g.node("MaskToImage", (x + 260, HY + 890), (380, 50), [], title="Sky mask as image")
    g.link(gd, 0, zexr, "depth")
    g.link(gfp, 0, zexr, "focal_length_px", "FLOAT")
    g.link(gsk, 0, zexr, "sky_value", "FLOAT")
    g.link(gd, 0, pos, "depth")
    g.link(gfp, 0, pos, "focal_length_px", "FLOAT")
    g.link(gsk, 0, pos, "max_depth", "FLOAT")
    g.link(pos, 0, pexr, "images")
    g.link(gd, 0, color, "depth")
    g.link(gsm, 0, skyimg, "mask")

    x2 = x + 680
    f_pos = g.node("ImageFromBatch", (x2, HY), (340, 100), [("batch_index", 0), ("length", 1)], title="First frame: position")
    v_img = g.node("MaskToImage", (x2, HY + 140), (340, 50), [], title="valid → image")
    f_val = g.node("ImageFromBatch", (x2, HY + 230), (340, 100), [("batch_index", 0), ("length", 1)], title="First frame: valid")
    v_msk = g.node("ImageToMask", (x2, HY + 370), (340, 80), [("channel", "red")], title="→ mask")
    f_rgb = g.node("ImageFromBatch", (x2, HY + 490), (340, 100), [("batch_index", 0), ("length", 1)], title="First frame: colour")
    ply = g.node("DepthPro2SavePLY", (x2, HY + 630), (340, 120), [("filename_prefix", "depthpro/points")], title="Point cloud (PLY)")
    g.link(pos, 0, f_pos, "image")
    g.link(pos, 1, v_img, "mask")
    g.link(v_img, 0, f_val, "image")
    g.link(f_val, 0, v_msk, "image")
    g.link(gfr, 0, f_rgb, "image")
    g.link(f_pos, 0, ply, "position")
    g.link(v_msk, 0, ply, "valid")
    g.link(f_rgb, 0, ply, "image")
    osets = [g.set_("COLOR", color, 0, (x2, HY + 790)), g.set_("SKY_IMAGES", skyimg, 0, (x2, HY + 840))]
    g.group("Exports · EXR, point cloud", [gd, gfp, gsk, gfr, gsm, zexr, pos, pexr, color, skyimg, f_pos, v_img, f_val, v_msk, f_rgb, ply] + osets, G_HOOD)

    RX = 1520
    r1, r2, r3, r4 = (g.get(n, (RX, yy)) for n, yy in (("FRAMES", 0), ("COLOR", 50), ("DEPTH_GREY", 620), ("SKY_IMAGES", 670)))
    st = g.node("ImageStitch", (RX + 260, 0), (300, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 0), ("spacing_color", "white")],
                title="Source | depth")
    cmp_ = g.node("PreviewImage", (RX + 600, 0), (700, 560), [], title="SOURCE | DEPTH (near = red)")
    sc = g.node("SaveImage", (RX + 260, 620), (330, 330), [("filename_prefix", "depthpro/color/depth")], title="Colour depth (saved)")
    sg = g.node("SaveImage", (RX + 610, 620), (330, 330), [("filename_prefix", "depthpro/grey/depth")], title="Grey depth, white = near (saved)")
    ss = g.node("SaveImage", (RX + 960, 620), (330, 330), [("filename_prefix", "depthpro/sky/sky")], title="Sky mask (saved)")
    g.link(r1, 0, st, "image1")
    g.link(r2, 0, st, "image2")
    g.link(st, 0, cmp_, "images")
    g.link(r2, 0, sc, "images")
    g.link(r3, 0, sg, "images")
    g.link(r4, 0, ss, "images")
    g.group("③ Results (EXR and PLY files are in output/depthpro/)", [r1, r2, r3, r4, st, cmp_, sc, sg, ss], G_RESULT)

    g.note((-660, HY - 60), (600, 560), """## Under the hood

- **Depth Pro 2 Video** (community pack *ComfyUI-DepthPro2*) looks at 16 frames at a time (4 shared between windows) and uses **one focal length** for the clip, so depth doesn't flicker. A still is a one-frame video.
- Outputs: grey depth (white = near), **depth in metres** (its own data type, not an image), the focal length in pixels, and a sky mask.
- **Save Float** writes the metres to EXR channel *Z*, with the focal length in the header.
- **Position pass**: every pixel's X, Y, Z from the depth and the focal length (a pinhole camera), saved as a 3-channel EXR. Points past FAR LIMIT are dropped.
- **Point cloud**: the first frame's positions, coloured by the source, as PLY.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Apple Depth Pro 2: Apple sample-code licence for the code and Apple ML research licence for the weights (research use); check before client work.",
        "built_note": """## How this was built

No ComfyUI template yet: built from the pack's own *v2depth* example. The pack's **Estimate** node treats a batch as unrelated photos; the **Video** node treats it as one shot, so one Video node serves both a still and a clip, and the IS VIDEO switch only chooses the frames.

**The test** (street still, RTX 3090): S, L and H all download on first use (H is 3.5 GB). S and H were sharp; S put the umbrella too far back, H got it right. L returned empty depth with *auto* precision (fp16 overflows), so *precision* is **bf16**.

**Compared with 3-passes/passes**: Depth Anything 3 is faster and fine for AI control; MoGe 3 gives geometry and normals. Depth Pro 2 is the one to hand a compositor: real metres and clean edges.

**Try this**: FOCAL LENGTH 24 vs 85 and compare the Z values; *colormap* gray; DEPTH MODEL S vs H on hair.""",
        "next_note": """## Next →

- **Defocus or fog in Nuke**: Read `depthpro/z/` (channel Z, metres) → ZDefocus, or a Grade keyed by depth.
- **Depth fog inside ComfyUI**: **3-passes/use-the-passes**.
- **3D**: open `depthpro/points_*.ply` in Blender (*File → Import → Stanford PLY*).
- **A matte of one subject instead**: **6-mattes/draw-and-track**.

Results: `output/depthpro/`.""",
    }, hood_y=HY, right_x=RX + 1340)
    return g


def layers():
    g = Graph()
    CX = 430
    g.note((-660, -60), (600, 1150), """# Layers · split one image into RGBA layers

**Qwen-Image-Layered** takes a flat picture and returns it as separate **transparent layers** (background, people, objects, text), like a Photoshop file someone painted from scratch. Each layer is a PNG with alpha; stacked in order, they rebuild the image.

Why it's useful in VFX: move or remove a foreground element without painting the background behind it (the background layer is *filled in* where the foreground was), give parallax to a still (2.5D camera moves), or hand a designer editable pieces.

## How to use it
1. **① Image**: any picture. It's worked on at 640 px (1024 for more detail).
2. **② Layers**: how many, and optionally a sentence describing the whole picture.
3. **Run**. ~1-2 min on the RTX 3090. Layers in `output/layers/`, numbered back to front.""", title="START HERE")
    n1 = g.note((0, 0), (400, 360), """**The picture to take apart.** Clear foreground and background work best: a person in a street, a product on a table, a poster.

It's resized so the long side is **SIZE** pixels; the layers come out at that size.""", title="Your image")
    img = g.node("LoadImage", (CX, 0), (480, 400), [("image", "layers_cafe.jpg"), ("upload", "image")], title="IMAGE", style=USER)
    s_img = g.set_("IMAGE", img, 0, (CX, 430))
    g.group("① Image", [n1, img, s_img], G_STEP)

    y = 580
    n2 = g.note((0, y), (400, 620), """**LAYERS**: how many layers to split into. **4** is a good start; more layers = finer pieces (and slower).

**DESCRIPTION** (optional): one sentence about the *whole* picture, including things partly hidden (*a café counter with a sign in front*). It helps the model guess what's behind; it does **not** choose what goes on which layer.

**SIZE**: 640 (the model's sweet spot) or 1024 (more detail, ~2.5× slower).

**SEED**: another split of the same image.""", title="Layers")
    nl = g.node("PrimitiveInt", (CX, y), (480, 80), [("value", 4)], title="LAYERS", style=USER)
    desc = g.node("PrimitiveStringMultiline", (CX, y + 120), (480, 160), [("value", "")], title="DESCRIPTION (optional)", style=USER)
    size = g.node("PrimitiveInt", (CX, y + 320), (480, 80), [("value", 640)], title="SIZE (640 or 1024)", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 440), (480, 80), [("value", 7), ("control_after_generate", "fixed")], title="SEED", style=USER)
    sets = [g.set_("LAYERS", nl, 0, (CX, y + 560)), g.set_("DESCRIPTION", desc, 0, (CX + 260, y + 560)),
            g.set_("SIZE", size, 0, (CX, y + 610)), g.set_("SEED", seed, 0, (CX + 260, y + 610))]
    g.group("② Layers", [n2, nl, desc, size, seed] + sets, G_STEP)

    HY = 1380
    gi, gn, gd, gz, gs = (g.get(n, (0, HY + i * 50)) for i, n in enumerate(("IMAGE", "LAYERS", "DESCRIPTION", "SIZE", "SEED")))
    unet = g.node("UNETLoader", (260, HY), (400, 90), [("unet_name", "qwen_image_layered_fp8mixed.safetensors"), ("weight_dtype", "default")],
                  models=hf("Comfy-Org/Qwen-Image-Layered_ComfyUI", "split_files/diffusion_models/qwen_image_layered_fp8mixed.safetensors", "diffusion_models"))
    clip = g.node("CLIPLoader", (260, HY + 130), (400, 110), [("clip_name", "qwen_2.5_vl_7b_fp8_scaled.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  models=hf("Comfy-Org/HunyuanVideo_1.5_repackaged", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (260, HY + 280), (400, 60), [("vae_name", "qwen_image_layered_vae.safetensors")],
                 models=hf("Comfy-Org/Qwen-Image-Layered_ComfyUI", "split_files/vae/qwen_image_layered_vae.safetensors", "vae"))
    shift = g.node("ModelSamplingAuraFlow", (260, HY + 380), (400, 80), [("shift", 1.0), ("sampling", "flow")])
    scale = g.node("ImageScaleToMaxDimension", (260, HY + 500), (400, 100), [("upscale_method", "lanczos"), ("largest_size", 640)], title="Long side → SIZE")
    size_ = g.node("GetImageSize", (260, HY + 640), (400, 100), [])
    g.link(unet, 0, shift, "model")
    g.link(gi, 0, scale, "image")
    g.link(gz, 0, scale, "largest_size", "INT")
    g.link(scale, 0, size_, "image")

    x = 700
    pos = g.node("CLIPTextEncode", (x, HY), (360, 120), [("text", "")], title="Description")
    neg = g.node("CLIPTextEncode", (x, HY + 160), (360, 120), [("text", "")], title="Empty negative")
    enc = g.node("VAEEncode", (x, HY + 320), (360, 50), [], title="The image as a latent")
    rp = g.node("ReferenceLatent", (x, HY + 410), (360, 50), [], title="+ the image (positive)")
    rn = g.node("ReferenceLatent", (x, HY + 500), (360, 50), [], title="+ the image (negative)")
    lat = g.node("EmptyQwenImageLayeredLatentImage", (x, HY + 590), (360, 130), [("width", 640), ("height", 640), ("layers", 4), ("batch_size", 1)],
                 title="Empty layers")
    g.link(clip, 0, pos, "clip")
    g.link(gd, 0, pos, "text", "STRING")
    g.link(clip, 0, neg, "clip")
    g.link(scale, 0, enc, "pixels")
    g.link(vae, 0, enc, "vae")
    g.link(pos, 0, rp, "conditioning")
    g.link(enc, 0, rp, "latent")
    g.link(neg, 0, rn, "conditioning")
    g.link(enc, 0, rn, "latent")
    g.link(size_, 0, lat, "width", "INT")
    g.link(size_, 1, lat, "height", "INT")
    g.link(gn, 0, lat, "layers", "INT")

    x2 = x + 400
    ks = g.node("KSampler", (x2, HY), (360, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 20), ("cfg", 2.5), ("sampler_name", "euler"),
                                                  ("scheduler", "simple"), ("denoise", 1.0)], title="Sample · 20 steps")
    cut = g.node("LatentCut", (x2, HY + 340), (360, 130), [("dim", "t"), ("index", 1), ("amount", 16384)], title="Drop frame 0 (the flat image)")
    tob = g.node("LatentCutToBatch", (x2, HY + 510), (360, 100), [("dim", "t"), ("slice_size", 1)], title="Layers → a batch")
    dec = g.node("VAEDecode", (x2, HY + 650), (360, 50), [], title="Decode (RGBA)")
    g.link(shift, 0, ks, "model")
    g.link(rp, 0, ks, "positive")
    g.link(rn, 0, ks, "negative")
    g.link(lat, 0, ks, "latent_image")
    g.link(gs, 0, ks, "seed", "INT")
    g.link(ks, 0, cut, "samples")
    g.link(cut, 0, tob, "samples")
    g.link(tob, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    outs = [g.set_("LAYER_IMAGES", dec, 0, (x2, HY + 740)), g.set_("SOURCE", scale, 0, (x2 + 180, HY + 790))]
    g.group("Model · Qwen-Image-Layered", [gi, gn, gd, gz, gs, unet, clip, vae, shift, scale, size_, pos, neg, enc, rp, rn, lat, ks, cut, tob, dec] + outs, G_HOOD)

    RX = 1120
    r1, r2 = g.get("SOURCE", (RX, 0)), g.get("LAYER_IMAGES", (RX, 50))
    pv = g.node("PreviewImage", (RX + 260, 0), (420, 420), [], title="Source (as worked on)")
    sv = g.node("SaveImage", (RX + 700, 0), (700, 560), [("filename_prefix", "layers/layer")], title="LAYERS (RGBA, back to front; saved)")
    g.link(r1, 0, pv, "images")
    g.link(r2, 0, sv, "images")
    g.group("③ Results", [r1, r2, pv, sv], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- The image is shrunk to SIZE and **encoded** by the layered VAE, which works in **RGBA** (it knows transparency).
- **Reference Latent** attaches that encoded image to both prompts: "decompose *this*".
- **Empty layers** is a latent with one extra frame per layer along the *t* (time) axis, like a short video whose frames are layers.
- **KSampler**, 20 steps, CFG 2.5 (the original settings are 50 steps, CFG 4: better, ~2.5× slower).
- **Latent Cut** drops frame 0 (the flat composite), **Cut To Batch** makes each remaining frame an image, and the VAE decodes them with alpha.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Apache 2.0 (Qwen-Image-Layered).",
        "built_note": """## How this was built

ComfyUI's template **Qwen-Image-Layered: Image to Layers**, unpacked from its subgraph into the house layout. Changed: the fp8 model (20 GB instead of 41 GB, fits the 3090), LAYERS / SIZE / SEED as controls, the image is the default instead of a prompt.

The template's second half, **Text to Layers** (generate a layered image from a prompt), is the same machinery without the reference latent.

**Layer order**: layer 1 is the back (background, filled in), the last is the front. The split is the model's own judgement; SEED gives another one.

**Try this**: LAYERS 2 (just foreground and background) vs 6; SIZE 1024; steps 50 and cfg 4 in the KSampler.""",
        "next_note": """## Next →

- **Parallax / 2.5D**: put the layers on cards in Nuke, Blender or After Effects and move the camera.
- **Change one layer**: open it in **2-edit/edit**, then stack the layers again.
- **Depth for the cards**: **3-passes/depth-pro**.

Results: `output/layers/`, PNG with alpha, numbered back to front.""",
    }, hood_y=HY, right_x=RX + 1440)
    return g


def build():
    return [(WORKFLOWS / "3-passes/passes/Passes - depth, normals, lines, pose, masks.json", build_passes()),
            (WORKFLOWS / "3-passes/use-the-passes/Use the passes - guided images and depth fog.json", use_the_passes()),
            (WORKFLOWS / "3-passes/depth-pro/Depth Pro 2 - metric depth, position, point cloud.json", depth_pro()),
            (WORKFLOWS / "3-passes/layers/Layers (Qwen-Image-Layered).json", layers())]
