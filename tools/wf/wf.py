"""Workflow builder library: write ComfyUI workflows as Python, get the UI file (for the sidebar) and the API
prompt (for `make try`) from the same description.

House style: controls at the top-left in numbered blue groups (green nodes = what the user changes), each feeding a
named Set node (KJNodes); the machinery below ("under the hood", grey) reads them with Get nodes, so no wire crosses
between groups. Set/Get are frontend-only: in the API prompt they become direct links.
"""
import json
import math
import sys
import uuid
from pathlib import Path

OBJECT_INFO: dict = {}  # node definitions from the server's /object_info, set by build.py before building
ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / "workflows"

USER = {"color": "#223322", "bgcolor": "#335533"}      # nodes the user changes: green
NOTE = {"color": "#432", "bgcolor": "#653"}             # notes: amber
G_STEP, G_RESULT, G_HOOD = "#3f789e", "#8A8", "#444"    # group colors
# Set/Get colors by type (KJNodes' own palette, so new ones match)
TYPE_COLORS = {"IMAGE": ("#335", "#557"), "INT": ("#1b4669", "#29699c"), "FLOAT": ("#232", "#353"),
               "STRING": ("#333", "#555"), "BOOLEAN": ("#533", "#744")}
KJ = {"Node name for S&R": None, "aux_id": "kijai/ComfyUI-KJNodes"}


class Graph:
    def __init__(self):
        self.nodes, self.links, self.groups, self.api = [], [], [], {}
        self.next_id = 1
        self.named = {}  # Set name -> (source node, slot, type)

    def node(self, type_, pos, size, widgets=(), title=None, style=None, models=None, sockets=None, collapsed=False, mode=0):
        """widgets: [(name, value)] in widget order; control_after_generate entries are UI-only.
        mode 2 = muted (shown, not run: left out of the API prompt)."""
        info = OBJECT_INFO.get(type_)
        nid = self.next_id
        self.next_id += 1
        n = {"id": nid, "type": type_, "pos": list(pos), "size": list(size), "flags": {"collapsed": True} if collapsed else {},
             "order": nid, "mode": mode, "inputs": [], "outputs": [],
             "properties": {"Node name for S&R": type_, "cnr_id": "comfy-core"} if type_ != "MarkdownNote" else {},
             "widgets_values": [v for _, v in widgets]}
        if title:
            n["title"] = title
        if style:
            n.update(style)
        if models:
            n["properties"]["models"] = models
        # socket (non-widget) inputs, in definition order; widget inputs are added when linked.
        # LOAD_3D (the 3D viewer in Save/Preview 3D) is a widget the frontend draws, not a socket
        if sockets is not None:
            n["inputs"] = [dict(s, link=None) for s in sockets]
        elif info:
            for section in ("required", "optional"):
                for name, spec in info["input"].get(section, {}).items():
                    t = spec[0]
                    opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                    if (isinstance(t, str) and t not in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "LOAD_3D") and not t.startswith("COMFY_DYNAMICCOMBO")
                            and not (opts.get("socketless") and not opts.get("forceInput"))) or (isinstance(t, str) and opts.get("forceInput")):
                        s = {"name": name, "type": "*" if t.startswith("COMFY_MATCHTYPE") else t, "link": None}
                        if section == "optional":
                            s["shape"] = 7
                        n["inputs"].append(s)
        if info:
            for t, name in zip(info["output"], info["output_name"]):
                n["outputs"].append({"name": name, "type": "*" if t.startswith("COMFY_MATCHTYPE") else t, "links": []})
        self.nodes.append(n)
        if type_ not in ("MarkdownNote", "SetNode", "GetNode") and mode == 0:
            self.api[str(nid)] = {"class_type": type_, "inputs": {k: v for k, v in widgets if k != "control_after_generate"},
                                  "_meta": {"title": title or type_}}
        return n

    def note(self, pos, size, text, title=None):
        return self.node("MarkdownNote", pos, size, [("text", text)], title=title, style=NOTE)

    def _ui_link(self, src, slot, dst, idx, ltype):
        lid = len(self.links) + 1
        dst["inputs"][idx]["link"] = lid
        src["outputs"][slot]["links"].append(lid)
        self.links.append([lid, src["id"], slot, dst["id"], idx, ltype])

    def _input_slot(self, dst, name, widget_type):
        idx = next((i for i, s in enumerate(dst["inputs"]) if s["name"] == name), None)
        if idx is None:
            if widget_type is None:
                raise KeyError(f"{dst['type']} has no socket {name}")
            dst["inputs"].append({"name": name, "type": widget_type, "widget": {"name": name}, "link": None})
            idx = len(dst["inputs"]) - 1
        return idx

    def link(self, src, slot, dst, name, widget_type=None):
        """Connect src output `slot` to dst input `name` (a socket, or a widget when widget_type is given)."""
        idx = self._input_slot(dst, name, widget_type)
        self._ui_link(src, slot, dst, idx, src["outputs"][slot]["type"])
        if str(dst["id"]) not in self.api:  # muted or frontend-only target
            return
        if src["type"] == "GetNode":
            real, rslot, _ = self.named[src["widgets_values"][0]]
            self.api[str(dst["id"])]["inputs"][name] = [str(real["id"]), rslot]
        else:
            self.api[str(dst["id"])]["inputs"][name] = [str(src["id"]), slot]

    def set_(self, name, src, slot, pos):
        """A named Set node (collapsed) fed by src output `slot`."""
        t = src["outputs"][slot]["type"]
        color, bg = TYPE_COLORS.get(t, ("#333", "#555"))
        n = self.node("SetNode", pos, (220, 60), [("Constant", name)], title=f"Set_{name}", collapsed=True,
                      style={"color": color, "bgcolor": bg})
        n["properties"] = dict(KJ, **{"Node name for S&R": "SetNode", "previousName": name})
        n["inputs"] = [{"name": t, "type": t, "link": None}]
        n["outputs"] = [{"name": t, "type": t, "links": []}]
        self._ui_link(src, slot, n, 0, t)
        self.named[name] = (src, slot, t)
        return n

    def get(self, name, pos):
        """A Get node (collapsed) for a named Set."""
        _, _, t = self.named[name]
        color, bg = TYPE_COLORS.get(t, ("#333", "#555"))
        n = self.node("GetNode", pos, (220, 60), [("Constant", name)], title=f"Get_{name}", collapsed=True,
                      style={"color": color, "bgcolor": bg})
        n["properties"] = dict(KJ, **{"Node name for S&R": "GetNode"})
        n["outputs"] = [{"name": t, "type": t, "links": []}]
        return n

    def group(self, title, members, color, pad=30):
        def bottom(n):
            return n["pos"][1] + (30 if n["flags"].get("collapsed") else n["size"][1])
        x0 = min(n["pos"][0] for n in members) - pad
        y0 = min(n["pos"][1] for n in members) - pad - 60
        x1 = max(n["pos"][0] + n["size"][0] for n in members) + pad
        y1 = max(bottom(n) for n in members) + pad
        self.groups.append({"id": len(self.groups) + 1, "title": title, "bounding": [x0, y0, x1 - x0, y1 - y0],
                            "color": color, "font_size": 28, "flags": {}})

    def workflow(self):
        for n in self.nodes:
            for o in n["outputs"]:
                if not o["links"]:
                    o["links"] = None
        return {"id": str(uuid.uuid4()), "revision": 0, "last_node_id": self.next_id - 1, "last_link_id": len(self.links),
                "nodes": self.nodes, "links": self.links, "groups": self.groups, "config": {},
                "extra": {"ds": {"scale": 0.55, "offset": [700, 120]}}, "version": 0.4}


def hf(repo, path, directory):
    name = path.rsplit("/", 1)[-1]
    return [{"name": name, "url": f"https://huggingface.co/{repo}/resolve/main/{path}", "directory": directory}]


def size_table(mp: float, multiple: int) -> str:
    """Same maths as ComfyUI's ResolutionSelector, for the note."""
    rows = []
    for label, (a, b) in [("1:1 (Square)", (1, 1)), ("2:3 (Portrait Photo)", (2, 3)), ("3:2 (Photo)", (3, 2)),
                          ("3:4 (Portrait Standard)", (3, 4)), ("4:3 (Standard)", (4, 3)),
                          ("9:16 (Portrait Widescreen)", (9, 16)), ("16:9 (Widescreen)", (16, 9)), ("21:9 (Ultrawide)", (21, 9))]:
        scale = math.sqrt(mp * 1024 * 1024 / (a * b))
        rows.append(f"| {label} | {round(a * scale / multiple) * multiple} × {round(b * scale / multiple) * multiple} |")
    return "\n".join(rows)


# ============================================================================
# Shared parts: the controls, the upscaler, the result
# ============================================================================

def image_workflow(spec):
    """The text-to-image layout shared by 1-create/*: prompt, optional look, size, seed, upscale, result."""
    g = Graph()
    X = 0                   # left column: the user's steps (notes at X, controls at X + 430, Set nodes at X + 830)
    CX, SX = X + 430, X + 830
    RX = 1380               # right column: the result
    GAP = 140               # between step groups
    numbers = iter("①②③④⑤⑥⑦")
    looks = spec.get("looks")

    # ① Prompt
    y = 0
    n1 = g.note((X, y), (400, 420), spec["prompt_note"], title="How to write the prompt")
    prompt = g.node("PrimitiveStringMultiline", (CX, y), (780, 380), [("value", spec["prompt"])], title="PROMPT", style=USER)
    s_prompt = g.set_("PROMPT", prompt, 0, (CX, y + 410))
    g.group(f"{next(numbers)} Describe the image", [n1, prompt, s_prompt], G_STEP)
    y += 440 + GAP

    # ② Look (optional): a dropdown + the library it reads from
    if looks:
        nl = g.note((X, y), (400, 460), spec["look_note"], title="Pick a look")
        names = [name for name, _ in looks]
        look = g.node("CustomCombo", (CX, y), (360, 110),
                      [("choice", names[0]), ("index", 0)] + [(f"option{i + 1}", n) for i, n in enumerate(names)]
                      + [(f"option{len(names) + 1}", "")], title="LOOK", style=USER)
        s_look = g.set_("LOOK", look, 0, (CX, y + 140))
        library = g.node("PrimitiveStringMultiline", (SX - 30, y), (410, 460),
                         [("value", "\n".join(f"{name}:: {text}" for name, text in looks))], title="LOOKS LIBRARY (one per line)")
        s_lib = g.set_("LOOKS_LIBRARY", library, 0, (CX, y + 190))
        g.group(f"{next(numbers)} Pick a look", [nl, look, s_look, library, s_lib], G_STEP)
        y += 490 + GAP

    # Size
    n2 = g.note((X, y), (400, 400), spec["size_note"], title="Choosing the size")
    res = g.node("ResolutionSelector", (CX, y), (360, 190),
                 [("aspect_ratio", spec.get("aspect", "1:1 (Square)")), ("megapixels", spec["megapixels"]), ("multiple", spec["multiple"])],
                 title="IMAGE SIZE", style=USER)
    s_w = g.set_("WIDTH", res, 0, (CX, y + 220))
    s_h = g.set_("HEIGHT", res, 1, (CX, y + 270))
    table = g.note((SX, y), (380, 400),
                   f"**Sizes at {spec['megapixels']} MP**\n\n| aspect_ratio | width × height |\n|---|---|\n"
                   + size_table(spec["megapixels"], spec["multiple"]), title="Size table")
    g.group(f"{next(numbers)} Pick the size", [n2, res, s_w, s_h, table], G_STEP)
    y += 400 + GAP

    # Seed
    n3 = g.note((X, y), (400, 300), SEED_NOTE, title="New image or the same one?")
    seed = g.node("PrimitiveInt", (CX, y), (360, 110), [("value", 42), ("control_after_generate", "randomize")],
                  title="SEED", style=USER)
    s_seed = g.set_("SEED", seed, 0, (SX, y + 30))
    g.group(f"{next(numbers)} Variations", [n3, seed, s_seed], G_STEP)
    y += 300 + GAP

    # Upscale: two toggles + the factor
    n4 = g.note((X, y), (400, 380), spec["upscale_note"], title="Make it bigger and sharper")
    up_on = g.node("PrimitiveBoolean", (CX, y), (360, 70), [("value", False)], title="UPSCALE", style=USER)
    best = g.node("PrimitiveBoolean", (CX, y + 110), (360, 70), [("value", spec["best_default"])],
                  title="BEST QUALITY (SeedVR2)", style=USER)
    factor = g.node("PrimitiveFloat", (CX, y + 220), (360, 90), [("value", 2.0)], title="UPSCALE BY", style=USER)
    s_up = g.set_("UPSCALE", up_on, 0, (SX, y + 20))
    s_best = g.set_("BEST_QUALITY", best, 0, (SX, y + 130))
    s_factor = g.set_("UPSCALE_BY", factor, 0, (SX, y + 240))
    g.group(f"{next(numbers)} Upscale (optional)", [n4, up_on, best, factor, s_up, s_best, s_factor], G_STEP)
    y += 380 + GAP

    HY = y + 120            # under-the-hood row, below the steps
    result_number = next(numbers)
    g.note((-640, -60), (580, 1250), spec["start_note"], title="START HERE")

    # ---- under the hood: the model (workflow specific), ends in Set_IMAGE (and Set_FULL_PROMPT with a look)
    spec["model"](g, HY)

    # ---- under the hood: upscale. Fast = RealESRGAN 4x scaled to UPSCALE BY; Best = SeedVR2 7B (as in
    # ComfyUI's SeedVR2 template). The switches are lazy: only the chosen branch runs, nothing when UPSCALE is off.
    ux = 1960
    gi = g.get("IMAGE", (ux, HY))
    gf = g.get("UPSCALE_BY", (ux, HY + 50))
    gb = g.get("BEST_QUALITY", (ux, HY + 100))
    gu = g.get("UPSCALE", (ux, HY + 150))
    fx = ux + 280
    esr = g.node("UpscaleModelLoader", (fx, HY), (380, 90), [("model_name", "RealESRGAN_x4plus.safetensors")],
                 title="Fast · RealESRGAN x4",
                 models=hf("Comfy-Org/Real-ESRGAN_repackaged", "RealESRGAN_x4plus.safetensors", "upscale_models"))
    up4 = g.node("ImageUpscaleWithModel", (fx + 420, HY), (320, 70), [])
    quarter = g.node("ComfyMathExpression", (fx + 420, HY + 110), (320, 110), [("expression", "a / 4")], title="UPSCALE BY ÷ 4",
                     sockets=[{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"},
                              {"name": "values.b", "type": "FLOAT,INT,BOOLEAN", "label": "b"}])
    down = g.node("ImageScaleBy", (fx + 780, HY), (320, 110), [("upscale_method", "lanczos"), ("scale_by", 0.5)])
    g.link(esr, 0, up4, "upscale_model")
    g.link(gi, 0, up4, "image")
    g.link(gf, 0, quarter, "values.a")
    g.link(up4, 0, down, "image")
    g.link(quarter, 0, down, "scale_by", "FLOAT")

    by = HY + 300
    sv_model = g.node("UNETLoader", (fx, by), (380, 90), [("unet_name", "seedvr2_7b_int8_convrot.safetensors"), ("weight_dtype", "default")],
                      title="Best · SeedVR2 7B",
                      models=hf("Comfy-Org/SeedVR2", "diffusion_models/seedvr2_7b_int8_convrot.safetensors", "diffusion_models"))
    sv_vae = g.node("VAELoader", (fx, by + 130), (380, 60), [("vae_name", "seedvr2_ema_vae_fp16.safetensors")],
                    models=hf("Comfy-Org/SeedVR2", "vae/seedvr2_ema_vae_fp16.safetensors", "vae"))
    resize = g.node("ResizeImageMaskNode", (fx, by + 230), (380, 130),
                    [("resize_type", "scale by multiplier"), ("resize_type.multiplier", 2.0), ("scale_method", "lanczos")])
    pre = g.node("SeedVR2Preprocess", (fx, by + 400), (380, 50), [])
    enc = g.node("VAEEncodeTiled", (fx + 420, by), (320, 150),
                 [("tile_size", 512), ("overlap", 128), ("temporal_size", 4096), ("temporal_overlap", 8)])
    cond = g.node("SeedVR2Conditioning", (fx + 420, by + 190), (320, 70), [])
    ks = g.node("KSampler", (fx + 420, by + 300), (320, 260),
                [("seed", 42), ("control_after_generate", "fixed"), ("steps", 1), ("cfg", 1.0), ("sampler_name", "euler"),
                 ("scheduler", "simple"), ("denoise", 1.0)], title="SeedVR2 · one step")
    dec = g.node("VAEDecodeTiled", (fx + 780, by), (320, 150),
                 [("tile_size", 512), ("overlap", 128), ("temporal_size", 4096), ("temporal_overlap", 8)])
    post = g.node("SeedVR2PostProcessing", (fx + 780, by + 190), (320, 90), [("color_correction_method", "lab")])
    g.link(gi, 0, resize, "input")
    g.link(gf, 0, resize, "resize_type.multiplier", "FLOAT")
    g.link(resize, 0, pre, "resized_images")
    g.link(pre, 0, enc, "pixels")
    g.link(sv_vae, 0, enc, "vae")
    g.link(sv_model, 0, cond, "model")
    g.link(enc, 0, cond, "vae_conditioning")
    g.link(sv_model, 0, ks, "model")
    g.link(cond, 0, ks, "positive")
    g.link(cond, 1, ks, "negative")
    g.link(enc, 0, ks, "latent_image")
    g.link(ks, 0, dec, "samples")
    g.link(sv_vae, 0, dec, "vae")
    g.link(dec, 0, post, "images")
    g.link(resize, 0, post, "original_resized_images")

    wx = fx + 1140
    sw_best = g.node("ComfySwitchNode", (wx, HY), (300, 100), [("switch", False)], title="BEST QUALITY? SeedVR2 : Fast")
    sw_up = g.node("ComfySwitchNode", (wx, HY + 300), (300, 100), [("switch", False)], title="UPSCALE? upscaled : original")
    g.link(down, 0, sw_best, "on_false")
    g.link(post, 0, sw_best, "on_true")
    g.link(gb, 0, sw_best, "switch", "BOOLEAN")
    g.link(gi, 0, sw_up, "on_false")
    g.link(sw_best, 0, sw_up, "on_true")
    g.link(gu, 0, sw_up, "switch", "BOOLEAN")
    s_final = g.set_("FINAL_IMAGE", sw_up, 0, (wx, HY + 450))
    g.group("Upscale · Fast (RealESRGAN) or Best (SeedVR2 7B)",
            [gi, gf, gb, gu, esr, up4, quarter, down, sv_model, sv_vae, resize, pre, enc, cond, ks, dec, post, sw_best, sw_up, s_final], G_HOOD)

    # Result (+ the full prompt the model got, when a look is added)
    gr_final = g.get("FINAL_IMAGE", (RX, 0))
    gr_image = g.get("IMAGE", (RX, 1140))
    gr_final2 = g.get("FINAL_IMAGE", (RX, 1190))
    save = g.node("SaveImage", (RX + 260, 0), (1000, 1080), [("filename_prefix", spec["prefix"])], title="RESULT (saved to output/)")
    compare = g.node("ImageCompare", (RX + 260, 1140), (1000, 700), [], title="Before / after upscale (drag the slider)")
    g.link(gr_final, 0, save, "images")
    g.link(gr_image, 0, compare, "image_a")
    g.link(gr_final2, 0, compare, "image_b")
    members = [gr_final, gr_image, gr_final2, save, compare]
    if looks:
        gr_prompt = g.get("FULL_PROMPT", (RX, 1900))
        shown = g.node("PreviewAny", (RX + 260, 1900), (1000, 260), [], title="Prompt sent to the model (your prompt + the look)")
        g.link(gr_prompt, 0, shown, "source")
        members += [gr_prompt, shown]
    g.group(f"{result_number} Result", members, G_RESULT)

    g.note((-640, HY - 60), (580, 600), HOOD_NOTE, title="Under the hood")
    add_teaching_notes(g, spec, hood_y=HY, right_x=RX + 1320)
    return g


SAVE_AS = ("\n\n---\n**Your own version:** this file is rebuilt by `make build`, so use **Workflow → Save As** "
           "(e.g. into `my/`) before changing it.")


def add_teaching_notes(g, spec, hood_y, right_x, top_y=0):
    """The notes every workflow carries: How this was built (next to the machinery), Next (next to the result).
    START HERE gets the license line and the Save As tip."""
    start = next(n for n in g.nodes if n.get("title") == "START HERE")
    if spec.get("license"):
        start["widgets_values"][0] += f"\n\n**License:** {spec['license']}"
    start["widgets_values"][0] += SAVE_AS
    if spec.get("built_note"):
        g.note((-640, hood_y + 600), (580, 760), spec["built_note"], title="How this was built")
    if spec.get("next_note"):
        g.note((right_x, top_y), (520, 560), spec["next_note"], title="Next →")


SEED_NOTE = """**SEED** decides which variation you get.

- **randomize** (default): a new image every time you press **Run**.
- **fixed**: the same image again, so you can change one thing (the upscale, a word of the prompt) and compare.

**Tip:** found one you like? Set the seed to **fixed**, switch **UPSCALE** on and press **Run** again. Only the upscale runs; the image itself is reused."""

HOOD_NOTE = """## Under the hood

The grey groups are the machinery: the model, sampling and the upscalers. **Nothing to change here**; the green nodes above are the controls.

**Named links.** Instead of long wires, each control has a **Set_NAME** node next to it and the machinery reads it with a **Get_NAME** node (KJNodes). Same name = connected.

- Right-click a **Get** node → **Go to setter** to jump to where the value comes from.
- Right-click a **Set** node → **Show connections** to draw its links, or see its **Getters**.
- Names used: PROMPT, WIDTH, HEIGHT, SEED, UPSCALE, BEST_QUALITY, UPSCALE_BY, IMAGE (the generated image), FINAL_IMAGE (after the upscale).

**Upscale.** Fast = RealESRGAN, 4× bigger in about a second, then scaled to UPSCALE BY. Best = SeedVR2 7B re-draws the image at the new size with real detail. The two switches only run the one you picked, and neither when UPSCALE is off."""




# ============================================================================
# Checks (run by build.py on every workflow)
# ============================================================================

def validate(w: dict, strict: bool = True) -> list[str]:
    """Problems in a UI workflow: broken link bookkeeping, type mismatches, unlinked required inputs, Get without Set,
    overlapping nodes/groups, and (strict) wires that cross from one group to another."""
    problems = []
    nodes = {n["id"]: n for n in w["nodes"]}

    def group_of(n):
        x, y = n["pos"]
        return next((g["title"] for g in w["groups"] if g["bounding"][0] <= x <= g["bounding"][0] + g["bounding"][2]
                     and g["bounding"][1] <= y <= g["bounding"][1] + g["bounding"][3]), None)

    for lid, o, os_, t, ts, typ in w["links"]:
        out, inp = nodes[o]["outputs"][os_], nodes[t]["inputs"][ts]
        if lid not in (out["links"] or []) or inp["link"] != lid:
            problems.append(f"link {lid}: bookkeeping")
        if not (out["type"] == inp["type"] or "*" in (out["type"], inp["type"]) or out["type"] in inp["type"].split(",")):
            problems.append(f"link {lid}: {out['type']} -> {inp['type']} ({nodes[o]['type']} -> {nodes[t]['type']}.{inp['name']})")
        if strict and group_of(nodes[o]) != group_of(nodes[t]):
            problems.append(f"wire crosses groups: {nodes[o].get('title', nodes[o]['type'])} -> {nodes[t].get('title', nodes[t]['type'])}")
    for n in w["nodes"]:
        for i in n["inputs"]:
            if i.get("link") is None and i.get("shape") != 7 and not i["name"].startswith("values."):
                problems.append(f"{n['type']} #{n['id']}: input {i['name']} not connected")
    sets = {n["widgets_values"][0] for n in w["nodes"] if n["type"] == "SetNode"}
    for n in w["nodes"]:
        if n["type"] == "GetNode" and n["widgets_values"][0] not in sets:
            problems.append(f"Get_{n['widgets_values'][0]} has no Set")

    def box(n):
        x, y = n["pos"]
        return x, y - 30, x + n["size"][0], y + (0 if n["flags"].get("collapsed") else n["size"][1])
    ns = w["nodes"]
    for a in range(len(ns)):
        for b in range(a + 1, len(ns)):
            A, B = box(ns[a]), box(ns[b])
            if A[0] < B[2] and B[0] < A[2] and A[1] < B[3] and B[1] < A[3]:
                problems.append(f"overlap: {ns[a].get('title', ns[a]['type'])} / {ns[b].get('title', ns[b]['type'])}")
    gs = w["groups"]
    for a in range(len(gs)):
        for b in range(a + 1, len(gs)):
            A, B = gs[a]["bounding"], gs[b]["bounding"]
            if A[0] < B[0] + B[2] and B[0] < A[0] + A[2] and A[1] < B[1] + B[3] and B[1] < A[1] + A[3]:
                problems.append(f"group overlap: {gs[a]['title']} / {gs[b]['title']}")
    return problems
