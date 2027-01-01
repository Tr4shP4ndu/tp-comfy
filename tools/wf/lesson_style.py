"""The look of the tutorials, copied from the two lessons made by hand in ComfyUI (01 Your first image, 02 Controls):

    START HERE | Load the models | … the steps … | Look at it | Save Image (off)

- one black note above each group; every group starts at the same height and is equally tall;
- collapsed Set/Get nodes named TYPE-Name (MODEL-Flux3, CLIP-Positive, IMG-Out) carry every value between groups;
- the colour of a node says what it does (COLORS), the colour of a Set/Get what it carries (WIRES);
- the picture is previewed large; Save Image is a group of its own, muted until you want to keep something.

A lesson is still written with Graph (tutorials.py); restyle() moves it into this look. The API prompt only changes where
Save Image becomes Preview Image, because Set/Get exist in the browser only.

house() gives every other workflow of the library the same look (build.py calls new_look() for each one that lacks it): it sorts their panels, steps and texts into such
groups and hands them to restyle() as a plan."""
import json
import os
import re
from pathlib import Path

import guide
from types import SimpleNamespace

from wf import display_name

BLACK, PURPLE, GREEN = ("#222", "#000"), ("#323", "#535"), ("#232", "#353")
RED, TEAL, BLUE = ("#322", "#533"), ("#233", "#355"), ("#223", "#335")
COLORS = {"MarkdownNote": BLACK, "CustomCombo": BLACK,
          "UNETLoader": PURPLE, "CLIPLoader": PURPLE, "VAELoader": PURPLE, "LoraLoaderModelOnly": PURPLE, "DepthPro2Loader": PURPLE,
          "LoadBackgroundRemovalModel": PURPLE, "CheckpointLoaderSimple": PURPLE, "QwenImage21Cache": PURPLE,
          "CLIPTextEncode": GREEN, "PrimitiveStringMultiline": GREEN, "LoadImage": GREEN, "LoadImageMask": GREEN,
          "Painter": GREEN, "PrimitiveString": GREEN, "TextEncodeQwenImage21": GREEN,
          "KSampler": TEAL, "VAEDecode": TEAL, "VAEEncode": TEAL, "EmptyFlux2LatentImage": TEAL, "EmptyLatentImage": TEAL,
          "EmptyQwenImageLayeredLatentImage": TEAL, "SetLatentNoiseMask": TEAL, "ModelSamplingFlux": TEAL, "SkipLayerGuidanceDiTSimple": TEAL,
          "PrimitiveInt": TEAL, "PrimitiveFloat": TEAL, "PrimitiveBoolean": TEAL,
          "PreviewImage": BLUE, "SaveImage": BLUE, "ImageCompare": BLUE, "SaveVideo": BLUE, "D2 Save PSD": BLUE, "ImageCompositor": BLUE}
WIRES = {"MODEL": ("#223", "#335"), "CLIP": ("#432", "#653"), "VAE": ("#322", "#533"), "CONDITIONING": ("#332922", "#593930"),
         "IMAGE": ("#2a363b", "#3f5159"), "INT": ("#1b4669", "#29699c"), "FLOAT": ("#1b4669", "#29699c"), "BOOLEAN": ("#432", "#653"),
         "STRING": ("#232", "#353"), "LATENT": ("#323", "#535"), "MASK": ("#233", "#355")}
G_LOAD, G_CONTROL, G_WORK, G_LOOK = "#535", "#444", "#88A", "#b58b2a"
PICTURES = ("PreviewImage", "SaveImage", "ImageCompare", "SaveVideo", "ImageCompositor", "SaveImageAdvanced", "PreviewAnimation", "MaskPreview", "ImageAndMaskPreview",
            "SAM3_TrackPreview", "SaveAnimatedWEBP", "VHS_VideoCombine", "Preview3DAdvanced", "Save3DAdvanced", "SaveGLB", "H3PreviewGaussianSplat", "WN_SaveVideo")
LIFT = ("What these do", "① what and why", "② what and why")   # notes that move above their group
RESULTS = ("Look at it", "Your layers", "Compare", "What changed", "A 2×2", "The same batch")   # the gold groups: what you made
W, NOTE_H, GAP, TOP = 568, 360, 62, -90


def _label(n):
    """A short label from the node's `what`: 'SEED: the same for all four' -> 'Seed'."""
    what = (n.get("title") or "").split(" - ", 1)[-1] if " - " in (n.get("title") or "") else ""
    what = re.split(r"[:(,→]", what)[0].strip()
    return what.title() if what.isupper() else what[:1].upper() + what[1:]


FAMILY = [("upsampler", "Upsampler"), ("flux3", "Flux3"), ("flux2", "Flux2"), ("anima", "Anima"), ("ming_image_vae", "Ming"), ("ling_mini", "Ling"),
          ("ming", "Ming"), ("moss", "MOSS"), ("qwen3vl", "Qwen3"), ("qwen3.5", "Qwen3.5"), ("qwen_3_06b", "Qwen3-Small"), ("qwen_image", "Qwen"),
          ("depthpro", "DepthPro2"), ("birefnet", "BiRefNet")]
PREFIX = {"IMAGE": "IMG", "STRING": "TEXT", "CONDITIONING": "CLIP", "INT": "", "FLOAT": "", "BOOLEAN": ""}


def _set_name(n, t, count):
    """TYPE-Name, the way 01 and 02 name them: MODEL-Flux3, CLIP-Positive, IMG-Out, Seed."""
    prefix = PREFIX.get(t, t if t in WIRES else "MODEL")
    file = next((v for v in list(n["widgets_values"])[:1] if isinstance(v, str)), "").rsplit("/", 1)[-1].lower() if "Load" in n["type"] else ""
    name = next((label for key, label in FAMILY if key in file), None) if n["type"] != "LoadImage" else None
    if name and "fp8_e4m3fn" in n["widgets_values"]:
        name += "-fp8"
    if not name and count[n["type"]] == 1:
        name = {"CLIPTextEncode": "Positive", "ConditioningZeroOut": "Negative", "VAEDecode": "Out", "LoadImage": "Input", "LoraLoaderModelOnly": "Lora",
                "EmptyFlux2LatentImage": "Canvas", "VAEEncode": "Input"}.get(n["type"])
    name = name or _label(n) or display_name(n["type"])
    return f"{prefix}-{name}" if prefix else name


PASSES_ON = {"VAEDecode": "samples", "VAEDecodeTiled": "samples", "FluxKontextMultiReferenceLatentMethod": "conditioning"}   # say whose it is, not what the node does


def _whose(links, n, count):
    """'VAE Decode - Latent' four times says nothing: name it after the sampler (or the text) it takes its input from."""
    l = next((l for l in links if l["dst"] == n["id"] and l["name"] == PASSES_ON.get(n["type"])), None)
    if not l or count[n["type"]] == 1:
        return None
    return _whose(links, l["node"], count) or l["node"]["title"].partition(" - ")[2] or None


def _step_name(g, src, slot, t):
    """The name of a value a step passes on: LATENT-Pass 1, CLIP-Positive, Is it Turbo?"""
    prefix = PREFIX.get(t, t if t in WIRES else "MODEL" if "MODEL" in t else "" if t == "*" else t.replace("COMFY_", "").replace("_", " ").title())
    outs = [o["name"] for o in src["outputs"]]
    said = _label(src)
    if len(outs) > 1 and src["type"] != "ComfyMathExpression":
        out = (src["outputs"][slot].get("label") or outs[slot]).replace("_", " ").strip()
        said = out if out.upper() != t and outs.count(outs[slot]) == 1 else said
        said = said[:1].upper() + (said[1:].lower() if said.isupper() else said[1:])
    said = said or display_name(src["type"])
    while len(said) > 24 and " " in said:       # whole words, as many as fit on a folded node
        said = said.rsplit(" ", 1)[0]
    said = re.sub(r"( (a|an|the|of|to|at|in|with|by|and|or|for|from|=|·|\+|its|is))+$", "", said)
    return f"{prefix}-{said}" if prefix else said


def _true_type(links, src, slot):
    """What a switch really passes on."""
    t, seen = src["outputs"][slot]["type"], set()
    while t == "*" and src["id"] not in seen:
        seen.add(src["id"])
        l = next((l for l in links if l["dst"] == src["id"] and l["name"] in ("on_true", "on_false")), None)
        if not l:
            break
        src, slot = l["node"], l["slot"]
        t = src["outputs"][slot]["type"]
    return t


def _colour(t):
    """The colour of a node type the lessons don't have."""
    return COLORS.get(t) or (BLUE if t in PICTURES else GREEN if t in ("LoadVideo", "VHS_LoadVideo", "LoadAudio") else PURPLE if "Load" in t else RED)


def _style(n, colors):
    n["color"], n["bgcolor"] = colors


def restyle(g, folder, names=None, titles=None, groups=None, saves=None, plan=None, note_h=NOTE_H, keep_saves=False):
    """folder: the lesson's folder in output/. names: {node id: Set name}, titles: {node id: label}, groups: {old: new title},
    saves: {node id: file prefix}; ids are the ones the lesson's nodes were made with.
    plan (from house()): [[title, colour, nodes, what the note above says]] instead of the groups drawn in the graph; its nodes
    are then arranged by _columns().
    keep_saves: files are saved as before (clips, EXR, 3D: too slow to make twice), not previewed with a muted Save Image."""
    names, titles, groups, saves = dict(names or {}), dict(titles or {}), groups or {}, saves or {}
    g.spread, g.strict = 1.0, True
    start = next(n for n in g.nodes if n.get("title") == "START HERE")

    # --- which group each node is in; the models come first
    order, said_by = [], {}
    if plan:
        order = [list(p[:3]) for p in plan]
        said_by = {p[0]: p[3] for p in plan}
    boxes = []
    for b in ([] if plan else g.groups):
        x, y, w, h = b["bounding"]
        boxes.append((b, [n for n in g.nodes if x <= n["pos"][0] <= x + w and y <= n["pos"][1] <= y + h]))
    models = [(b, m) for b, m in boxes if b["title"].startswith(("Models", "① Load the models"))]
    rest = [(b, m) for b, m in boxes if (b, m) not in models]
    order = order or [["Load the models", G_LOAD, [n for _, m in models for n in m]]]
    for b, m in rest:
        title = re.sub(r"^[①②③④⑤⑥⑦⑧⑨] ", "", b["title"])
        title = groups.get(b["title"], title)
        color = (G_CONTROL if "CONTROL" in b["title"] or title == "Control and Logic"
                 else G_LOOK if title.startswith(RESULTS) else G_WORK)
        order.append([title, color, m])

    # --- a Set/Get already in the lesson (15) goes back to a plain wire, so every link is treated the same way
    links = [dict(src=l[1], slot=l[2], dst=l[3], name=next(n for n in g.nodes if n["id"] == l[3])["inputs"][l[4]]["name"], type=l[5])
             for l in g.links]
    by_id = {n["id"]: n for n in g.nodes}
    source = {n["widgets_values"][0]: next(l for l in links if l["dst"] == n["id"]) for n in g.nodes if n["type"] == "SetNode"}
    links = [dict(l, src=source[s["widgets_values"][0]]["src"], slot=source[s["widgets_values"][0]]["slot"]) if (s := by_id[l["src"]])["type"] == "GetNode"
             else l for l in links if by_id[l["dst"]]["type"] != "SetNode"]
    g.nodes[:] = [n for n in g.nodes if n["type"] not in ("SetNode", "GetNode")]
    by_id = {n["id"]: n for n in g.nodes}

    # --- Save Image: preview it where it was, and save from a muted group at the end
    keep = []
    for entry in order:
        entry[2] = [n for n in entry[2] if n["id"] in by_id]
        for n in entry[2]:
            if n["type"] in ("SaveImage", "SaveImageAdvanced") and not keep_saves:
                keep.append((n, saves.get(n["id"]) or re.sub(r"^tutorials/\d+_", "", n["widgets_values"][0])))
    if len(keep) == 1:
        keep = [(keep[0][0], saves.get(keep[0][0]["id"]) or "Output")]
    save_group = []
    for n, prefix in keep:
        kind, extra = n["type"], [(f"extra{i}", v) for i, v in enumerate(n["widgets_values"][1:])]
        n["type"], n["widgets_values"] = "PreviewImage", []
        n["properties"]["Node name for S&R"] = "PreviewImage"
        n["outputs"] = [{"name": "images", "type": "IMAGE", "links": []}]
        g.api[str(n["id"])]["class_type"] = "PreviewImage"
        g.api[str(n["id"])]["inputs"] = {"images": g.api[str(n["id"])]["inputs"]["images"]}
        sv = g.node(kind, (n["pos"][0], n["pos"][1]), n["size"], [("filename_prefix", f"{folder}/{prefix}")] + extra, mode=2)
        sv["outputs"] = []
        if len(keep) == 1:
            titles.setdefault(n["id"], "")
        titles.setdefault(sv["id"], titles.get(n["id"]) if len(keep) == 1 else titles.get(n["id"]) or _label(n))
        names.setdefault(n["id"], "SAVE-Out" if len(keep) == 1 else f"SAVE-{prefix}")
        links.append(dict(src=n["id"], slot=0, dst=sv["id"], name="images", type="IMAGE"))
        save_group.append(sv)
    if save_group:
        order.append(["Save Image", G_LOOK, save_group])
    by_id = {n["id"]: n for n in g.nodes}
    home = {n["id"]: i for i, (_, _, m) in enumerate(order) for n in m}

    for l in links:
        l["node"] = by_id[l["src"]]

    # --- titles: ComfyUI's own name; a label only where the lesson has several of them, or it's a control
    count = {}
    for n in g.nodes:
        count[n["type"]] = count.get(n["type"], 0) + 1
    for n in g.nodes:
        if n["type"] == "MarkdownNote":
            _style(n, BLACK)
            continue
        label = titles.get(n["id"])
        if label is None and (count[n["type"]] > 1 or n["type"].startswith(("Primitive", "CustomCombo"))):
            label = _label(n)
        n["title"] = f"{display_name(n['type'])} - {label}" if label else display_name(n["type"])
        if str(n["id"]) in g.api:
            g.api[str(n["id"])]["_meta"]["title"] = n["title"]
        _style(n, _colour(n["type"]) if plan else COLORS.get(n["type"], RED))
    for n in g.nodes if plan else []:
        whose = n["type"] in PASSES_ON and n["id"] not in titles and _whose(links, n, count)
        if whose:
            n["title"] = f"{display_name(n['type'])} - {whose}"
            g.api[str(n["id"])]["_meta"]["title"] = n["title"]

    # --- rewire: a direct wire inside a group, Set and Get between groups
    for n in g.nodes:
        for i in n["inputs"]:
            i["link"] = None
        for o in n["outputs"]:
            o["links"] = []
    g.links.clear()
    sets, gets = {}, {}
    as_lists = SimpleNamespace(links=[[0, l["src"], l["slot"], l["dst"], 0, l["type"]] for l in links])     # every wire, also those that become Set and Get
    spot = {}       # where a node of a step ends up: its column, its place in it, how far down

    def near(a, b):
        """A plain wire is easy to follow to about the same height in the next column, or to the next node down; anything further goes by name."""
        if a not in spot or b not in spot:
            return True
        (c, r, y), (d, s, z) = spot[a], spot[b]
        return d - c == 1 and abs(y - z) < 500 or d == c and s - r == 1
    direct = {(l["src"], l["slot"]): home[l["src"]] == home[l["dst"]] for l in links}     # what one output feeds: all by wire, or all by name
    for l in links:
        direct[l["src"], l["slot"]] &= home[l["src"]] == home[l["dst"]]
    for _ in range(3 if plan else 0):       # names take room, which moves the nodes: a few rounds settle it
        ins, outs = {}, {}
        for l in links:
            if not direct[l["src"], l["slot"]]:
                ins.setdefault(l["dst"], set()).add((l["src"], l["slot"]))
                outs.setdefault(l["src"], set()).add(l["slot"])
        spot.clear()
        for _, color, members in order:
            if color == G_WORK:
                for c, col in enumerate(_columns(as_lists, [n for n in members if n["type"] != "MarkdownNote"], color, ins, outs)):
                    y = 0
                    for r, n in enumerate(col):
                        spot[n["id"]] = (c, r, y)
                        y += max(12 if n["flags"].get("collapsed") else _height(n), 46 * max(len(ins.get(n["id"], ())), len(outs.get(n["id"], ())))) + 90
        for l in links:
            direct[l["src"], l["slot"]] &= near(l["src"], l["dst"])
    for l in links:
        src, dst = by_id[l["src"]], by_id[l["dst"]]
        idx = next(i for i, s in enumerate(dst["inputs"]) if s["name"] == l["name"])
        if home[src["id"]] == home[dst["id"]] and direct[l["src"], l["slot"]]:
            g._ui_link(src, l["slot"], dst, idx, l["type"])
            continue
        key = (src["id"], l["slot"])
        t = src["outputs"][l["slot"]]["type"]
        if key not in sets:
            t = _true_type(links, src, l["slot"]) if plan else t
            name = names.get(key) or names.get(src["id"]) or (_step_name(g, src, l["slot"], t) if plan and src["id"] in spot else _set_name(src, t, count))
            taken = [s["widgets_values"][0] for s in sets.values()]
            if plan and name in taken:
                name = next(f"{name} {i}" for i in range(2, 99) if f"{name} {i}" not in taken)
            assert name not in taken, f"{folder}: {name} is set twice"
            sets[key] = s = g.set_(name, src, l["slot"], (0, 0))
            by_name = {"IMG": "IMAGE", "TEXT": "STRING"}.get(name.split("-")[0], name.split("-")[0])
            _style(s, WIRES.get(t) or (WIRES.get(by_name) if plan else WIRES["IMAGE"] if by_name == "IMAGE" else None) or RED)   # a switch passes on any type: go by the name
        name = sets[key]["widgets_values"][0]
        if (key, dst["id"]) not in gets:
            gets[key, dst["id"]] = gn = g.get(name, (0, 0))
            _style(gn, (sets[key]["color"], sets[key]["bgcolor"]))
        g._ui_link(gets[key, dst["id"]], 0, dst, idx, l["type"])

    # --- layout
    out_of, into = {}, {}
    for (sid, _), s in sets.items():
        out_of.setdefault(sid, []).append(s)
    for (_, did), gn in gets.items():
        into.setdefault(did, []).append(gn)
    plans = []
    for title, color, members in order:
        lifted = [n for n in members if n["type"] == "MarkdownNote" and (plan or n["title"] in LIFT)]
        body = [n for n in members if n not in lifted]
        look = color == G_LOOK
        pictures = [n for n in body if n["type"] in PICTURES]
        columns = []
        for n in sorted(body, key=lambda n: (n["pos"][0], n["pos"][1])):
            if columns and n["pos"][0] - columns[-1][0]["pos"][0] < 330:
                columns[-1].append(n)
            else:
                columns.append([n])
        if color == G_LOAD and all(len(c) == 1 for c in columns):   # loaders in a row: stack them
            columns = [[n for c in columns for n in c]]
        if plan:
            columns = _columns(as_lists, body, color, into, out_of)
        for col in columns:
            if not plan:
                col.sort(key=lambda n: n["pos"][1])
            for n in col:
                if n["type"] == "MarkdownNote":
                    n["size"] = [max(W, n["size"][0]), n["size"][1]]
                elif n["type"] == "Painter":
                    pass   # keep it large: you draw on it
                elif look and n in pictures:
                    n["size"] = [1468, 958] if len(pictures) == 1 else [900, 560] if len(pictures) > 3 else [1200, 958] if plan else [900, 600]
                elif n in pictures:
                    n["size"] = [max(W, n["size"][0]) if plan else W, max(n["size"][1], 340, REAL.get(n["type"], 0) if plan else 0)]
                elif plan and n["flags"].get("collapsed"):
                    n["size"] = [230, REAL.get(n["type"], 100)]
                elif plan:
                    n["size"] = [max(W, WIDE.get(n["type"], 0)), _height(n)]
                else:
                    n["size"] = [W, max(n["size"][1], 300 if n["type"] == "CLIPTextEncode" and not any(i["name"] == "text" and i["link"] for i in n["inputs"]) else 0)]
        plans.append((title, color, lifted, body, columns))

    def block(n):
        return (300 if n["type"] == "WN_RippleClip" else 0) + max(12 if n["flags"].get("collapsed") else n["size"][1], 46 * max(len(into.get(n["id"], ())), len(out_of.get(n["id"], ()))))
    height = max([1137] + [sum(block(n) + 80 for n in col) + 150 for *_, cols in plans for col in cols])     # WN_RippleClip grows with the clip it shows
    x = 0
    for title, color, lifted, body, columns in plans:
        x0, cx = x, x + 30
        for col in columns:
            left = 300 if any(n["id"] in into for n in col) else 0
            right = 290 if any(n["id"] in out_of for n in col) else 0
            free = height - 118 - 60 - sum(block(n) for n in col)
            gap = min(free / max(1, len(col) - 1), 90 if plan else 260) if len(col) > 1 else 0
            y = TOP + 118
            for n in col:
                n["pos"] = [cx + left, round(y)]
                for i, gn in enumerate(into.get(n["id"], ())):
                    gn["pos"], gn["size"] = [cx, round(y) + 28 + i * 46], [210, 34]
                for i, s in enumerate(out_of.get(n["id"], ())):
                    s["pos"], s["size"] = [cx + left + n["size"][0] + 50, round(y) + 28 + i * 46], [210, 34]
                y += block(n) + max(gap, 60)
            cx += left + max(n["size"][0] for n in col) + right + 60
        width = cx - 30 - x0
        g.groups = [b for b in g.groups if b.get("lesson")]
        g.groups.append({"id": len(g.groups) + 1, "title": title, "bounding": [x0, TOP, width, height], "color": color, "font_size": 24,
                         "flags": {}, "lesson": True})
        # the note above: what the lesson says about this step, then every node in it
        said = said_by.get(title) or "\n\n".join(re.sub(r"^\*\*[①②③④⑤⑥⑦⑧⑨] ", "**", n["widgets_values"][0]) for n in lifted)
        nodes = guide.guide_text([n for n in body if n["type"] != "MarkdownNote"], g.api, _info(), False)
        if plan and color == G_CONTROL:   # the rows' own notes say it all, and "nothing to change here" would be wrong
            nodes = ""
        nodes = nodes and nodes.replace("your CONTROL PANEL choices", "your choices").replace("the nodes above", "the nodes that use them")
        text = "\n\n".join(t for t in (said, nodes) if t)
        if title == "Save Image":
            text = ("**Off until you want it** (muted). Like the picture? Select **Save Image**, press **Ctrl+M** and Run again: with the seed "
                    f"fixed nothing is redrawn, the file goes to `output/{folder}/`.\n\n" + text)
        for n in lifted:
            g.nodes.remove(n)
        if text:
            note = g.node("MarkdownNote", (x0, TOP - note_h - 17), (width, note_h), [("text", text)], title="What these do")
            _style(note, BLACK)
        x += width + GAP
    for b in g.groups:
        b.pop("lesson", None)
    start["pos"], start["size"] = [-665 - 33, TOP + 30], [665, height - 30]
    return g


def _info():
    from wf import OBJECT_INFO
    return OBJECT_INFO


# ============================================================================
# Every other workflow in the same look
# ============================================================================

# What a node really needs in ComfyUI, measured as ComfyUI draws it (2026-12-31, new node design on): the sizes in the
# specs are often smaller, and it then covers the node below. CustomCombo grows with its options (_height).
REAL = json.loads((Path(__file__).parent / "heights.json").read_text())
WIDE = {"CreateBoundingBoxes": 640, "H3TrainGaussianSplat": 810, "GridLockNormalize": 800}   # a canvas that grows with its width; a node ComfyUI draws wider
WIRING = {"ComfySwitchNode", "ComfyMathExpression", "StringFormat", "RegexExtract", "RegexReplace", "StringReplace", "JsonExtractString", "GetImageSize"}
TALL = 1300        # a column is split past this
TEXTS = "Instructions and Libraries"
SECTIONS = {"What to make": "Prompt", "Ready-made prompts": "Prompt", "Let it write the prompt": "Prompt", "The whole picture": "Prompt",
            "Relight or create": "Picture and Model", "The model": "Picture and Model", "What's in it": "Prompt", "The light": "Light", "The re-render": "Re-render",
            "Your subject": "Subject", "The camera": "Camera",
            "Pick the shot": "Shot", "Which frame": "Shot", "Your product": "Your Product"}   # the other rows: Size and Seed


def _height(n):
    if n["type"] == "CustomCombo":
        options = len(n["widgets_values"]) - 2
        return 82 + 36 * options
    h = n["size"][1]
    if n["type"] == "PrimitiveStringMultiline":
        return h
    return max(h if n["type"] in ("LoadImage", "CreateBoundingBoxes", "PreviewAny") else 0, REAL.get(n["type"], h))


def _columns(g, body, color, into, out_of):
    """The nodes of one group in columns, none taller than TALL. A step is laid out in the order it runs, its wiring (switches,
    maths, text finding) folded up between the nodes that do the work; everything else keeps its reading order."""
    def room(n):
        ends = 46 * max(len(into.get(n["id"], ())), len(out_of.get(n["id"], ())))
        return max(12 if n["flags"].get("collapsed") else _height(n), ends) + 60

    def split(nodes, tall=TALL):
        cols, used = [], 0
        for n in nodes:
            if not cols or used + room(n) > tall:
                cols.append([])
                used = 0
            cols[-1].append(n)
            used += room(n)
        return cols

    if color == G_LOOK:
        pics = [n for n in body if n["type"] in PICTURES]
        if len(pics) <= 3:
            return [[n] for n in body]
        rest = split([n for n in body if n not in pics])
        pics = [pics[i:i + 2] for i in range(0, len(pics), 2)]     # many results: two by two
        return rest + pics if len(rest) == 1 else pics + rest
    if color != G_WORK:
        return split(sorted(body, key=lambda n: (n["pos"][1], n["pos"][0])))
    ids = {n["id"]: n for n in body}
    before = {i: set() for i in ids}
    for _, s, _, d, *_ in g.links:
        if s in ids and d in ids:
            before[d].add(s)
    level, open_ = {}, set()

    def depth(i):   # 0 wiring, 1 work, 2 wiring, 3 work, …
        if i not in level:
            open_.add(i)      # in case two feed each other: don't go round
            last = max((depth(b) for b in before[i] if b not in open_), default=-1)
            open_.discard(i)
            wiring = ids[i]["type"] in WIRING
            level[i] = max(last, 0) if wiring and last % 2 == 0 else last + 1 if wiring else (last + 1 if last % 2 == 0 else last + 2)
            if not wiring and last == -1:
                level[i] = 1
        return level[i]
    # inside a level of wiring: what feeds first
    chain = {}

    def steps(i):
        if i not in chain:
            chain[i] = 1
            chain[i] = 1 + max((steps(b) for b in before[i] if depth(b) == depth(i)), default=0)
        return chain[i]
    cols = []   # [nodes, is it a row of wiring that keeps its own columns]
    for lv in sorted({depth(i) for i in ids}):
        group = [n for n in body if level[n["id"]] == lv]
        group.sort(key=lambda n: (n["pos"][1], n["pos"][0]))
        if lv % 2:
            cols += [[c, False] for c in split(group)]
            continue
        for n in group:
            n["flags"] = dict(n["flags"], collapsed=True)
        if len(group) > 4:   # find → take → join: one column each, so the wires run left to right
            line = []       # switch after switch (one per model): one column, top to bottom
            for s in sorted({steps(n["id"]) for n in group}):
                same = [n for n in group if chain[n["id"]] == s]
                if len(same) == 1:
                    line += same
                    continue
                cols += [[c, True] for c in split(line)] + [[c, True] for c in split(same)]
                line = []
            cols += [[c, True] for c in split(line)]
        else:
            group.sort(key=lambda n: (steps(n["id"]), n["pos"][1]))
            cols.append([group, False])
    out = []    # what runs next stands below, as long as it fits
    for nodes, alone in cols:
        if out and not alone and not out[-1][1] and sum(room(n) for n in out[-1][0] + nodes) <= TALL:
            out[-1][0] += nodes
        else:
            out.append([list(nodes), alone])
    return [c for c, _ in out]


def _pretty(name, t):
    """The name of a house Set (FINAL_IMAGE) in the lessons' style (IMG-Final)."""
    prefix = PREFIX.get(t, t if t in WIRES else "MODEL" if "MODEL" in t or "REMOVAL" in t else "" if t == "*" else t.replace("COMFY_", "").title())
    words = [w for w in name.split("_") if w not in ({"IMG": ("IMAGE",), "TEXT": ("TEXT",)}.get(prefix, (prefix,)))]
    keep = {"VAE", "LORA", "MOSS", "LTX", "AE", "DOF", "PE", "MP", "SEEDVR2"}
    said = " ".join(w if w in keep else w.capitalize() for w in words) or "Main"
    return f"{prefix}-{said}" if prefix else said


def _reword(text, steps):
    """The specs' notes speak of the old layout (numbered steps, a bottom row, blue panels): say where things are now."""
    def one(m):
        num, rest = m.group(1), m.group(2)
        title = steps.get(num)
        if not title:
            return m.group(0)
        first = re.escape(title.split()[0].rstrip(":,"))
        return rest if re.match(first, rest, re.I) else f"{title}{' ' if rest[:1].isalnum() else ''}{' ' if rest[:1] in '→(' else ''}{rest}"
    text = re.sub(r"([①-⑨])–([①-⑨])", lambda m: f"{steps.get(m[1], m[1])} to {steps.get(m[2], m[2])}", text)
    text = re.sub(r"[①-⑨](?: [①-⑨])+", lambda m: ", ".join(steps.get(c, c) for c in m[0].split()), text)
    text = re.sub(r"([①-⑨]) ?(.?[^\n①-⑨]*)", one, text)
    for a, b in (("in the models row at the bottom", "in **Load the models**"), (", bottom row)", f", in **{TEXTS}**)"), ("(bottom row)", f"(in **{TEXTS}**)"), (", bottom row:", f", in **{TEXTS}**:"), ("(bottom row:", f"(in **{TEXTS}**:"),
                 ("**CONTROL PANEL**", "**Control**"), ("**FINISH PANEL**", "**Control · Lens and Film Look**"), ("CONTROL PANEL", "controls"),
                 ("FINISH PANEL", "lens and film controls"), (" (blue)", "")):
        text = text.replace(a, b)
    return text


# what you look at, draw on or load, and what writes a file: these stay in Look at it, its wiring gets a step of its own
KEEP_OUT = ("Save", "Preview", "VHS_VideoCombine", "VHS_LoadVideo", "MaskPreview", "ImageAndMaskPreview", "SAM3_TrackPreview", "H3PreviewGaussianSplat", "ImageCompare",
            "LoadImage", "LoadVideo", "LoadAudio", "CreateBoundingBoxes", "StudioLightRig", "MFM_MeshPicker", "WN_", "DepthPro2Save", "GridLockSaveAssets", "GNMVideoPreview", "GNMExportSummary")
NAMED = {"Prepare the subject": "What the model sees", "Read the picture": "The colours without the old light"}     # what a step's picture is
FAR = ("Wide establishing", "Top-down", "Aerial", "Building", "Interior", "Landscape", "Cityscape", "Matte painting", "Concept environment")   # a shallow focus makes these look like models on a table
LAZY = {"ComfySwitchNode": ("on_true", "on_false")}


def picture(g, src, slot, what):
    """A preview of src, as large as the look has room for."""
    n = g.node("PreviewImage", (0, 0), (900, 500), [], what=what)
    g.link(src, slot, n, "images")
    return n


FRAMES = ("GetVideoComponents", "VHS_LoadVideo", "EmptyLTXVLatentVideo", "MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo", "WanSCAILToVideo", "BerniniConditioning", "Video Slice",
          "EmptyMiniMaxH3LatentAV", "H3RenderSplatOrbit", "WN_RippleClip", "WN_RippleApply", "CreateCameraOrbit", "SAM3DBody_Render", "TPFaceMoves")


def is_clip(g, src):
    """Does this picture come from a video (many frames), not a still?"""
    seen, todo = set(), [str(src["id"])]
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        n = g.api[i]
        if n["class_type"] in FRAMES:
            return True
        if n["class_type"] not in ("ImageFromBatch", "GetImageSize", "TextGenerateV2"):     # one frame, its size, its description
            todo += [v[0] for v in n["inputs"].values() if isinstance(v, list)]
    return False


def small_clip(g, src, slot):
    """A small copy of a clip, light enough to preview."""
    n = g.node("ImageScaleToMaxDimension", (0, 0), (380, 110), [("upscale_method", "area"), ("largest_size", 640)], what="a small copy, to preview")
    g.link(src, slot, n, "image")
    return n


def always_runs(g, src, ends):
    """Is src needed for one of `ends` whatever the switches say? A preview makes its source run, so only these may have one."""
    seen = {}

    def needs(i):
        if i not in seen:
            seen[i] = False
            n = g.api[i]
            lazy = LAZY.get(n["class_type"], ())
            to = {k: v[0] for k, v in n["inputs"].items() if isinstance(v, list)}
            seen[i] = i == str(src["id"]) or any(needs(v) for k, v in to.items() if k not in lazy) or bool(lazy) and all(k in to and needs(to[k]) for k in lazy)
        return seen[i]
    return any(needs(str(e["id"])) for e in ends if str(e["id"]) in g.api)


def defocus_views(g, nodes, before, slot):
    """The depth and the focus of a Defocus step, to look at. Lazy: when it's off both show the picture `before` and the depth
    model stays asleep. Returns (new nodes, depth switch, focus switch)."""
    is_off = next(n for n in nodes if "is DEFOCUS Off" in (n.get("title") or ""))
    depth = next(n for n in nodes if n["type"].startswith("DepthPro2E"))
    focus = next(n for n in nodes if "FOCUS: the subject or the point" in (n.get("title") or ""))
    white = g.node("MaskToImage", (0, 0), (380, 60), [], what="the focus, white")
    g.link(focus, 0, white, "mask")
    views = []
    for src, what in ((depth, "the depth, or the picture when it's off"), (white, "the focus, or the picture when it's off")):
        sw = g.node("ComfySwitchNode", (0, 0), (360, 100), [("switch", True)], what=what)
        g.link(before, slot, sw, "on_true")
        g.link(src, 0, sw, "on_false")
        g.link(is_off, 2, sw, "switch", "BOOLEAN")
        views.append(sw)
    return [white, *views], *views


def off_when_far(g, nodes, shot):
    """DEFOCUS also counts as Off when the SHOT dropdown is on one of FAR."""
    far = [i for i, name in enumerate(shot["widgets_values"][2:]) if name in FAR]
    is_off = next(n for n in nodes if "is DEFOCUS Off" in (n.get("title") or ""))
    if not far:
        return
    is_off["inputs"].insert(1, {"name": "values.b", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "b", "link": None})
    is_off["inputs"][2].update(name="values.c", label="c")
    is_off["widgets_values"] = ["a == 0 or " + " or ".join(f"b == {i}" for i in far)]
    g.api[str(is_off["id"])]["inputs"]["expression"] = is_off["widgets_values"][0]
    is_off["title"] = "Math Expression - is DEFOCUS Off, or everything far away?"
    g.link(shot, 1, is_off, "values.b")


def is_loader(n):
    return n["type"] == "QwenImage21Cache" or "Load" in n["type"] and n["type"] not in ("LoadImage", "LoadImageMask", "LoadVideo", "LoadAudio", "VHS_LoadVideo", "GNMPlateLoader")


def sort_out(nodes):
    """A step's nodes as (loaders, long texts, the work). As in lessons 01 and 02, only the work stays in the step."""
    loaders = [n for n in nodes if is_loader(n)]
    texts = [n for n in nodes if n["type"] == "PrimitiveStringMultiline"]
    return loaders, texts, [n for n in nodes if n not in loaders and n not in texts and n["type"] != "MarkdownNote"]


def _open_steps(g, models, controls, texts, work, look, names):
    """Each step of the plan as its working nodes with a preview of what it made; the loaders go to Load the models. Changes the
    plan's parts in place."""
    g.flatten()
    by_key = {n["properties"].get("tp_key"): n for *_, m, _ in controls for n in m}
    result = [n for n in g.nodes if n["mode"] == 0 and _info().get(n["type"], {}).get("output_node")]
    found = []
    for p in work:
        loads = [n for n in p[2] if is_loader(n)]
        found += loads
        p[2] = [n for n in p[2] if n not in loads]
    if found:
        if not models:
            models.append(["Load the models", G_LOAD, [], ""])
        models[0][2] += found
    work[:] = [p for p in work if any(n["type"] != "MarkdownNote" for n in p[2])]
    home = {n["id"]: i for i, (*_, m, _) in enumerate(work) for n in m if n["type"] != "MarkdownNote"}

    title_of = [re.sub(r" \(.*?\)$|:.*$", "", p[0]) for p in work]
    for i, p in enumerate(work):
        members, said = p[2], p[3]
        out = [n for n in members if n["type"].startswith(KEEP_OUT)]
        body = [n for n in members if n["type"] != "MarkdownNote" and n not in out]
        for n in members:
            if n["type"] == "MarkdownNote":
                g.nodes.remove(n)
        p[0] = name = title_of[i]
        views, clips = [], []
        if any("is DEFOCUS Off" in (n.get("title") or "") for n in body) and not any("Video" in n["type"] for n in body):
            if by_key.get("SHOT"):
                off_when_far(g, body, by_key["SHOT"])
            last = next(n for n in body if "DEFOCUS Off = as it was" in (n.get("title") or ""))
            before = next((l[0], l[1]) for l in g.wires() if l[2] is last and l[3] == "on_true")
            extra, depth, focus = defocus_views(g, body, *before)
            body += extra
            views = [(depth, "Depth: bright is near"), (focus, "What is in focus: white is sharp")]
            names.update({(depth["id"], 0): "IMG-Depth", (focus["id"], 0): "IMG-Focus"})
            said += ("\n\n**Three pictures to check the blur**: the result; the **depth** (bright is near); **what is in focus** (white stays sharp). "
                     "With DEFOCUS off all three show the picture as it was, and nothing runs.")
        ids = {n["id"] for n in body}
        shown = {l[0]["id"] for l in g.wires() if l[2] in out and l[2]["type"] == "PreviewImage"}
        pics = []
        for src, slot, dst, _, t in g.wires():
            goes = src["id"] in ids and dst["id"] not in ids and dst not in out and src["type"] != "SeedVR2Preprocess"     # its frames are 5D: no preview can show them
            is_pic = t == "IMAGE" or names.get((src["id"], slot), "").startswith("IMG-")
            cheap = name in ("Defocus", "Film look")    # off, or quick: fine to run even where the result doesn't need them
            if goes and is_pic and home.get(dst["id"]) is not None and src["id"] not in shown:
                clip = is_clip(g, src)
                if not (cheap and not clip or always_runs(g, src, result)):
                    continue
                shown.add(src["id"])
                label = names.get((src["id"], slot), "").replace("IMG-", "")
                what = (NAMED.get(name) or ("As the model made it" if name.startswith(("Make", "Draw", "Paint", "Film", "Carry")) and any("Sampler" in n["type"] for n in body) else
                        f"After the {name.lower()}" if name in ("Upscale", "Defocus", "Film look", "Cutout") else label or "What comes out"))
                (clips if clip else pics).append((src, slot, what))
        new = [picture(g, s, slot, w) for s, slot, w in pics] + [picture(g, s, 0, w) for s, w in views]
        for src, slot, what in clips:
            small = small_clip(g, src, slot)
            body.append(small)
            n = g.node("PreviewAnimation", (0, 0), (900, 560), [("fps", 24.0)], what=what)
            g.link(small, 0, n, "images")
            new.append(n)
        for n in new:
            n["title"] = n["title"].replace(": ", " · ")
        p[2], p[3] = body + new + out, said
    # the wiring behind the result (sheets, labels, side by side) is a step too: Look at it holds only what you look at and what saves
    for k, p in enumerate(look):
        body = [n for n in p[2] if n["type"] != "MarkdownNote" and not n["type"].startswith(KEEP_OUT)]
        if len(body) >= 3:
            work.append(["Put it together" if not k else f"Put together: {p[0].lower()}", G_WORK, body, "Lays out what you see in **Look at it**."])
            p[2] = [n for n in p[2] if n not in body]


SAVES_IN = {"image-to-splat": "h3splat"}      # where the savers that take their name from a wire put it


def new_look(g, path):
    """The look for a workflow of blocks.house_workflow that doesn't have it yet (build.py calls this for every one)."""
    for n in g.nodes:       # VideoHelperSuite reads its settings by name: a list is read one place off in the browser
        if n["type"] == "VHS_LoadVideo" and isinstance(n["widgets_values"], list):
            keys = [k for k, v in g.api[str(n["id"])]["inputs"].items() if not isinstance(v, list)]
            n["widgets_values"] = dict(zip(keys, n["widgets_values"]), **{"choose video to upload": "image", "videopreview": {"hidden": False, "paused": False, "params": {}}})
    boxes = path.parts[-3].startswith("LondonWW")
    if not boxes and not any(b["title"].startswith("CONTROL PANEL") for b in g.groups):
        return g
    saves = [n["widgets_values"][0] for n in g.nodes if n["type"].startswith("Save") and "filename_prefix" in g.api.get(str(n["id"]), {}).get("inputs", {})]
    prefix = saves[-1] if saves else f"{SAVES_IN.get(path.parent.name, path.parent.name)}/result"
    if len(saves) > 1 and all("/" in s for s in saves):     # several files: name the folder they share
        shared = os.path.commonpath([os.path.dirname(s) for s in saves])
        prefix = f"{shared}/{prefix.removeprefix(shared + '/')}" if shared else prefix
        if shared:
            return house(g, prefix, topics=True, boxes=boxes, folder=shared)
    return house(g, prefix, topics=True, boxes=boxes)


def _by_colour(g, inside):
    """The plan of a LondonWW workflow: its blue groups are what you change, the grey ones the work, the green ones the result."""
    from wf import G_HOOD, G_RESULT
    colour = {b["title"]: b["color"] for b in g.groups}
    models, controls, work, look, named = [], [], [], [], [[], []]
    for title, members in inside:
        nodes = [n for n in members if n["type"] not in ("SetNode", "GetNode", "MarkdownNote")]
        notes = sorted((n for n in members if n["type"] == "MarkdownNote"), key=lambda n: n["pos"][1])
        said = "\n\n".join(n["widgets_values"][0] for n in notes)
        short = re.sub(r"^[①-⑨] ", "", title)
        if " · " in short and len(re.sub(r" \(.*?\)$", "", short)) > 34:      # a long title doesn't fit its group
            short = short.split(" · ")[0]
        if colour[title] == G_RESULT:
            names = [n for n in nodes if n["type"].startswith("Primitive")]     # SHOT, LOOK NAME, TAKE: you type them, so they are controls
            named[0] += names
            named[1] += [n for n in notes if names and "SHOT" in n["widgets_values"][0] and "TAKE" in n["widgets_values"][0]]
            notes = [n for n in notes if n not in named[1]]
            look.append(["Look at it" if not look else re.sub(r" \(.*?\)$", "", short), G_LOOK, [n for n in nodes if n not in names] + notes,
                         "\n\n".join(n["widgets_values"][0] for n in notes)])
        elif colour[title] == G_HOOD:
            loads = all("Load" in n["type"] or n["type"] in ("QwenImage21Cache", "PrimitiveFloat") for n in nodes)
            (models if loads else work).append(["Load the models" if loads else short, G_LOAD if loads else G_WORK, nodes + notes, said])
        else:
            for n in nodes:
                if n["type"] in WIRING:
                    n["flags"] = dict(n["flags"], collapsed=True)
            controls.append([f"Control · {re.sub(r' [(].*?[)]$', '', short)}", G_CONTROL, nodes + notes, said])
    if named[0]:
        controls.append(["Control · Names", G_CONTROL, named[0] + named[1], "\n\n".join(n["widgets_values"][0] for n in named[1])
                         or "What the files are called and the folder they go to. Use the **same SHOT** in every step."])
    # the work in the order it runs
    home = {n["id"]: i for i, p in enumerate(work) for n in p[2]}
    needs = {i: set() for i in range(len(work))}
    by_id = {n["id"]: n for n in g.nodes}
    setter = {n["widgets_values"][0]: n["id"] for n in g.nodes if n["type"] == "SetNode"}
    feeds = {}
    for l in g.links:
        feeds.setdefault(l[3], []).append(l[1])

    def behind(i, seen):
        for s in ([setter[by_id[i]["widgets_values"][0]]] if by_id[i]["type"] == "GetNode" else feeds.get(i, [])):
            if s not in seen:
                seen.add(s)
                behind(s, seen)
        return seen
    for nid, i in home.items():
        needs[i] |= {home[s] for s in behind(nid, set()) if s in home} - {i}
    order = sorted(range(len(work)), key=lambda i: (len(needs[i]), i))
    return models, controls, [], [work[i] for i in order], look


def house(g, prefix, topics=False, boxes=False, folder=None):
    """A workflow of blocks.image_workflow / house_workflow in the look of the tutorials. prefix: where it saves (film-still/still).
    topics: one Control group per row of the old panel, instead of the few of 1-create.
    boxes: LondonWW, whose groups are told apart by their colour."""
    folder, save = (folder, prefix.removeprefix(folder + "/")) if folder else prefix.rsplit("/", 1)
    by_title = lambda t: next((n for n in g.nodes if n["type"] == "MarkdownNote" and n.get("title") == t), None)
    start, built, nxt = by_title("START HERE"), by_title("How this was built"), by_title("Next →")

    inside = []
    for b in g.groups:
        x, y, w, h = b["bounding"]
        inside.append((b["title"], [n for n in g.nodes if x <= n["pos"][0] <= x + w and y <= n["pos"][1] <= y + h]))
    for t, m in [p for p in inside if p[0][2:3] == "…"]:      # "② … the scene contract" is the second half of ②
        next(p for p in inside if p[0][0] == t[0] and p[0][2:3] != "…")[1].extend(m)
        inside.remove((t, m))
    steps = {t[0]: re.sub(r" \(.*?\)$|:.*$", "", t[2:]) for t, _ in inside if t[0] in "①②③④⑤⑥⑦⑧⑨"}
    steps = {k: "Look at it" if v.startswith("Result") else v for k, v in steps.items()}

    if boxes:
        text = start["widgets_values"][0]
        text = re.sub(r"[①-⑨] (?=\*{0,2}(SHOT|SOURCE|CHANGE))", "", text)
        start["widgets_values"] = [text + "\n\n## Read it left to right\n-"]
        hood = by_title("Under the hood")
        if built and hood:
            built["widgets_values"] = [hood["widgets_values"][0] + "\n\n" + built["widgets_values"][0]]
            g.nodes.remove(hood)

    # the Set names, by where they come from
    by_id = {n["id"]: n for n in g.nodes}
    into = {l[3]: l for l in g.links}
    wants = {}
    for l in g.links:
        if by_id[l[1]]["type"] == "GetNode":
            wants.setdefault(by_id[l[1]]["widgets_values"][0], []).append(by_id[l[3]]["inputs"][l[4]]["type"])
    names = {}
    for n in g.nodes:
        if n["type"] == "SetNode":
            name, l = n["widgets_values"][0], into[n["id"]]
            t = by_id[l[1]]["outputs"][l[2]]["type"]
            if t == "*":
                t = next((w for w in wants.get(name, []) if w != "*"), "IMAGE" if "IMAGE" in name else "*")
            said = _pretty(name, t)
            if said.endswith("-Main") and "Load" in by_id[l[1]]["type"]:   # the model's own files: say which model, as 01 does
                file = str(by_id[l[1]]["widgets_values"][0]).rsplit("/", 1)[-1].lower()
                said = next((said[:-4] + label for key, label in FAMILY if key in file), said)
            names.setdefault((l[1], l[2]), said)
    for k, v in list(names.items()):   # two that end up the same: say which
        if list(names.values()).count(v) > 1:
            names[k] = f"{v} {k[0]}"

    # the plan
    models, controls, texts, work, look = [], [], [], [], []
    if boxes:
        models, controls, texts, work, look = _by_colour(g, inside)
        for p in models + controls + work + look:
            p[3] = _reword(p[3], steps)
    for title, members in [] if boxes else inside:
        nodes = [n for n in members if n["type"] not in ("SetNode", "GetNode", "MarkdownNote")]
        notes = sorted((n for n in members if n["type"] == "MarkdownNote"), key=lambda n: n["pos"][1])
        said = _reword("\n\n".join(n["widgets_values"][0] for n in notes), steps)
        if title.startswith("Models"):
            models.append(["Load the models", G_LOAD, nodes + notes, said])
        elif title.startswith(("CONTROL PANEL", "FINISH PANEL")):
            rows, before = {}, None
            for n in sorted(nodes, key=lambda n: n["pos"][1]):
                row = [m for m in notes if m["pos"][1] <= n["pos"][1] + 5][-1]
                section = "Lens and Film Look" if title.startswith("FINISH") else SECTIONS.get(row["title"], "Size and Seed")
                if topics and not title.startswith("FINISH"):
                    section = before if row["title"].startswith("Let it write") and before else re.sub(r" \(.*?\)$", "", row["title"])
                    before = section
                rows.setdefault(section, []).append((row, n))
            used = {id(r) for s in rows.values() for r, _ in s}
            alone = [n for n in notes if id(n) not in used]     # a note with no controls of its own (Length): goes with the ones above it
            for section, pairs in rows.items():
                mine = list({id(r): r for r, _ in pairs}.values())
                mine += [n for n in alone if max((r for s in rows.values() for r, _ in s if r["pos"][1] <= n["pos"][1]), key=lambda r: r["pos"][1], default=None) is mine[-1]]
                said = "\n\n".join(f"### {r['title']}\n{_reword(r['widgets_values'][0], steps)}" for r in mine)
                controls.append([f"Control · {section}", G_CONTROL, [n for _, n in pairs] + mine, said])
        elif title[0] in steps:
            if steps[title[0]] == "Look at it":
                look.append(["Look at it", G_LOOK, nodes + notes, said or ("Your picture, and the same one before and after (drag the line)." if any(n["type"] == "ImageCompare" for n in nodes) else "Your picture.")])
            else:
                work.append([title[2:], G_WORK, nodes + notes, said])
        else:
            texts.append([TEXTS, G_CONTROL, nodes + notes, "What the helper is told, and the words behind every dropdown. **Edit them to make them yours**: "
                          "each line is `NAME · Choice:: words`. Add a line, then type its Choice into the empty option of that dropdown."])
    writes = [n for n in g.nodes if n["type"].startswith(("Save", "VHS_VideoCombine", "DepthPro2Save", "GridLockSave", "WN_SaveVideo", "H3Train", "H3Finetune")) and n["mode"] == 0]
    looked = {n["id"] for *_, m, _ in look for n in m}
    keep_saves = any(n["type"] not in ("SaveImage", "SaveImageAdvanced") or n["id"] not in looked for n in writes) or len(writes) > 3 or any(isinstance(g.api[str(n["id"])]["inputs"].get("filename_prefix"), list) for n in writes) or any(n["type"] in FRAMES for n in g.nodes)
    if keep_saves and topics:
        for p in look:
            p[3] += f"\n\n**Saved by itself** in `output/{folder}/`, every Run."
    result = next((n for *_, m, _ in look for n in m if n["type"].startswith("SaveImage")), None)
    _open_steps(g, models, controls, texts, work, look, names)
    models, texts, controls = ([p for p in part if any(n["type"] != "MarkdownNote" for n in p[2])] for part in (models, texts, controls))
    plan = models + controls + texts + work + look

    # START HERE: what each group is, in order; how it was built stays, at the end
    text = start["widgets_values"][0]
    lines = ["1. **Load the models**: nothing to change."] if models else []
    if controls:
        lines.append(f"{len(lines) + 1}. **Control**: everything you change. " + ", ".join(c[0].split(" · ")[1] for c in controls) + ".")
    if texts:
        lines.append(f"{len(lines) + 1}. **{TEXTS}**: what the helper and the dropdowns say.")
    lines.append(f"{len(lines) + 1}. " + " → ".join(f"**{re.sub(r':.*$', '', w[0])}**" for w in work) + ": the work, in the order it runs."
                 + " What each step made is previewed in it.")
    lines.append(f"{len(lines) + 1}. **Look at it**" + (f": the result, saved in `output/{folder}/`." if keep_saves else
                                                        f", then **Save Image**: off until you want to keep one (`output/{folder}/`)."))
    text = re.sub(r"## Read it left to right\n.*?(?=\n\n|\Z)", lambda m: "## Read it left to right\n" + "\n".join(lines), text, count=1, flags=re.S)
    text = _reword(text, steps)
    if built:
        text += "\n\n" + _reword(built["widgets_values"][0], steps)
    start["widgets_values"] = [text]
    for n in (built, nxt):   # the lessons have no Next note either
        if n:
            g.nodes.remove(n)
    kept = {n["id"]: n["widgets_values"][0].removeprefix(folder + "/") for n in writes if n["type"].startswith("SaveImage")} if topics else {}
    if result:
        kept[result["id"]] = save if not topics else kept[result["id"]]
    seen = {}       # a group's title is also its note's key
    for p in plan:
        seen[p[0]] = seen.get(p[0], 0) + 1
        p[0] += f" {seen[p[0]]}" if seen[p[0]] > 1 else ""
    return restyle(g, folder, names=names, saves=kept, plan=plan, note_h=560, keep_saves=keep_saves)
