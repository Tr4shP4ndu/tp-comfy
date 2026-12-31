"""The look of the tutorials, copied from the two lessons made by hand in ComfyUI (01 Your first image, 04 Controls):

    START HERE | Load the models | … the steps … | Look at it | Save Image (off)

- one black note above each group; every group starts at the same height and is equally tall;
- collapsed Set/Get nodes named TYPE-Name (MODEL-Flux3, CLIP-Positive, IMG-Out) carry every value between groups;
- the colour of a node says what it does (COLORS), the colour of a Set/Get what it carries (WIRES);
- the picture is previewed large; Save Image is a group of its own, muted until you want to keep something.

A lesson is still written with Graph (tutorials.py); restyle() moves it into this look. The API prompt only changes where
Save Image becomes Preview Image, because Set/Get exist in the browser only."""
import re

import guide
from wf import KJ, display_name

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
PICTURES = ("PreviewImage", "SaveImage", "ImageCompare", "SaveVideo", "ImageCompositor")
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
    """TYPE-Name, the way 01 and 04 name them: MODEL-Flux3, CLIP-Positive, IMG-Out, Seed."""
    prefix = PREFIX.get(t, t if t in WIRES else "MODEL")
    file = next((v for v in n["widgets_values"][:1] if isinstance(v, str)), "").rsplit("/", 1)[-1].lower() if "Load" in n["type"] else ""
    name = next((label for key, label in FAMILY if key in file), None) if n["type"] != "LoadImage" else None
    if name and "fp8_e4m3fn" in n["widgets_values"]:
        name += "-fp8"
    if not name and count[n["type"]] == 1:
        name = {"CLIPTextEncode": "Positive", "ConditioningZeroOut": "Negative", "VAEDecode": "Out", "LoadImage": "Input", "LoraLoaderModelOnly": "Lora",
                "EmptyFlux2LatentImage": "Canvas", "VAEEncode": "Input"}.get(n["type"])
    name = name or _label(n) or display_name(n["type"])
    return f"{prefix}-{name}" if prefix else name


def _style(n, colors):
    n["color"], n["bgcolor"] = colors


def restyle(g, folder, names=None, titles=None, groups=None, saves=None):
    """folder: the lesson's folder in output/. names: {node id: Set name}, titles: {node id: label}, groups: {old: new title},
    saves: {node id: file prefix}; ids are the ones the lesson's nodes were made with."""
    names, titles, groups, saves = dict(names or {}), dict(titles or {}), groups or {}, saves or {}
    g.spread, g.strict = 1.0, True
    start = next(n for n in g.nodes if n.get("title") == "START HERE")

    # --- which group each node is in; the models come first
    boxes = []
    for b in g.groups:
        x, y, w, h = b["bounding"]
        boxes.append((b, [n for n in g.nodes if x <= n["pos"][0] <= x + w and y <= n["pos"][1] <= y + h]))
    models = [(b, m) for b, m in boxes if b["title"].startswith(("Models", "① Load the models"))]
    rest = [(b, m) for b, m in boxes if (b, m) not in models]
    order = [["Load the models", G_LOAD, [n for _, m in models for n in m]]]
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
            if n["type"] == "SaveImage":
                keep.append((n, saves.get(n["id"]) or re.sub(r"^tutorials/\d+_", "", n["widgets_values"][0])))
    if len(keep) == 1:
        keep = [(keep[0][0], saves.get(keep[0][0]["id"]) or "Output")]
    save_group = []
    for n, prefix in keep:
        n["type"], n["widgets_values"] = "PreviewImage", []
        n["properties"]["Node name for S&R"] = "PreviewImage"
        n["outputs"] = [{"name": "images", "type": "IMAGE", "links": []}]
        g.api[str(n["id"])]["class_type"] = "PreviewImage"
        g.api[str(n["id"])]["inputs"].pop("filename_prefix", None)
        sv = g.node("SaveImage", (n["pos"][0], n["pos"][1]), n["size"], [("filename_prefix", f"{folder}/{prefix}")], mode=2)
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
        _style(n, COLORS.get(n["type"], RED))

    # --- rewire: a direct wire inside a group, Set and Get between groups
    for n in g.nodes:
        for i in n["inputs"]:
            i["link"] = None
        for o in n["outputs"]:
            o["links"] = []
    g.links.clear()
    sets, gets = {}, {}
    for l in links:
        src, dst = by_id[l["src"]], by_id[l["dst"]]
        idx = next(i for i, s in enumerate(dst["inputs"]) if s["name"] == l["name"])
        if home[src["id"]] == home[dst["id"]]:
            g._ui_link(src, l["slot"], dst, idx, l["type"])
            continue
        key = (src["id"], l["slot"])
        t = src["outputs"][l["slot"]]["type"]
        if key not in sets:
            name = names.get(key) or names.get(src["id"]) or _set_name(src, t, count)
            assert name not in [s["widgets_values"][0] for s in sets.values()], f"{folder}: {name} is set twice"
            sets[key] = s = g.set_(name, src, l["slot"], (0, 0))
            _style(s, WIRES.get(t) or (WIRES["IMAGE"] if name.startswith("IMG-") else RED))   # a switch passes on any type: go by the name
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
        lifted = [n for n in members if n["type"] == "MarkdownNote" and n["title"] in LIFT]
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
        for col in columns:
            col.sort(key=lambda n: n["pos"][1])
            for n in col:
                if n["type"] == "MarkdownNote":
                    n["size"] = [max(W, n["size"][0]), n["size"][1]]
                elif n["type"] == "Painter":
                    pass   # keep it large: you draw on it
                elif look and n in pictures:
                    n["size"] = [1468, 958] if len(pictures) == 1 else [900, 600]
                elif n in pictures:
                    n["size"] = [W, max(n["size"][1], 340)]
                else:
                    n["size"] = [W, max(n["size"][1], 300 if n["type"] == "CLIPTextEncode" and not any(i["name"] == "text" and i["link"] for i in n["inputs"]) else 0)]
        plans.append((title, color, lifted, body, columns))

    def block(n):
        return max(n["size"][1], 46 * max(len(into.get(n["id"], ())), len(out_of.get(n["id"], ()))))
    height = max([1137] + [sum(block(n) + 80 for n in col) + 150 for *_, cols in plans for col in cols])
    x = 0
    for title, color, lifted, body, columns in plans:
        x0, cx = x, x + 30
        for col in columns:
            left = 300 if any(n["id"] in into for n in col) else 0
            right = 290 if any(n["id"] in out_of for n in col) else 0
            free = height - 118 - 60 - sum(block(n) for n in col)
            gap = min(free / max(1, len(col) - 1), 260) if len(col) > 1 else 0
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
        said = "\n\n".join(re.sub(r"^\*\*[①②③④⑤⑥⑦⑧⑨] ", "**", n["widgets_values"][0]) for n in lifted)
        nodes = guide.guide_text([n for n in body if n["type"] != "MarkdownNote"], g.api, _info(), False)
        nodes = nodes and nodes.replace("your CONTROL PANEL choices", "your choices").replace("the nodes above", "the nodes that use them")
        text = "\n\n".join(t for t in (said, nodes) if t)
        if title == "Save Image":
            text = ("**Off until you want it** (muted). Like the picture? Select **Save Image**, press **Ctrl+M** and Run again: with the seed "
                    f"fixed nothing is redrawn, the file goes to `output/{folder}/`.\n\n" + text)
        for n in lifted:
            g.nodes.remove(n)
        if text:
            note = g.node("MarkdownNote", (x0, TOP - NOTE_H - 17), (width, NOTE_H), [("text", text)], title="What these do")
            _style(note, BLACK)
        x += width + GAP
    for b in g.groups:
        b.pop("lesson", None)
    start["pos"], start["size"] = [-665 - 33, TOP + 30], [665, height - 30]
    return g


def _info():
    from wf import OBJECT_INFO
    return OBJECT_INFO
