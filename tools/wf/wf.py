"""Workflow builder library: write ComfyUI workflows as Python, get the UI file (for the sidebar) and the API
prompt (for `make try`) from the same description.

House style (see blocks.py for the shared parts):
- Left → right: START HERE, the CONTROL PANEL (every green node the user changes), then the numbered steps ① ② ③ in
  the order they run, then the Result. What never needs changing (model loaders, long texts) sits in a row below.
- Nodes keep ComfyUI's own name, followed by what they do: `Load Diffusion Model - loads FLUX 3 Klein` (`what=`).
- Controls feed named Set nodes (KJNodes); the steps read them with Get nodes, so no wire crosses between groups.
  Set/Get are frontend-only: in the API prompt they become direct links.
"""
import json
import math
import sys
import uuid
from pathlib import Path

from families import LOADERS, MODEL_FILE, place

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
    def __init__(self, spread=1.3):
        """spread: every position is multiplied by it, so the gaps between nodes grow (sizes stay): 1.3 = more room to pick them."""
        self.spread = spread
        self.nodes, self.links, self.groups, self.api = [], [], [], {}
        self.next_id = 1
        self.named = {}  # Set name -> (source node, slot, type)
        self.set_names = {}  # (node id, slot) -> Set name, once flatten() has made plain wires of them

    def node(self, type_, pos, size, widgets=(), title=None, style=None, models=None, sockets=None, collapsed=False, mode=0,
             what=None, key=None):
        """widgets: [(name, value)] in widget order; control_after_generate entries are UI-only.
        mode 2 = muted (shown, not run: left out of the API prompt), 4 = bypassed (what goes in comes out; the caller points
        g.named at the node before it).
        what: titles the node `<ComfyUI's name> - <what>`. key: the control's name for `make try SET='KEY=value'`."""
        info = OBJECT_INFO.get(type_)
        # model files live in family subfolders (families.py): the loader widget and the download entry say where
        if type_ in LOADERS:
            widgets = [(k, place(v, LOADERS[type_]) if isinstance(v, str) and MODEL_FILE.search(v) else v) for k, v in widgets]
        if models:
            models = [dict(m, name=place(m["name"], m["directory"])) for m in models]
        nid = self.next_id
        self.next_id += 1
        if what:
            title = f"{display_name(type_)} - {what}"
            label = what.split(":", 1)[0]
            if key is None and style is USER and ":" in what and label.isupper():  # a green "KEY: ..." node is a control
                key = label.replace(" ", "_")
        n = {"id": nid, "type": type_, "pos": [round(pos[0] * self.spread), round(pos[1] * self.spread)], "size": list(size), "flags": {"collapsed": True} if collapsed else {},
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
        # LOAD_3D (the 3D viewer in Save/Preview 3D) and BOUNDING_BOXES (the box editor) are widgets the frontend draws, not sockets
        if sockets is not None:
            n["inputs"] = [dict(s, link=None) for s in sockets]
        elif info:
            for section in ("required", "optional"):
                for name, spec in info["input"].get(section, {}).items():
                    t = spec[0]
                    opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                    if (isinstance(t, str) and t not in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "LOAD_3D", "BOUNDING_BOXES", "COLOR") and not t.startswith("COMFY_DYNAMICCOMBO")
                            and not (opts.get("socketless") and not opts.get("forceInput"))) or (isinstance(t, str) and opts.get("forceInput")):
                        s = {"name": name, "type": "*" if t.startswith("COMFY_MATCHTYPE") else t, "link": None}
                        if section == "optional":
                            s["shape"] = 7
                        n["inputs"].append(s)
        if info:
            for t, name in zip(info["output"], info["output_name"]):
                n["outputs"].append({"name": name, "type": "*" if t.startswith("COMFY_MATCHTYPE") else t, "links": []})
        if key:
            n["properties"]["tp_key"] = key
        self.nodes.append(n)
        if type_ not in ("MarkdownNote", "SetNode", "GetNode") and mode == 0:
            self.api[str(nid)] = {"class_type": type_, "inputs": {k: {"__value__": v} if isinstance(v, list) else v  # a bare list would read as a link
                                                                    for k, v in widgets if k != "control_after_generate"},
                                  "_meta": {"title": title or type_}}
            if key:
                self.api[str(nid)]["_meta"]["key"] = key
        return n

    def note(self, pos, size, text, title=None):
        return self.node("MarkdownNote", pos, size, [("text", text)], title=title, style=NOTE)

    def control(self, key, type_, pos, size, widgets, what, sets=None, set_pos=None):
        """A green control titled `<ComfyUI's name> - KEY: what`, with its Set node(s) to the right.
        sets: [(Set name, output slot)], default [(key, 0)]; they stack 50 apart from set_pos (default: right of the node)."""
        n = self.node(type_, pos, size, widgets, what=f"{key.replace('_', ' ')}: {what}", style=USER, key=key)
        sx, sy = set_pos or (pos[0] + size[0] + 30, pos[1] + 10)
        made = [self.set_(name, n, slot, (sx, sy + i * 50)) for i, (name, slot) in enumerate(sets or [(key, 0)])]
        return n, made

    def bottom(self, nodes=None):
        """The lowest edge of the given nodes (default: all), in layout units (before spread)."""
        return max(n["pos"][1] / self.spread + (30 if n["flags"].get("collapsed") else n["size"][1]) for n in (nodes or self.nodes))

    def right(self, nodes=None):
        """The rightmost edge of the given nodes (default: all), in layout units (before spread)."""
        return max(n["pos"][0] / self.spread + n["size"][0] for n in (nodes or self.nodes))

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
            src, slot, _ = self.named[src["widgets_values"][0]]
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

    # --- changing what is already wired

    def _rebuild(self, links):
        """Replaces every link: [(source node, slot, target node, input name, type)]."""
        for n in self.nodes:
            for i in n["inputs"]:
                i["link"] = None
            for o in n["outputs"]:
                o["links"] = []
        self.links.clear()
        for src, slot, dst, name, t in links:
            self._ui_link(src, slot, dst, next(i for i, s in enumerate(dst["inputs"]) if s["name"] == name), t)

    def wires(self):
        """The links as [(source node, slot, target node, input name, type)]."""
        by_id = {n["id"]: n for n in self.nodes}
        assert all(l[1] in by_id and l[3] in by_id for l in self.links), [l for l in self.links if l[1] not in by_id or l[3] not in by_id]
        return [(by_id[o], s, by_id[d], by_id[d]["inputs"][i]["name"], t) for _, o, s, d, i, t in self.links]

    def flatten(self):
        """Set and Get nodes become plain wires (a Get may name something whose Set is already gone). Returns {(node id, slot): Set name}."""
        names = {(src["id"], slot): name for name, (src, slot, _) in self.named.items()}
        links = []
        for src, slot, dst, name, t in self.wires():
            if dst["type"] == "SetNode":
                continue
            if src["type"] == "GetNode":
                src, slot, _ = self.named[src["widgets_values"][0]]
            links.append((src, slot, dst, name, t))
        self.nodes[:] = [n for n in self.nodes if n["type"] not in ("SetNode", "GetNode")]
        self._rebuild(links)
        self.set_names.update(names)
        return self.set_names

    def rewire(self, src, slot, dst, name):
        """dst's input `name` now comes from src instead."""
        self._rebuild([l for l in self.wires() if not (l[2] is dst and l[3] == name)] + [(src, slot, dst, name, src["outputs"][slot]["type"])])
        self.api[str(dst["id"])]["inputs"][name] = [str(src["id"]), slot]

    def prune(self, nodes, outputs):
        """Of `nodes`, removes those that none of `outputs` needs (a loader only the old helper used). Returns what's left."""
        need, todo = set(), [n["id"] for n in outputs]
        wires = self.wires()
        while todo:
            i = todo.pop()
            if i not in need:
                need.add(i)
                todo += [l[0]["id"] for l in wires if l[2]["id"] == i]
        gone = {n["id"] for n in nodes if n["id"] not in need and n["type"] != "MarkdownNote"}
        self.nodes[:] = [n for n in self.nodes if n["id"] not in gone]
        self._rebuild([l for l in wires if l[0]["id"] not in gone and l[2]["id"] not in gone])
        for i in gone:
            self.api.pop(str(i), None)
        return [n for n in nodes if n["id"] not in gone]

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


def display_name(type_):
    """The name ComfyUI shows for a node type (its search name), e.g. UNETLoader -> Load Diffusion Model."""
    return (OBJECT_INFO.get(type_) or {}).get("display_name") or type_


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
            if i.get("link") is None and i.get("shape") != 7 and "widget" not in i and not i["name"].startswith("values."):
                problems.append(f"{n['type']} #{n['id']}: input {i['name']} not connected")
    set_names = [n["widgets_values"][0] for n in w["nodes"] if n["type"] == "SetNode"]
    sets = set(set_names)
    for name in sorted({x for x in set_names if set_names.count(x) > 1}):
        problems.append(f"Set_{name} is set more than once (each Get would pick a different one)")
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
