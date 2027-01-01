"""The "Nodes in this step" notes: under every numbered step (① ② ③ …) and the models row, a note that lists the
step's nodes in the order they run, what each does, what to change and why, and the values this workflow uses.

build.py calls add_node_guides() on every workflow after it's built; the text comes from glossary.py, so one edit
there updates every workflow.
"""
import math

from glossary import GLOSSARY, PLUMBING, SKIP

NUM = "①②③④⑤⑥⑦⑧⑨"
NOTE = {"color": "#432", "bgcolor": "#653"}
TITLE = "Nodes in this step"
INTRO = "In the order they run. *Change* says what's worth touching and what it does; *here* is this workflow's value."


def _fmt(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, str):
        v = v.rsplit(".", 1)[0] if v.endswith((".safetensors", ".pt", ".pth")) else v
        return v if len(v) <= 48 else v[:45] + "…"
    return str(v)


def _display(n, object_info):
    return (object_info.get(n["type"]) or {}).get("display_name") or n["type"]


def guide_text(members, api, object_info, models_row=False):
    """The note for one group: its nodes, de-duplicated by type, in left → right, top → bottom order."""
    seen, lines, wiring = {}, [], {}
    for n in sorted(members, key=lambda n: (round(n["pos"][0] / 200), n["pos"][1])):
        t = n["type"]
        if t in SKIP:
            continue
        if t in PLUMBING:
            wiring[PLUMBING[t]] = wiring.get(PLUMBING[t], 0) + 1
            continue
        if t in seen:
            seen[t]["count"] += 1
            continue
        entry = GLOSSARY.get(t)
        info = object_info.get(t) or {}
        if entry:
            does, change, show = (list(entry) + [[]])[:3]
        else:
            does, change, show = (info.get("description") or "").split(". ")[0].strip() or "—", "", []
        values = (api.get(str(n["id"])) or {}).get("inputs", {})
        here = [f"{k.replace('_', ' ')} {_fmt(values[k])}" for k in show if k in values and not isinstance(values[k], list)]
        seen[t] = {"count": 1, "name": _display(n, object_info), "does": does, "change": change, "here": here}
    for s in seen.values():
        times = f" ×{s['count']}" if s["count"] > 1 else ""
        line = f"- **{s['name']}**{times}: {s['does']}"
        if s["change"]:
            line += f" *Change:* {s['change']}"
        if s["here"]:
            line += f" *Here:* {' · '.join(s['here'])}."
        lines.append(line)
    if wiring:
        parts = ", ".join(f"{k} ×{v}" if v > 1 else k for k, v in wiring.items())
        lines.append(f"- *Wiring* ({parts}): routes your CONTROL PANEL choices to the nodes above. Nothing to change here; "
                     "Lesson 02 shows how switches work.")
    if not lines:
        return None
    head = ("These load the model files once. Folders follow the model family (`flux/…`, `ltx/…`), "
            "like `data/models/diffusion_models/flux/` on disk." if models_row else INTRO)
    return f"{head}\n\n" + "\n".join(lines)


def _height(text, width):
    chars = max(40, int((width - 40) / 7.2))
    rows = sum(max(1, math.ceil(len(line) / chars)) for line in text.splitlines())
    return 60 + rows * 21


def _box(n):
    x, y = n["pos"]
    return x, y - 30, x + n["size"][0], y + (0 if n["flags"].get("collapsed") else n["size"][1])


def _hits(r, w, skip_group, skip_ids):
    """The top edge of everything the rectangle r overlaps (None if nothing does)."""
    x0, y0, x1, y1 = r
    tops = []
    for n in w["nodes"]:
        b = _box(n)
        if n["id"] not in skip_ids and x0 < b[2] and b[0] < x1 and y0 < b[3] and b[1] < y1:
            tops.append(b[1])
    for g in w["groups"]:
        gx, gy, gw, gh = g["bounding"]
        if g is not skip_group and x0 < gx + gw and gx < x1 and y0 < gy + gh and gy < y1:
            tops.append(gy)
    return min(tops) if tops else None


def _inside(n, g):
    gx, gy, gw, gh = g["bounding"]
    return gx <= n["pos"][0] <= gx + gw and gy <= n["pos"][1] <= gy + gh


def _push_down(w, cut, dy):
    """Moves every group that starts below `cut` (with its nodes) and every loose node below it down by dy."""
    below = [g for g in w["groups"] if g["bounding"][1] >= cut]
    moved = set()
    for g in below:
        for n in w["nodes"]:
            if n["id"] not in moved and _inside(n, g):
                n["pos"][1] += dy
                moved.add(n["id"])
        g["bounding"][1] += dy
    for n in w["nodes"]:
        if n["id"] not in moved and n["pos"][1] - 30 >= cut and not any(_inside(n, g) for g in w["groups"]):
            n["pos"][1] += dy


def add_node_guides(w, api, object_info):
    """Adds a note under each numbered step and each models row, grows the group around it. Returns the count."""
    added = 0
    next_id = max(n["id"] for n in w["nodes"]) + 1
    for g in list(w["groups"]):
        title = g["title"] or ""
        models_row = title.startswith("Models")
        if not (title[:1] in NUM or models_row):
            continue
        gx, gy, gw, gh = g["bounding"]
        members = [n for n in w["nodes"] if gx <= n["pos"][0] <= gx + gw and gy <= n["pos"][1] <= gy + gh]
        if any(n.get("title") == TITLE for n in members):
            continue
        text = guide_text(members, api, object_info, models_row)
        if not text:
            continue
        width = min(max(560, gw - 60), 1000)
        bottom = max(n["pos"][1] + (0 if n["flags"].get("collapsed") else n["size"][1]) for n in members)
        x, y = gx + 30, bottom + 50
        h = min(_height(text, width), 900)   # a Markdown note scrolls past that
        ids = {n["id"] for n in members}
        for _ in range(6):   # make room: push what's below further down
            top = _hits((x - 30, y - 30, x + width + 30, y + h + 90), w, g, ids)
            if top is None:
                break
            if top <= y - 30:   # something beside the step, not below it: no room to make
                break
            _push_down(w, top, (y + h + 120) - top)
        if _hits((x - 30, y - 30, x + width + 30, y + h + 30), w, g, ids) is not None:
            print(f"      (no room for '{TITLE}' under {title})")
            continue
        w["nodes"].append({"id": next_id, "type": "MarkdownNote", "pos": [x, y], "size": [width, h], "flags": {},
                           "order": next_id, "mode": 0, "inputs": [], "outputs": [], "properties": {},
                           "widgets_values": [text], "title": TITLE, **NOTE})
        next_id += 1
        g["bounding"] = [gx, gy, max(gw, width + 60), (y + h + 30) - gy]
        added += 1
    w["last_node_id"] = next_id - 1
    return added


def write_nodes_md(path, object_info, workflows_dir):
    """docs/NODES.md: every glossary entry, by section (as in glossary.py), with the workflows that use it."""
    import collections
    import json
    import re
    from pathlib import Path
    from glossary import GLOSSARY, PLUMBING
    src = (Path(__file__).parent / "glossary.py").read_text()
    section, order = "Other", []
    for line in src.splitlines():
        m = re.match(r"\s*# --- (.+?) -{3,}", line)
        if m:
            section = m.group(1)
        m = re.match(r'\s{4}"(\w+)": \(', line)
        if m and m.group(1) in GLOSSARY:
            order.append((section, m.group(1)))
    used = collections.defaultdict(set)
    for f in sorted(Path(workflows_dir).rglob("*.json")):
        if "assets" in f.parts:
            continue
        try:
            w = json.loads(f.read_text())
            nodes = w.get("nodes", []) + [n for b in (w.get("definitions") or {}).get("subgraphs", []) for n in b["nodes"]]
        except (ValueError, AttributeError):
            continue
        for n in nodes:
            used[n.get("type")].add(f.parent.relative_to(workflows_dir).as_posix())
    out = ["# Nodes: what each one does and when you'd change it", "",
           "Generated by `tools/wf/build.py` from `tools/wf/glossary.py`, the same text as the **Nodes in this step** notes inside the workflows. "
           "*Used in* counts the workflow folders that contain the node.", ""]
    last = None
    for section, t in order:
        if section != last:
            out += ["", f"## {section}", "", "| Node | What it does | What you'd change | Used in |", "|---|---|---|---|"]
            last = section
        entry = list(GLOSSARY[t]) + [[]]
        does, change = entry[0], entry[1]
        name = object_info.get(t, {}).get("display_name") or t
        cell = lambda s: s.replace("|", "\\|").replace("\n", " ")
        out.append(f"| **{name}** (`{t}`) | {cell(does)} | {cell(change) or '·'} | {len(used.get(t, ()))} |")
    out += ["", "## Wiring (the control panel's plumbing)", "",
            "These only carry values from the CONTROL PANEL to the steps: " + ", ".join(f"**{v}**" for v in PLUMBING.values()) + ". "
            "Lesson **02 Controls** shows how they work; **Set / Get** (KJNodes) carry a value between groups without a wire (Lesson 02).", ""]
    Path(path).write_text("\n".join(out))
