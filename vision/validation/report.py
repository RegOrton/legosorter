"""Pass/fail gates, and the JSON and HTML reports."""
import base64
import html
import json
from pathlib import Path

import cv2

GATES = Path(__file__).with_name("gates.json")
VIEW_NAMES = {"view_a": "One view, belt position A", "view_b": "One view, belt position B",
              "centre": "One view, centre", "two_views": "Two views, A and B averaged",
              "same_pose_twice": "Two pictures from the centre, averaged"}


def apply_gates(section, result, gates=None):
    """A missing measurement fails, except where there was nothing to measure (None)."""
    gates = gates or json.loads(GATES.read_text())
    rows = []
    for key, gate in gates[section].items():
        if key not in result:
            value, passed = None, False
        else:
            value = result[key]
            passed = None if value is None else (
                value >= gate["min"] if "min" in gate else value <= gate["max"])
        rows.append({"check": key, "value": value, "passed": passed, **gate})
    return rows


def failed(rows):
    return [r for r in rows if r["passed"] is False]


def fmt(v):
    if v is None:
        return "not measured"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.0f}"
    if isinstance(v, (list, tuple)):
        return ", ".join(fmt(x) for x in v) or "none"
    return str(v)


def _table(head, rows):
    cells = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(fmt(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{cells}</tr>{body}</table>"


def write_report(out, run):
    """`run`: {title, evidence, notes, sections: [{name, gates, result, images}]}"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = {**run, "passed": not any(failed(s["gates"]) for s in run["sections"]),
            "sections": [{k: v for k, v in s.items() if k != "images"} for s in run["sections"]]}
    (out / "report.json").write_text(json.dumps(data, indent=2, default=float))
    p = [f"<h1>{html.escape(run['title'])}: {'PASS' if data['passed'] else 'FAIL'}</h1>",
         f"<p><b>Evidence:</b> {html.escape(run['evidence'])}</p>"]
    p += [f"<p>{html.escape(n)}</p>" for n in run["notes"]]
    for s in run["sections"]:
        r = s["result"]
        p.append(f"<h2>{html.escape(s['name'])}</h2>")
        p.append(_table(["Check", "Result", "Needed", "Value", "Source"], [
            [g["meaning"], {True: "pass", False: "FAIL", None: "not measured"}[g["passed"]],
             f"at least {g['min']}" if "min" in g else f"at most {g['max']}", g["value"], g["source"]]
            for g in s["gates"]]))
        if r.get("two_view"):
            t = r["two_view"]
            p.append("<h3>One view against two</h3>" + _table(["Views used", "Accuracy"], [[VIEW_NAMES[k], v] for k, v in t["accuracy"].items()]))
            p.append(f"<p>{t['bricks']} bricks. Two views fixed {t['fixed_by_two_views']} that at least one single "
                     f"view got wrong, and lost {t['broken_by_two_views']} that a single view got right.</p>")
        if "accuracy_if_cropped" in r:
            p.append("<h3>Where accuracy is lost</h3>" + _table(["Model input", "Accuracy"], [
                ["The live engine (one or two tracked, cropped views)", r["accuracy"]],
                *([["One view, cropped to the box the detector found", (r["two_view"]["accuracy"].get("centre"))]]
                  if r.get("two_view") and "centre" in r["two_view"]["accuracy"] else []),
                ["One view, cropped to the brick's true outline", r["accuracy_if_cropped"]]]))
        if "moving_accuracy_without_size" in r:
            p.append("<h3>What brick size adds (belt that never stops)</h3>" + _table(["Decided by", "Accuracy"], [
                ["Looks alone", r["moving_accuracy_without_size"]], ["Looks and size", r["moving_accuracy"]]]))
        if r.get("hidden_colours"):
            p.append("<h3>Brick colours the detector misses</h3>" + _table(["Belt", "Missed"], list(r["hidden_colours"].items())))
        if "model" in r:
            m = r["model"]
            p.append("<h3>Per part</h3>" + _table(["Part", "Recall"], list(m["per_part_recall"].items())))
            if r.get("per_colour_recall"):
                p.append("<h3>Per colour</h3>" + _table(["Colour", "Recall"], list(r["per_colour_recall"].items())))
            p.append("<h3>Most common mix-ups</h3>" + _table(["Actual", "Predicted", "Count"], [
                [c["actual"], c["predicted"], c["count"]] for c in m["confusions"]]))
        for caption, image in s.get("images", []):
            ok, buf = cv2.imencode(".jpg", image)
            p.append(f"<h3>{html.escape(caption)}</h3><img alt='{html.escape(caption, quote=True)}' "
                     f"src='data:image/jpeg;base64,{base64.b64encode(buf).decode()}'>")
    css = ("body{font:16px/1.5 system-ui;max-width:900px;margin:2rem auto;padding:0 1rem;color:#222;background:#fff}"
           "table{border-collapse:collapse;margin:.5rem 0}td,th{border:1px solid #ccc;padding:.3rem .6rem;text-align:left}"
           "img{max-width:100%}")
    (out / "report.html").write_text(
        f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Vision validation"
        f"</title><style>{css}</style>{''.join(p)}", encoding="utf-8")
    return data
