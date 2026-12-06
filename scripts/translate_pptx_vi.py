"""Extract slide text from a PPTX to JSON, and apply a run-by-run translation back.

Usage:
  python scripts/translate_pptx_vi.py extract HOG_presentation_vi.pptx out.json
  python scripts/translate_pptx_vi.py apply   HOG_presentation_vi.pptx trans.json

JSON format: list of paragraphs
  {"id": "s3/sh12/g0/p1", "slide": 3, "where": "Title 1", "runs": ["Bold ", "rest"]}
The translation file has the same ids, with "runs" replaced by translated texts
(same number of runs, so each run keeps its own font, bold, colour and size).
Only run.text is changed; pictures, layout and formatting are never touched.
"""
import json
import sys

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


def iter_text_frames(shapes, prefix):
    for i, sh in enumerate(shapes):
        key = f"{prefix}/sh{sh.shape_id}"
        if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from iter_text_frames(sh.shapes, key)
            continue
        if sh.has_text_frame:
            yield key, sh.name, sh.text_frame
        if getattr(sh, "has_table", False) and sh.has_table:
            for r, row in enumerate(sh.table.rows):
                for c, cell in enumerate(row.cells):
                    yield f"{key}/r{r}c{c}", f"{sh.name} [{r},{c}]", cell.text_frame


def paragraphs(prs):
    for s_idx, slide in enumerate(prs.slides, start=1):
        for key, name, tf in iter_text_frames(slide.shapes, f"s{s_idx}"):
            for p_idx, p in enumerate(tf.paragraphs):
                runs = list(p.runs)
                if not any(r.text.strip() for r in runs):
                    continue
                yield f"{key}/p{p_idx}", s_idx, name, p, runs


def extract(pptx_path, out_path):
    prs = Presentation(pptx_path)
    data = [
        {"id": pid, "slide": s, "where": name, "runs": [r.text for r in runs]}
        for pid, s, name, p, runs in paragraphs(prs)
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"{len(data)} paragraphs -> {out_path}")


def apply(pptx_path, trans_path):
    with open(trans_path, encoding="utf-8") as f:
        trans = {d["id"]: d["runs"] for d in json.load(f)}
    prs = Presentation(pptx_path)
    done, problems = 0, []
    for pid, s, name, p, runs in paragraphs(prs):
        if pid not in trans:
            problems.append(f"missing translation: {pid}")
            continue
        new = trans[pid]
        if len(new) != len(runs):
            problems.append(f"run count {len(new)} != {len(runs)}: {pid}")
            continue
        for r, t in zip(runs, new):
            if r.text != t:
                r.text = t
        done += 1
    prs.save(pptx_path)
    print(f"applied {done} paragraphs to {pptx_path}")
    for m in problems:
        print("WARN", m)


if __name__ == "__main__":
    cmd, pptx_path, json_path = sys.argv[1:4]
    {"extract": extract, "apply": apply}[cmd](pptx_path, json_path)
