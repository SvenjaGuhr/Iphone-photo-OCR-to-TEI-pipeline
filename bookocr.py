"""
bookocr.py: photographed book pages -> OCR (LightOnOCR-3 via an OpenAI-compatible server) -> TEI + alignment export.

Point it at a folder of photos. For every photo it decides by itself
  (1) color or grayscale (grayscale photos get a mild contrast enhancement), and
  (2) one page or a two-page spread (spreads are split at the detected gutter).
After OCR it detects the language from the recognized text and uses it for the TEI.

Optional per-book settings live in <photo folder>/book.json (a template is written on first run).

Command line:  python bookocr.py PHOTO_DIR [--out OUT_DIR] [--base-url http://127.0.0.1:8010/v1]
"""

import base64, csv, io, json, re, sys, time, unicodedata, zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr
import xml.etree.ElementTree as ET

import numpy as np
import cv2
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

IMG_EXT = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# ----------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------
DEFAULTS = {
    "longest_edge": 2048,          # LightOnOCR-3-0.8B/4B page size
    "layout": "auto",              # "auto", "single" or "spread"
    "spread_min_aspect": 1.15,     # width/height above which a photo counts as a two-page spread
    "color_threshold": 4.0,        # mean channel difference below which a photo counts as grayscale
    "enhance_grayscale": True,     # CLAHE contrast enhancement for grayscale photos
    "sort_by": "exif",             # "exif" (capture time) or "name"
    "jpeg_quality": 92,
    "workers": 16,
    "max_tokens": 4000,
    "temperature": 0.1,
    "drop_edge_fragments": False,  # True: drop text blocks of the facing page caught at the photo edge
                                   # (default: only report them; crop with --suggest-crops instead)
}

BOOK_TEMPLATE = {
    "id_prefix": "BOOK",
    "title": "", "author": "", "translator": "",
    "pubPlace": "", "publisher": "", "date": "", "edition_note": "",
    "resp_name": "Svenja Guhr",
    "exclude": [],                 # photo file names to skip, e.g. duplicates
    "front_matter": {},            # {"1": "titlePage", "2": "verso", "3": "epigraph"} by page number in pages.csv
    "page_n_overrides": {},        # {"4": "[7]"}
    "corrections": {               # fixes of the OCR structure, matched on the exact heading text:
        "heading_text": {},        #   {"CAPÍTULO L.VII": "CAPÍTULO LVII"}: correct a heading
        "not_headings": [],        #   ["—¡Mamá!"]: a line wrongly read as a heading becomes a paragraph
    },
    "crop": {},                    # {"IMG_1930-S": [0, 0, 905, 1000]}: page area to keep, 0-1000 of the
                                   # uncropped page; written by --suggest-crops, can be edited by hand
    "settings": {},                # overrides of DEFAULTS, e.g. {"layout": "spread"}
}


def load_book(photo_dir):
    """Read book.json from the photo folder; write a template if there is none."""
    f = Path(photo_dir) / "book.json"
    if not f.exists():
        tmpl = dict(BOOK_TEMPLATE, id_prefix=re.sub(r"\W+", "", Path(photo_dir).name) or "BOOK")
        f.write_text(json.dumps(tmpl, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote template {f}; fill in title, author etc. before building the TEI.")
    book = dict(BOOK_TEMPLATE, **json.loads(f.read_text(encoding="utf-8")))
    book["settings"] = dict(DEFAULTS, **book.get("settings", {}))
    book["front_matter"] = {int(k): v for k, v in book["front_matter"].items()}
    book["page_n_overrides"] = {int(k): v for k, v in book["page_n_overrides"].items()}
    book["crop"] = {k: tuple(int(x) for x in v) for k, v in book.get("crop", {}).items()}
    book["corrections"] = dict(BOOK_TEMPLATE["corrections"], **book.get("corrections", {}))
    return book


# ----------------------------------------------------------------------------------------------
# 1. Photos: order, color/grayscale, single/spread
# ----------------------------------------------------------------------------------------------
def capture_time(path):
    try:
        exif = Image.open(path).getexif()
        raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        return datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")
    except Exception:
        return None


def list_photos(photo_dir, book):
    files = [p for p in Path(photo_dir).iterdir()
             if p.suffix.lower() in IMG_EXT and p.name not in set(book["exclude"])]
    if book["settings"]["sort_by"] == "exif":
        times = {p: capture_time(p) for p in files}
        if all(times.values()):
            return sorted(files, key=lambda p: (times[p], p.name))
        print("Not all photos have an EXIF capture time; ordering by file name.")
    return sorted(files, key=lambda p: p.name)


def load_upright(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def is_grayscale(img, threshold):
    a = np.asarray(img.resize((256, int(256 * img.height / img.width))), dtype=np.int16)
    diff = (np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])).mean()
    return diff < threshold, float(diff)


def find_gutter(img, search=0.15):
    """x of the darkest vertical band (the gutter shadow) in the middle of a spread."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = g.shape
    cols = np.convolve(g[int(h * 0.1):int(h * 0.9)].mean(axis=0), np.ones(15) / 15, mode="same")
    lo, hi = int(w * (0.5 - search)), int(w * (0.5 + search))
    return lo + int(np.argmin(cols[lo:hi]))


def analyze_photo(path, book):
    s = book["settings"]
    img = load_upright(path)
    gray, colorfulness = is_grayscale(img, s["color_threshold"])
    if s["layout"] == "auto":
        spread = img.width / img.height > s["spread_min_aspect"]
    else:
        spread = s["layout"] == "spread"
    gutter = find_gutter(img) if spread else None
    return {"photo": path.name, "path": str(path), "width": img.width, "height": img.height,
            "mode": "grayscale" if gray else "color", "colorfulness": round(colorfulness, 1),
            "layout": "spread" if spread else "single", "gutter": gutter}


def prepare_pages(photo_dir, out_dir, book, verbose=True):
    """Analyze all photos, split spreads, enhance grayscale, resize; returns the page list."""
    s = book["settings"]
    prep = Path(out_dir) / "pages"
    prep.mkdir(parents=True, exist_ok=True)
    pages = []
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    for path in list_photos(photo_dir, book):
        info = analyze_photo(path, book)
        img = load_upright(path)
        if info["layout"] == "spread":
            x = info["gutter"]
            regions = [("L", (0, 0, x, img.height)), ("R", (x, 0, img.width, img.height))]
        else:
            regions = [("S", (0, 0, img.width, img.height))]
        for side, box in regions:
            key = f"{path.stem}-{side}"
            out = prep / f"{key}.jpg"
            crop = book["crop"].get(key)
            if crop:                                   # 0-1000 of the region -> photo pixels
                w, h = box[2] - box[0], box[3] - box[1]
                box = (box[0] + round(w * crop[0] / 1000), box[1] + round(h * crop[1] / 1000),
                       box[0] + round(w * crop[2] / 1000), box[1] + round(h * crop[3] / 1000))
            marker = prep / f"{key}.crop"
            stamp = json.dumps(list(crop)) if crop else None
            old = marker.read_text() if marker.exists() else None
            if stamp != old:                           # crop added, changed or removed
                out.unlink(missing_ok=True)
                for ext in (".md", ".json"):
                    (Path(out_dir) / "ocr" / f"{key}{ext}").unlink(missing_ok=True)
                if stamp:
                    marker.write_text(stamp)
                else:
                    marker.unlink(missing_ok=True)
            if not out.exists():
                part = img.crop(box)
                if info["mode"] == "grayscale":
                    g = np.asarray(part.convert("L"))
                    if s["enhance_grayscale"]:
                        g = clahe.apply(g)
                    part = Image.fromarray(g).convert("RGB")
                part.thumbnail((s["longest_edge"], s["longest_edge"]), Image.LANCZOS)
                part.save(out, "JPEG", quality=s["jpeg_quality"])
            pages.append({"n": len(pages) + 1, "key": key, "photo": info["photo"], "side": side,
                          "box": box, "mode": info["mode"], "layout": info["layout"], "image": str(out),
                          "crop": crop})
    with open(Path(out_dir) / "pages.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["n", "key", "photo", "side", "mode", "layout"], extrasaction="ignore")
        w.writeheader()
        w.writerows(pages)
    if verbose:
        modes = Counter(p["mode"] for p in pages)
        layouts = Counter(p["layout"] for p in {p["photo"]: p for p in pages}.values())
        print(f"{len(pages)} pages from {len({p['photo'] for p in pages})} photos | "
              f"photos: {dict(layouts)} | pages: {dict(modes)}")
    return pages


# ----------------------------------------------------------------------------------------------
# 2. OCR against an OpenAI-compatible server (vLLM or LM Studio)
# ----------------------------------------------------------------------------------------------
def server_model(base_url):
    from openai import OpenAI
    models = OpenAI(base_url=base_url, api_key="EMPTY").models.list().data
    if not models:
        raise RuntimeError(f"No model loaded at {base_url}")
    return models[0].id


def _data_url(path):
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def ocr_page(page, out_dir, client, model, grounding, s):
    ocr_dir = Path(out_dir) / "ocr"
    md, meta_f = ocr_dir / f"{page['key']}.md", ocr_dir / f"{page['key']}.json"
    if md.exists() and meta_f.exists():
        return json.loads(meta_f.read_text())
    content = [{"type": "image_url", "image_url": {"url": _data_url(page["image"])}}]
    if grounding:
        content.append({"type": "text", "text": "grounding"})
    for attempt in range(4):
        try:
            r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": content}],
                                               temperature=s["temperature"], max_tokens=s["max_tokens"])
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    md.write_text(r.choices[0].message.content or "", encoding="utf-8")
    meta = {"key": page["key"], "model": r.model, "grounding": grounding,
            "finish_reason": r.choices[0].finish_reason,
            "output_tokens": r.usage.completion_tokens if r.usage else None}
    meta_f.write_text(json.dumps(meta))
    return meta


def run_ocr(pages, out_dir, book, base_url="http://127.0.0.1:8010/v1", limit=None):
    from openai import OpenAI
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = lambda x, **k: x
    s = book["settings"]
    ocr_dir = Path(out_dir) / "ocr"
    ocr_dir.mkdir(parents=True, exist_ok=True)
    todo = pages if limit is None else pages[:limit]
    if all((ocr_dir / f"{p['key']}.md").exists() and (ocr_dir / f"{p['key']}.json").exists() for p in todo):
        print(f"All {len(todo)} pages already OCR'd (cache in {ocr_dir}); no server needed.")
        return []
    model = server_model(base_url)
    grounding = "lightonocr-3" in model.lower()
    print(f"Model: {model} | grounding mode: {grounding}")
    client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=600)
    errors = []
    with ThreadPoolExecutor(s["workers"]) as ex:
        futs = {ex.submit(ocr_page, p, out_dir, client, model, grounding, s): p for p in todo}
        for f in tqdm(as_completed(futs), total=len(futs), desc="OCR"):
            try:
                f.result()
            except Exception as e:
                errors.append((futs[f]["key"], repr(e)))
    print(f"OCR done for {len(todo) - len(errors)} pages; errors: {errors[:5] or 'none'}")
    return errors


# ----------------------------------------------------------------------------------------------
# 3. Parsing the model output
# ----------------------------------------------------------------------------------------------
BOX_RE = re.compile(r"!\[([^\]]+)\]\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)")
IMG_REF_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
PAGENUM_RE = re.compile(r"^[\s\-–—]*(\d{1,4}|[ivxlcdm]{1,8})[\s\-–—]*$", re.I)
NUM_RE = re.compile(r"\d+|[ivxlcdm]+", re.I)
FW_LABELS = {"header": "header", "footer": "footer", "page number": "pageNum"}
HEAD_LABELS, NOTE_LABELS, FIGURE_LABELS = {"title", "section"}, {"footnote"}, {"image", "chart"}
TERMINAL = tuple('.!?…:;»”"\')’')


def nfc(s):
    return unicodedata.normalize("NFC", s)


def norm_label(label):
    return re.sub(r"[_\-]+", " ", label.strip().lower())


def parse_grounding(text):
    ms = list(BOX_RE.finditer(text))
    if not ms:
        return None
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        out.append({"label": norm_label(m.group(1)), "bbox": tuple(int(g) for g in m.groups()[1:]),
                    "text": text[m.end():end].strip()})
    return out


def _head_key(line):
    return re.sub(r"\d+", "", line.lower()).strip(" .-–—*#_")


def _running_heads(raws, edge=2, min_share=0.15):
    c = Counter()
    for t in raws:
        ls = [l.strip().strip("#*_ ").strip() for l in t.splitlines() if l.strip()]
        for l in set(ls[:edge] + ls[-edge:]):
            if _head_key(l) and len(l) < 80:
                c[_head_key(l)] += 1
    n = max(len(raws), 1)
    return {k for k, v in c.items() if v / n >= min_share and v >= 3}


def _plain_blocks(raw, heads, edge=2):
    """Plain-mode fallback: remove page numbers and running heads at the page edges."""
    lines = IMG_REF_RE.sub("", raw).splitlines()
    nonempty = [i for i, l in enumerate(lines) if l.strip()]
    edges = set(nonempty[:edge] + nonempty[-edge:])
    kept, fw, num = [], [], None
    for i, l in enumerate(lines):
        s = l.strip().strip("#*_ ").strip()
        if i in edges and PAGENUM_RE.match(s):
            num = num or s.strip(" -–—")
            continue
        if i in edges and _head_key(s) in heads and len(s) < 80:
            continue
        kept.append(l)
    paras = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(kept)) if p.strip()]
    return [{"label": "text", "text": p} for p in paras], fw, num


def _edge_fragments(g, wide=300, margin=10, edge=10):
    """Indices of grounding blocks that are fragments of the neighboring page.

    A single-page photo often catches the line beginnings or ends of the facing page at the image
    edge; the OCR reads them as narrow text blocks ("te, corri", "manti"). A block counts as such a
    fragment if it lies entirely outside the page's text column (taken from the wide blocks) and
    touches the left or right image edge. Coordinates are 0-1000.
    """
    cols = sorted((b["bbox"][0], b["bbox"][2]) for b in g
                  if b["label"].rstrip("+") not in FW_LABELS and b["bbox"][2] - b["bbox"][0] >= wide)
    if not cols:
        return set()
    left = sorted(c[0] for c in cols)[len(cols) // 2]
    right = sorted(c[1] for c in cols)[len(cols) // 2]
    drop = set()
    for i, b in enumerate(g):
        x1, _, x2, _ = b["bbox"]
        if (x1 >= right - margin and x2 >= 1000 - edge) or (x2 <= left + margin and x1 <= edge):
            drop.add(i)
    return drop


def parse_pages(pages, out_dir, drop_edge_fragments=False):
    """Attach blocks, page furniture (fw) and printed page number to every OCR'd page."""
    ocr_dir = Path(out_dir) / "ocr"
    raws = {p["key"]: nfc((ocr_dir / f"{p['key']}.md").read_text(encoding="utf-8"))
            for p in pages if (ocr_dir / f"{p['key']}.md").exists()}
    heads = _running_heads([r for r in raws.values() if not BOX_RE.search(r)])
    for p in pages:
        raw = raws.get(p["key"])
        meta_f = ocr_dir / f"{p['key']}.json"
        p["meta"] = json.loads(meta_f.read_text()) if meta_f.exists() else {}
        p["raw"] = raw
        if raw is None:
            p["blocks"], p["fw"], p["num"] = None, [], None
            continue
        g = parse_grounding(raw)
        if g is None:
            p["blocks"], p["fw"], p["num"] = _plain_blocks(raw, heads)
            p["num_place"] = None
            continue
        frag = _edge_fragments(g)
        p["edge_fragments"] = [g[i]["text"] for i in sorted(frag)]
        p["edge_boxes"] = [g[i]["bbox"] for i in sorted(frag)]
        if drop_edge_fragments:
            g = [b for i, b in enumerate(g) if i not in frag]
        blocks, fw = [], []
        for b in g:
            lab, t = b["label"].rstrip("+"), IMG_REF_RE.sub("", b["text"]).strip()
            if lab in FW_LABELS:
                if t:
                    place = "top" if b["bbox"][1] < 500 else "bottom"
                    # a running head that also contains the page number, e.g. "10\n\nKATHLEEN WINSOR"
                    m = (re.fullmatch(r"(\d{1,4})\s+(.*\S)", t, re.S) or re.fullmatch(r"(.*\S)\s+(\d{1,4})", t, re.S)) \
                        if lab in ("header", "footer") else None
                    if m:
                        num, rest = (m.group(1), m.group(2)) if m.group(1).isdigit() else (m.group(2), m.group(1))
                        parts = [("pageNum", num), (FW_LABELS[lab], rest)]
                        if not m.group(1).isdigit():
                            parts.reverse()
                        for typ, txt in parts:
                            fw.append({"type": typ, "text": re.sub(r"\s+", " ", txt), "place": place})
                    else:
                        fw.append({"type": FW_LABELS[lab], "text": t, "place": place})
            elif t:
                blocks.append({"label": b["label"], "text": t})
        nums = [f for f in fw if f["type"] == "pageNum" and NUM_RE.fullmatch(f["text"].strip(" .-–—"))]
        top = [f for f in nums if f["place"] == "top"]
        chosen = (top or nums or [None])[0]
        for f in nums:
            if f is not chosen:
                f["type"] = "sig"
        p["blocks"], p["fw"] = blocks, fw
        p["num"] = chosen["text"].strip(" .-–—") if chosen else None
        p["num_place"] = chosen["place"] if chosen else None
        p["_chosen"] = chosen
    frag = [(p["key"], len(p["edge_fragments"])) for p in pages if p.get("edge_fragments")]
    if frag:
        what = "removed" if drop_edge_fragments else "found (kept in the text; crop with --suggest-crops)"
        print(f"Edge fragments of neighboring pages {what}: {sum(n for _, n in frag)} blocks on "
              f"{len(frag)} pages (edge_fragments.tsv)")
        with open(Path(out_dir) / "edge_fragments.tsv", "w", encoding="utf-8") as f:
            f.write("page\tphoto\ttext\n")
            for q in pages:
                for t in q.get("edge_fragments", []):
                    f.write(f"{q['n']}\t{q['photo']}\t{' '.join(t.split())}\n")
    return pages


def page_numbers(pages, book):
    """Signature marks vs. page numbers, and supplied numbers for unnumbered body pages."""
    body = [p for p in pages if p.get("blocks") is not None and p["n"] not in book["front_matter"]]
    as_int = lambda s: int(s) if s and s.isdigit() else None
    for k, p in enumerate(body):
        prev = as_int(body[k - 1]["num"]) if k > 0 else None
        nxt = as_int(body[k + 1]["num"]) if k + 1 < len(body) else None
        expected = prev + 1 if prev else (nxt - 1 if nxt else None)
        c = p.get("_chosen")
        if c and p.get("num_place") == "bottom" and expected and as_int(p["num"]) != expected \
                and any(f["place"] == "top" for f in p["fw"]):
            c["type"], p["num"] = "sig", None
    printed = [as_int(p["num"]) for p in body]
    for k, p in enumerate(body):
        p["supplied"] = False
        if p["num"] is None:
            if k > 0 and printed[k - 1]:
                p["num"], p["supplied"] = str(printed[k - 1] + 1), True
            elif k + 1 < len(body) and printed[k + 1]:
                p["num"], p["supplied"] = str(printed[k + 1] - 1), True
    for p in pages:
        p.setdefault("supplied", False)
        if p["n"] in book["page_n_overrides"]:
            p["n_display"] = book["page_n_overrides"][p["n"]]
        else:
            p["n_display"] = f"[{p['num']}]" if p.get("supplied") else p.get("num")
    return pages


def page_sequence_check(pages, out_dir, photo_dir=None):
    """Check that the printed page numbers run without gaps; writes page_check.csv.

    Compares each numbered page with the next numbered one (unnumbered pages are skipped):
      missing      the number jumps by more than one: pages are probably not photographed
                   (a jump of two next to a supplied number [n] counts as blank instead);
      blank?       a jump of two next to a supplied or overridden number, typically the unphotographed
                   blank verso of a half-title; worth a look, usually fine;
      misread?     a single number that does not fit between two neighbours that do (503, 304, 505):
                   usually an OCR error in the page number; fix with page_n_overrides;
      out_of_order the number goes down or repeats: photos in the wrong order, or a misread number.
    Pages in between that have no number at all are taken into account.
    For each jump, photo numbers (IMG_1234) that are skipped between the two photos are listed,
    which helps to find the missing files on the phone.
    """
    seq = []                                       # (number, display, page, position in pages)
    for i, p in enumerate(pages):
        d = p.get("n_display") or ""
        digits = re.sub(r"\D", "", d)
        if digits:
            seq.append((int(digits), d, p, i))
    existing = set()
    if photo_dir:
        for f in Path(photo_dir).iterdir():
            m = re.match(r"(\D*)(\d+)", f.stem)
            if m:
                existing.add(int(m.group(2)))
    rows = []
    # a single number that does not fit between two neighbours that do fit (503, 304, 505) is a misread
    misread = {k for k in range(1, len(seq) - 1)
               if seq[k + 1][0] == seq[k - 1][0] + 2 and seq[k][0] != seq[k - 1][0] + 1}
    for k in sorted(misread):
        n, d, p, _ = seq[k]
        rows.append({"kind": "misread?", "from_page": d, "to_page": str(seq[k - 1][0] + 1), "missing_pages": 0,
                     "from_photo": p["photo"], "to_photo": p["photo"],
                     "skipped_photo_numbers": "", "position": p.get("n", "")})
    seq = [x for k, x in enumerate(seq) if k not in misread]
    for (a, da, pa, ia), (b, db, pb, ib) in zip(seq, seq[1:]):
        unnumbered = ib - ia - 1                  # pages in between without any number
        if b == a + 1 + unnumbered:
            continue
        bracketed = da.startswith("[") or db.startswith("[")
        gap = b - a - 1 - unnumbered
        kind = "out_of_order" if b <= a else "blank?" if gap == 1 and bracketed else "missing"
        skipped = ""
        ma, mb = (re.match(r"(\D*)(\d+)", Path(x["photo"]).stem) for x in (pa, pb))
        if ma and mb and ma.group(1) == mb.group(1) and 1 < int(mb.group(2)) - int(ma.group(2)) < 50:
            skipped = " ".join(f"{ma.group(1)}{k}" for k in range(int(ma.group(2)) + 1, int(mb.group(2)))
                               if k not in existing)
        rows.append({"kind": kind, "from_page": da, "to_page": db, "missing_pages": max(gap, 0),
                     "from_photo": pa["photo"], "to_photo": pb["photo"], "skipped_photo_numbers": skipped,
                     "position": ""})
    with open(Path(out_dir) / "page_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "from_page", "to_page", "missing_pages", "from_photo",
                                          "to_photo", "skipped_photo_numbers", "position"])
        w.writeheader()
        w.writerows(rows)
    c = Counter(r["kind"] for r in rows)
    n_missing = sum(r["missing_pages"] for r in rows if r["kind"] == "missing")
    print(f"Page sequence: {len(seq)} numbered pages, {seq[0][1] if seq else '-'} to {seq[-1][1] if seq else '-'} | "
          f"missing: {c['missing']} gaps ({n_missing} pages), misread?: {c['misread?']}, blank?: {c['blank?']}, "
          f"out of order: {c['out_of_order']} (page_check.csv)")
    for r in rows:
        if r["kind"] == "misread?":
            print(f"  misread?: page {r['position']} ({r['from_photo']}) reads {r['from_page']}, expected "
                  f"{r['to_page']}; fix with \"page_n_overrides\": {{\"{r['position']}\": \"{r['to_page']}\"}}")
        elif r["kind"] != "blank?":
            extra = f"; photo numbers skipped: {r['skipped_photo_numbers']}" if r["skipped_photo_numbers"] else ""
            print(f"  {r['kind']}: {r['from_page']} -> {r['to_page']} ({r['from_photo']} -> {r['to_photo']}{extra})")
    return rows


# ----------------------------------------------------------------------------------------------
# 4. Language detection
# ----------------------------------------------------------------------------------------------
_DETECTOR = None


def _detector():
    global _DETECTOR
    if _DETECTOR is None:
        from lingua import LanguageDetectorBuilder
        _DETECTOR = LanguageDetectorBuilder.from_all_languages().build()
    return _DETECTOR


def detect_language(pages, book, sample_pages=20):
    """Language of the book (ISO 639-1) from the body text; also tags each page."""
    det = _detector()
    body = [p for p in pages if p.get("blocks") and p["n"] not in book["front_matter"]]
    for p in pages:
        txt = " ".join(b["text"] for b in (p.get("blocks") or []))
        lang = det.detect_language_of(txt) if len(txt) > 40 else None
        p["lang"] = lang.iso_code_639_1.name.lower() if lang else None
    sample = sorted(body, key=lambda p: -sum(len(b["text"]) for b in p["blocks"]))[:sample_pages]
    lang = det.detect_language_of(" ".join(b["text"] for p in sample for b in p["blocks"])[:20000])
    code = lang.iso_code_639_1.name.lower() if lang else "und"
    name = lang.name.title() if lang else "Undetermined"
    print(f"Detected language: {name} ({code})")
    return code, name


# ----------------------------------------------------------------------------------------------
# 5. Quality checks
# ----------------------------------------------------------------------------------------------
def quality_report(pages, out_dir, lang, front_matter=()):
    rows = []
    lens = [sum(len(b["text"]) for b in p["blocks"]) for p in pages if p.get("blocks")]
    median = sorted(lens)[len(lens) // 2] if lens else 0
    for p in pages:
        txt = "\n".join(b["text"] for b in (p.get("blocks") or []))
        raw = (p.get("raw") or "").encode("utf-8")
        ratio = len(raw) / max(len(zlib.compress(raw)), 1) if raw else 0
        reasons = []
        if p.get("blocks") is None:
            reasons.append("no OCR output")
        if p.get("meta", {}).get("finish_reason") == "length":
            reasons.append("hit token limit")
        if ratio > 4.5:
            reasons.append("repetitive output")
        only_heads = bool(p.get("blocks")) and all(block_kind(b) == "head" for b in p["blocks"])
        if p.get("blocks") is not None and median and len(txt) < 0.4 * median \
                and p["n"] not in front_matter and not only_heads:
            reasons.append("little text (check: chapter start/end or dropped lines?)")
        if p.get("lang") and p["lang"] != lang:
            reasons.append(f"language {p['lang']}")
        rows.append({"n": p["n"], "key": p["key"], "photo": p["photo"], "printed_page": p.get("n_display") or "",
                     "chars": len(txt), "compression": round(ratio, 2), "review": "; ".join(reasons)})
    with open(Path(out_dir) / "qc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    flagged = [r for r in rows if r["review"]]
    print(f"QC: {len(flagged)} of {len(rows)} pages flagged for review (qc.csv)")
    for r in flagged[:30]:
        print(f"  page {r['n']} ({r['photo']}, p. {r['printed_page'] or '?'}): {r['review']}")
    return rows


# ----------------------------------------------------------------------------------------------
# 6. Assembly: pages -> units (paragraphs etc. with page breaks inside)
# ----------------------------------------------------------------------------------------------
def dehyphenate(s):
    return re.sub(r"(\w)-\n\s*(\w)", lambda m: m.group(1) + m.group(2) if m.group(2).islower() else m.group(0), s)


def block_kind(b):
    lab = b["label"].rstrip("+")
    if lab in HEAD_LABELS or b["text"].lstrip().startswith("#"):
        return "head"
    if lab in NOTE_LABELS:
        return "note"
    if lab in FIGURE_LABELS:
        return "figure"
    return "p"


def apply_corrections(pages, book):
    """Corrections from book.json: fix heading texts, turn false headings into paragraphs."""
    fix = {nfc(k).strip(): v for k, v in book["corrections"]["heading_text"].items()}
    demote = {nfc(t).strip() for t in book["corrections"]["not_headings"]}
    used = set()
    for p in pages:
        for b in p.get("blocks") or []:
            if block_kind(b) != "head":
                continue
            t = nfc(b["text"]).lstrip("# ").strip()
            if t in demote:
                b["label"], b["text"] = "text", t
                used.add(t)
            elif t in fix:
                b["text"] = fix[t]
                used.add(t)
    for t in (set(fix) | demote) - used:
        print(f"Correction not applied (no heading reads exactly {t!r}); check the text in book.json.")
    if used:
        print(f"Corrections applied: {len(used)} of {len(set(fix) | demote)}")


def assemble(pages, book):
    """Sequence of ('front', page, kind) | ('pb', page) | ('unit', unit)."""
    items, cur, prev_page = [], None, None
    counter = 0
    prefix = book["id_prefix"]
    for p in pages:
        if p.get("blocks") is None:
            continue
        p["prev"] = prev_page
        prev_page = p
        if p["n"] in book["front_matter"]:
            cur = None
            items.append(("front", p, book["front_matter"][p["n"]]))
            continue
        blocks, start = p["blocks"], 0
        if cur is not None and blocks and block_kind(blocks[0]) == "p":
            t = dehyphenate(blocks[0]["text"])
            last = cur["parts"][-1][1] if cur["parts"][-1][0] == "text" else ""
            if blocks[0]["label"].endswith("+") or (t[:1].islower() and not last.rstrip().endswith(TERMINAL)):
                if last.endswith("-") and t[:1].islower():
                    cur["parts"][-1] = ("text", last[:-1])
                    cur["parts"].append(("pb", p, True))
                else:
                    cur["parts"].append(("pb", p, False))
                cur["parts"].append(("text", t))
                cur["pages"].append(p)
                start = 1
        if start == 0:
            cur = None
            items.append(("pb", p))
        for b in blocks[start:]:
            counter += 1
            unit = {"id": f"{prefix}_{counter:05d}", "kind": block_kind(b),
                    "parts": [("text", dehyphenate(b["text"]).lstrip("# ") if block_kind(b) == "head"
                               else dehyphenate(b["text"]))], "pages": [p]}
            items.append(("unit", unit))
            cur = unit if unit["kind"] == "p" else None
    return items


# ----------------------------------------------------------------------------------------------
# 7. TEI
# ----------------------------------------------------------------------------------------------
def inline(s):
    s = escape(re.sub(r"\s+", " ", s).strip())
    s = re.sub(r"\*\*(.+?)\*\*", r'<hi rend="bold">\1</hi>', s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r'<hi rend="italic">\1</hi>', s)
    s = re.sub(r"(?<![\w_])_(?!\s)(.+?)(?<!\s)_(?![\w_])", r'<hi rend="italic">\1</hi>', s)
    return s


def plain_text(s):
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"(\*\*|\*|__|_)(.+?)\1", r"\2", s)
    return re.sub(r"\s+", " ", s).strip()


def _fold(s):
    s = unicodedata.normalize("NFD", re.sub(r"[*_#]", "", s).casefold())
    return re.sub(r"[^\w]+", " ", "".join(c for c in s if not unicodedata.combining(c))).strip()


def _fw_xml(fws, place):
    return "".join(f'<fw type="{f["type"]}" place="{f["place"]}">{inline(f["text"])}</fw>'
                   for f in fws if f["place"] == place)


def _pb_xml(p, break_no=False):
    before = _fw_xml(p["prev"]["fw"], "bottom") if p.get("prev") else ""
    n = f" n={quoteattr(p['n_display'])}" if p.get("n_display") else ""
    br = ' break="no"' if break_no else ""
    return f'{before}<pb{br}{n} facs="#{p["facs"]}"/>' + _fw_xml(p["fw"], "top")


TRANSLATOR_WORDS = ("tradu", "translat", "ubersetz", "tradott", "vertaal", "overs")
EDITION_WORDS = ("edicion", "edition", "auflage", "edizione", "edicao", "druk")


def _front_xml(p, kind, book):
    blocks = p["blocks"]
    if kind == "titlePage":
        out, title, subs, at = [], [], [], None
        for b in blocks:
            t, f = b["text"].lstrip("# "), _fold(b["text"])
            if f and book["author"] and f == _fold(book["author"]):
                out.append(f"<docAuthor>{inline(t)}</docAuthor>")
            elif f and ((book["publisher"] and _fold(book["publisher"]) in f) or (book["pubPlace"] and f == _fold(book["pubPlace"]))):
                out.append(f"<docImprint>{inline(t)}</docImprint>")
            else:
                at = len(out) if at is None else at
                (title if f and book["title"] and f in _fold(book["title"]) else subs).append(inline(t))
        if title or subs:
            main = f'<titlePart type="main">{" ".join(title)}</titlePart>' if title else ""
            out.insert(at, "<docTitle>" + main + "".join(f'<titlePart type="sub">{s}</titlePart>' for s in subs) + "</docTitle>")
        return "<titlePage>" + "".join(out) + "</titlePage>"
    if kind == "verso":
        out = []
        for b in blocks:
            t, f = b["text"].lstrip("# "), _fold(b["text"])
            tag = "byline" if any(w in f for w in TRANSLATOR_WORDS) else \
                  "docEdition" if any(w in f for w in EDITION_WORDS) else "docImprint"
            out.append(f"<{tag}>{inline(t)}</{tag}>")
        return '<titlePage type="verso">' + "".join(out) + "</titlePage>"
    if kind == "epigraph":
        texts = [b["text"] for b in blocks]
        src = texts.pop() if len(texts) > 1 and len(texts[-1]) < 60 else None
        q = "".join(f"<p>{inline(t)}</p>" for t in texts)
        return f"<epigraph><cit><quote>{q}</quote><bibl>{inline(src)}</bibl></cit></epigraph>" if src else f"<epigraph>{q}</epigraph>"
    return "".join(f"<p>{inline(b['text'])}</p>" for b in blocks)


def _unit_xml(u):
    body = ""
    for part in u["parts"]:
        if part[0] == "text":
            body += inline(part[1])
        else:
            body += ("" if part[2] else " ") + _pb_xml(part[1], break_no=part[2])
    tag = {"p": "p", "head": "head", "note": "note", "figure": "figure"}[u["kind"]]
    if tag == "note":
        return f'<note xml:id="{u["id"]}" place="foot">{body}</note>'
    if tag == "figure":
        return f'<figure xml:id="{u["id"]}"><figDesc>{body}</figDesc></figure>'
    return f'<{tag} xml:id="{u["id"]}">{body}</{tag}>'


def render_tei(pages, items, book, lang, photo_dir):
    # facsimile: one surface per photo; spreads get one zone per page
    by_photo, surfaces = {}, []
    for p in pages:
        by_photo.setdefault(p["photo"], []).append(p)
    for photo, ps in by_photo.items():
        sid = "s_" + re.sub(r"\W", "_", Path(photo).stem)
        if len(ps) == 1 and ps[0]["side"] == "S":
            ps[0]["facs"] = sid
            surfaces.append(f'<surface xml:id="{sid}"><graphic url={quoteattr(photo)}/></surface>')
        else:
            zones = ""
            for p in ps:
                p["facs"] = f"{sid}_{p['side']}"
                x0, y0, x1, y1 = p["box"]
                zones += f'<zone xml:id="{p["facs"]}" ulx="{x0}" uly="{y0}" lrx="{x1}" lry="{y1}"/>'
            surfaces.append(f'<surface xml:id="{sid}"><graphic url={quoteattr(photo)}/>{zones}</surface>')

    front, divs = [], [[]]
    for it in items:
        if it[0] == "front":
            front.append(_pb_xml(it[1]))
            front.append(_front_xml(it[1], it[2], book))
        elif it[0] == "pb":
            divs[-1].append(("pb", _pb_xml(it[1])))
        else:
            u = it[1]
            if u["kind"] == "head" and any(k != "pb" for k, _ in divs[-1]):
                trailing = []
                while divs[-1] and divs[-1][-1][0] == "pb":
                    trailing.insert(0, divs[-1].pop())
                divs.append(trailing)
            divs[-1].append((u["kind"], _unit_xml(u)))
    last = [p for p in pages if p.get("blocks") is not None]
    if last and _fw_xml(last[-1]["fw"], "bottom"):
        divs[-1].append(("pb", _fw_xml(last[-1]["fw"], "bottom")))

    models = sorted({p["meta"].get("model") for p in pages if p.get("meta", {}).get("model")}) or ["unknown"]
    m = {k: escape(str(v)) for k, v in book.items() if isinstance(v, str)}
    lang_code, lang_name = lang
    translator = f' <editor role="translator">{m["translator"]}</editor>' if book["translator"] else ""
    note = f' <note>{m["edition_note"]}</note>' if book["edition_note"] else ""
    front_xml = "<front>\n" + "\n".join(front) + "\n</front>\n" if front else ""
    body_xml = "\n".join("<div>\n" + "\n".join(x for _, x in d) + "\n</div>" for d in divs if d) or "<div><p/></div>"
    model_str = escape(", ".join(models))
    # TEI: application/@ident must be an XML name, @version a version number
    app_ident = re.sub(r"[^\w.-]", "_", models[0].split("/")[-1])
    if not re.match(r"[A-Za-z_]", app_ident):
        app_ident = "ocr_" + app_ident
    v = re.search(r"\d+(?:\.\d+){0,3}", models[0].split("/")[-1])
    app_version = v.group(0) if v else "1"
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<?xml-model href="http://www.tei-c.org/release/xml/tei/custom/schema/relaxng/tei_all.rng" type="application/xml" schematypens="http://relaxng.org/ns/structure/1.0"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
<teiHeader>
<fileDesc>
<titleStmt>
<title>{m["title"] or "Untitled"}: automatic transcription</title>
<author>{m["author"]}</author>
<respStmt><resp>OCR and TEI encoding</resp><name>{m["resp_name"]}</name></respStmt>
</titleStmt>
<publicationStmt><p>Unpublished working transcription for research purposes.</p></publicationStmt>
<sourceDesc>
<bibl><author>{m["author"]}</author> <title>{m["title"]}</title>{translator} <pubPlace>{m["pubPlace"]}</pubPlace> <publisher>{m["publisher"]}</publisher> <date>{m["date"]}</date>{note}</bibl>
</sourceDesc>
</fileDesc>
<encodingDesc>
<appInfo><application ident="{app_ident}" version="{app_version}"><label>{model_str}</label></application></appInfo>
<editorialDecl><p>Text produced automatically from photographs of the printed pages and not yet proofread. Each pb links to its photograph (for two-page photographs, to the zone of the page). Printed page numbers are given in pb/@n; numbers in square brackets are not printed on the page and were supplied from the neighboring pages. Running heads, page numbers and signature marks are encoded as fw where the OCR model identified them. Words hyphenated across a page break are joined and marked with pb/@break="no". Line breaks within paragraphs are not recorded. The text language was detected automatically.</p></editorialDecl>
</encodingDesc>
<profileDesc><langUsage><language ident="{lang_code}">{lang_name}</language></langUsage></profileDesc>
<revisionDesc><change when="{date.today().isoformat()}">TEI generated by bookocr.py</change></revisionDesc>
</teiHeader>
<facsimile>
{chr(10).join(surfaces)}
</facsimile>
<text xml:lang="{lang_code}">
{front_xml}<body>
{body_xml}
</body>
</text>
</TEI>
'''


# ----------------------------------------------------------------------------------------------
# 8. Alignment export
# ----------------------------------------------------------------------------------------------
def export_alignment(items, out_dir, stem):
    rows = []
    for it in items:
        if it[0] != "unit":
            continue
        u = it[1]
        text = ""
        for part in u["parts"]:
            if part[0] == "text":
                text += plain_text(part[1])
            elif not part[2]:
                text += " "
        ps = u["pages"]
        rows.append({"id": u["id"], "type": u["kind"],
                     "page_start": ps[0].get("n_display") or "", "page_end": ps[-1].get("n_display") or "",
                     "photos": ",".join(dict.fromkeys(p["photo"] for p in ps)), "text": text.strip()})
    out = Path(out_dir)
    with open(out / f"{stem}.align.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["id"], delimiter="\t",
                           quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        w.writerows(rows)
    with open(out / f"{stem}.align.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / f"{stem}.txt", "w", encoding="utf-8") as f:
        f.write("\n\n".join(r["text"] for r in rows if r["type"] in ("p", "head")) + "\n")
    print(f"Alignment export: {len(rows)} units -> {stem}.align.tsv / .align.jsonl / .txt")
    return rows


# ----------------------------------------------------------------------------------------------
# 9. Sentence export: one sentence per line, input for alignment tools (e.g. COMUTE)
# ----------------------------------------------------------------------------------------------
ABBREVIATIONS = {
    "sr", "sra", "srta", "sres", "dr", "dra", "dña", "d", "da", "ud", "uds", "vd", "vds", "st", "sto", "sta",
    "mr", "mrs", "ms", "lic", "prof", "gral", "cap", "pág", "págs", "núm", "etc", "vol", "art", "fig", "p", "a",
    "m", "hnos", "cía", "ilmo", "excmo", "rvdo",
    "hr", "fr", "frl", "nr", "s", "bzw", "vgl", "ca", "mme", "mlle", "m", "no", "vs", "ed", "eds",
}
_SENT_END = re.compile(r"([.!?…]+[\"»”’)\]]*)(\s+)")
_OPENERS = "—–-¿¡«“\"'([ "


def split_sentences(text):
    """Rule-based sentence splitting for literary prose (tuned for Spanish typography).

    Splits after . ! ? … (plus closing quotes) when the next word starts with a capital letter, possibly
    after a dialogue dash, ¿, ¡ or opening quotes. A dash followed by a lowercase word is a dialogue tag
    (—preguntó …) and stays in the same sentence; abbreviations and single-letter initials do not end one.
    """
    out, start = [], 0
    for m in _SENT_END.finditer(text):
        rest = text[m.end():].lstrip(_OPENERS)
        if not rest or not rest[0].isupper():
            continue
        if m.group(1).startswith(".") and not m.group(1).startswith(".."):
            w = re.search(r"(\w+)$", text[start:m.start()])
            if w and (w.group(1).lower() in ABBREVIATIONS or (len(w.group(1)) == 1 and w.group(1).isupper())):
                continue
        seg = text[start:m.end(1)].strip()
        if seg:
            out.append(seg)
        start = m.end()
    seg = text[start:].strip()
    if seg:
        out.append(seg)
    return out


def export_sentences(rows, out_dir, stem, chapter_files=True):
    """Plain text with one segment per line (input for sentence aligners such as COMUTE) plus a mapping back to paragraphs, pages and photos.

    Paragraphs are split into sentences; headings stay one line each; footnotes and figure descriptions
    are left out. With chapter_files, one file per chapter is written as well (split at headings), for
    aligning chapter by chapter.
    """
    out = Path(out_dir)
    lines, chapters = [], []          # chapters: list of lists of line indices
    for r in rows:
        if r["type"] not in ("p", "head") or not r["text"]:
            continue
        segs = [r["text"]] if r["type"] == "head" else split_sentences(r["text"])
        if r["type"] == "head" and (not chapters or any(lines[i]["type"] == "p" for i in chapters[-1])):
            chapters.append([])
        if not chapters:
            chapters.append([])
        for k, s in enumerate(segs, 1):
            lines.append({"seg_id": f"{r['id']}_s{k:02d}", "unit_id": r["id"], "type": r["type"],
                          "page_start": r["page_start"], "page_end": r["page_end"], "photos": r["photos"],
                          "text": re.sub(r"\s+", " ", s)})
            chapters[-1].append(len(lines) - 1)

    (out / f"{stem}.sentences.txt").write_text("\n".join(l["text"] for l in lines) + "\n", encoding="utf-8")
    for i, l in enumerate(lines, 1):
        l["line"], l["chapter_file"], l["chapter_line"] = i, "", ""
    if chapter_files:
        cdir = out / "sentence_chapters"
        cdir.mkdir(exist_ok=True)
        for old in cdir.glob(f"{stem}_*.txt"):
            old.unlink()
        for n, idx in enumerate(chapters, 1):
            heads = [lines[i]["text"] for i in idx if lines[i]["type"] == "head"]
            slug = re.sub(r"[^a-z0-9]+", "-", _fold(heads[-1]))[:40].strip("-") if heads else "text"
            name = f"{stem}_{n:03d}_{slug}.txt"
            (cdir / name).write_text("\n".join(lines[i]["text"] for i in idx) + "\n", encoding="utf-8")
            for k, i in enumerate(idx, 1):
                lines[i]["chapter_file"], lines[i]["chapter_line"] = name, k
    fields = ["line", "seg_id", "unit_id", "type", "page_start", "page_end", "photos", "chapter_file",
              "chapter_line", "text"]
    with open(out / f"{stem}.sentences_map.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(lines)
    print(f"Sentence export: {len(lines)} segments -> {stem}.sentences.txt, {stem}.sentences_map.tsv"
          + (f", {len(chapters)} chapter files in sentence_chapters/" if chapter_files else ""))
    return lines


export_comute = export_sentences  # old name


# ----------------------------------------------------------------------------------------------
# Whole run
# ----------------------------------------------------------------------------------------------
def build_outputs(pages, out_dir, book, photo_dir):
    """Steps 3-8 on already OCR'd pages: parse, numbers, language, QC, TEI, alignment export."""
    parse_pages(pages, out_dir, book["settings"]["drop_edge_fragments"])
    apply_corrections(pages, book)
    page_numbers(pages, book)
    lang = detect_language(pages, book)
    quality_report(pages, out_dir, lang[0], book["front_matter"])
    page_sequence_check(pages, out_dir, photo_dir)
    items = assemble(pages, book)
    tei = render_tei(pages, items, book, lang, photo_dir)
    ET.fromstring(tei.encode("utf-8"))                      # well-formedness check
    stem = book["id_prefix"]
    (Path(out_dir) / f"{stem}.tei.xml").write_text(tei, encoding="utf-8")
    print(f"TEI written: {stem}.tei.xml")
    rows = export_alignment(items, out_dir, stem)
    export_sentences(rows, out_dir, stem)
    supplied = [(p["n"], p["n_display"]) for p in pages
                if p.get("supplied") and p["n"] not in book["page_n_overrides"]]
    if supplied:
        print("Supplied page numbers (page -> n):", supplied)
    return items, lang


def suggest_crops(photo_dir, out_dir=None, gap=5):
    """Crop pages that show fragments of the facing page, so they can be OCR'd again.

    Uses the block coordinates of the existing OCR: on each page with edge fragments, the kept area
    ends just inside the innermost fragment. The crops are written to book.json ("crop", editable),
    the page images are regenerated and their OCR results deleted, so the next normal run OCRs exactly
    these pages again. The original photos are not changed.
    """
    photo_dir = Path(photo_dir)
    out_dir = Path(out_dir or Path("ocr_output") / photo_dir.name)
    book = load_book(photo_dir)
    pages = prepare_pages(photo_dir, out_dir, book, verbose=False)
    parse_pages(pages, out_dir)
    new = {}
    for p in pages:
        boxes = p.get("edge_boxes") or []
        if not boxes:
            continue
        right = [b[0] for b in boxes if b[2] >= 990]
        left = [b[2] for b in boxes if b[0] <= 10]
        rel = (max(left) + gap if left else 0, 0, min(right) - gap if right else 1000, 1000)
        old = p.get("crop") or (0, 0, 1000, 1000)          # compose with an existing crop
        w, h = old[2] - old[0], old[3] - old[1]
        new[p["key"]] = [old[0] + round(w * rel[0] / 1000), old[1] + round(h * rel[1] / 1000),
                         old[0] + round(w * rel[2] / 1000), old[1] + round(h * rel[3] / 1000)]
    if not new:
        print("No edge fragments found; nothing to crop.")
        return {}
    f = photo_dir / "book.json"
    bj = json.loads(f.read_text(encoding="utf-8"))
    bj.setdefault("crop", {}).update(new)
    f.write_text(json.dumps(bj, indent=2, ensure_ascii=False), encoding="utf-8")
    prepare_pages(photo_dir, out_dir, load_book(photo_dir), verbose=False)
    print(f"Cropped {len(new)} pages (book.json \"crop\"); new page images in {out_dir / 'pages'}.")
    for k, v in list(new.items())[:10]:
        print(f"  {k}: keep {v}")
    if len(new) > 10:
        print(f"  ... and {len(new) - 10} more")
    print("Check a few of these images, then run the pipeline as usual: only these pages are OCR'd again.")
    return new


def run(photo_dir, out_dir=None, base_url="http://127.0.0.1:8010/v1", limit=None):
    photo_dir = Path(photo_dir)
    out_dir = Path(out_dir or Path("ocr_output") / photo_dir.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    book = load_book(photo_dir)
    pages = prepare_pages(photo_dir, out_dir, book)
    run_ocr(pages, out_dir, book, base_url, limit)
    return build_outputs(pages if limit is None else pages[:limit], out_dir, book, photo_dir)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    ap.add_argument("--limit", type=int, default=None, help="OCR only the first N pages (pilot)")
    ap.add_argument("--suggest-crops", action="store_true",
                    help="crop pages showing fragments of the facing page (from the existing OCR), then stop")
    a = ap.parse_args()
    if a.suggest_crops:
        suggest_crops(a.photo_dir, a.out)
    else:
        run(a.photo_dir, a.out, a.base_url, a.limit)
