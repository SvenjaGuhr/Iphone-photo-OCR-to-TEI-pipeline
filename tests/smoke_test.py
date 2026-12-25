"""
End-to-end smoke test without a GPU: generates synthetic page photos (two color single pages and one
grayscale two-page spread), serves canned LightOnOCR-3-style output from a local stand-in for the
OpenAI-compatible model server, runs the whole pipeline and checks the outputs.

    python tests/smoke_test.py
"""
import json, re, sys, tempfile, threading, itertools
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bookocr  # noqa: E402

T, B, X = "(100,20,900,40)", "(480,960,520,980)", "(80,80,920,900)"
CANNED = [
    "![text](300,50,700,80)\nANA AUTORA\n![title](200,300,800,400)\nUN LIBRO\n![text](300,850,700,900)\nEDITORIAL EJEMPLO",
    f"![page_number]{B}\n9\n![text]{X}\nLa lluvia golpeaba los cristales de la casa vieja.\n![text]{X}\n"
    "Nadie hablaba en la habitación, y el silencio se volvía cada vez más pesa-",
    f"![header]{T}\n10\n\nANA AUTORA\n![text+]{X}\ndo para todos los presentes.\n![text]{X}\n—¿Quién está ahí? —preguntó la mujer.",
    f"![header]{T}\nUN LIBRO 11\n![section]{X}\n# CAPÍTULO II\n![text]{X}\nEl camino seguía hacia el río, entre árboles y piedras.",
]
counter = itertools.count()


class FakeServer(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"object": "list", "data": [{"id": "lightonai/LightOnOCR-3-4B", "object": "model",
                                                 "created": 0, "owned_by": "test"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["messages"][0]["content"][0]["type"] == "image_url"
        i = next(counter)
        self._send({"id": f"c{i}", "object": "chat.completion", "created": 0, "model": "lightonai/LightOnOCR-3-4B",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": CANNED[i % len(CANNED)]}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 10, "total_tokens": 11}})


def make_photos(folder):
    def page(draw, box, text):
        draw.rectangle(box, fill=(240, 235, 220))
        draw.text((box[0] + 40, box[1] + 40), text, fill=(0, 0, 0))
    for name in ("IMG_0001.jpg", "IMG_0002.jpg"):                      # color, portrait: single pages
        im = Image.new("RGB", (1500, 2000), (150, 60, 50))
        page(ImageDraw.Draw(im), (100, 100, 1400, 1900), name)
        im.save(folder / name)
    im = Image.new("RGB", (2600, 1900), (40, 40, 40))                    # grayscale, landscape: spread
    d = ImageDraw.Draw(im)
    page(d, (60, 60, 1260, 1840), "left")
    page(d, (1340, 60, 2540, 1840), "right")
    im.convert("L").convert("RGB").save(folder / "IMG_0003.jpg")


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"

    with tempfile.TemporaryDirectory() as tmp:
        photos, out = Path(tmp) / "photos", Path(tmp) / "out"
        photos.mkdir()
        make_photos(photos)
        (photos / "book.json").write_text(json.dumps({
            "id_prefix": "TEST", "title": "Un libro", "author": "Ana Autora", "publisher": "Editorial Ejemplo",
            "front_matter": {"1": "titlePage"}, "settings": {"workers": 1, "sort_by": "name"}}))

        items, lang = bookocr.run(photos, out, base_url)
        pages = list((out / "pages").iterdir())
        tei = (out / "TEST.tei.xml").read_text(encoding="utf-8")
        ET.fromstring(tei.encode("utf-8"))

        checks = {
            "4 pages (2 singles + 1 split spread)": len(pages) == 4,
            "spread split into L and R": {p.name for p in pages} >= {"IMG_0003-L.jpg", "IMG_0003-R.jpg"},
            "language detected as Spanish": lang[0] == "es",
            "title page in <front>": "<titlePage>" in tei and "<docAuthor>ANA AUTORA</docAuthor>" in tei,
            "page number split from running head": '<fw type="pageNum" place="top">10</fw>' in tei,
            "word joined across page break": re.search(r'pesa(<fw[^>]*>[^<]*</fw>)*<pb break="no" n="10"[^>]*/>(<fw[^>]*>[^<]*</fw>)*do para', tei) is not None,
            "new chapter starts a new div": "<head xml:id" in tei and tei.count("<div>") == 2,
            "zones for the spread": 'xml:id="s_IMG_0003_L"' in tei,
            "alignment export written": (out / "TEST.align.tsv").exists(),
            "page sequence check written": (out / "page_check.csv").exists(),
            "sentence export: dialogue tag kept in sentence": "—¿Quién está ahí? —preguntó la mujer." in
                (out / "TEST.sentences.txt").read_text(encoding="utf-8").splitlines(),
            "sentence chapter files": len(list((out / "sentence_chapters").glob("TEST_*.txt"))) >= 2,
        }
    srv.shutdown()
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
