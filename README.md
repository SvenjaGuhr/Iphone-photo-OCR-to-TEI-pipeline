# iPhone photo OCR to TEI pipeline

A pipeline that turns smartphone photos of printed book pages into a TEI P5 edition and a paragraph-level export for translation alignment. OCR is done by [LightOnOCR-3](https://huggingface.co/blog/lightonai/lightonocr-3) (open weights, Apache 2.0), served locally with [vLLM](https://github.com/vllm-project/vllm) or any other OpenAI-compatible server.

You point the pipeline at a folder of photos. For every photo it decides by itself (1) whether it is in color or grayscale, with grayscale photos getting a mild contrast enhancement (CLAHE), and (2) whether it shows one page or a two-page spread; spreads are split at the detected gutter. After OCR it detects the language of the text and writes TEI, plain text and an alignment export in which every paragraph carries a stable ID, its printed page numbers and the photo it comes from.

The pipeline was developed for digitizing photographed print editions of novels in Spanish and has been used on full books (about 700 to 780 pages each) with color single-page photos as well as grayscale two-page spreads.

## What you get

| file | content |
|---|---|
| `<id_prefix>.tei.xml` | TEI P5: `<front>` (title page, verso, epigraph), chapters as `<div>` with `<head>`, `xml:id` on every paragraph, `pb/@n` with the printed page number (supplied numbers in square brackets), `fw` for running heads, page numbers and signature marks, `<facsimile>` with one `<surface>` per photo and one `<zone>` per page of a spread |
| `<id_prefix>.align.tsv`, `.align.jsonl` | one unit per row: `id`, `type` (p, head, note, figure), `page_start`, `page_end`, `photos`, `text`; paragraphs that run across a page break are joined |
| `<id_prefix>.txt` | plain text, one paragraph per block |
| `<id_prefix>.sentences.txt` | one sentence per line (headings as their own line; footnotes and figure descriptions left out), the input format of sentence aligners such as [COMUTE](https://www.comute-project.de/) |
| `<id_prefix>.sentences_map.tsv` | for every line of the sentence file: segment ID, paragraph ID, printed pages, photos, chapter file and line |
| `sentence_chapters/` | the same segments split into one file per chapter (at headings), for chapter-by-chapter alignment |
| `qc.csv` | per page: printed page number, number of characters, repetition score and the reasons a page should be reviewed |
| `edge_fragments.tsv` | text blocks that are fragments of the facing page caught at the edge of a photo (line beginnings or ends such as "te, corri"); see "Cropping the facing page" |
| `page_check.csv` | gaps and irregularities in the printed page numbers: missing pages, misread numbers, blank pages to confirm (see Quality checks) |
| `pages.csv`, `pages/`, `ocr/` | page list with the detected mode and layout, the prepared page images, the raw model output per page |

The text is kept diplomatic: historical spellings, accents and punctuation are transcribed as printed. Words hyphenated at line ends are rejoined; words hyphenated across a page break are joined and marked with `pb/@break="no"`. Line breaks within paragraphs are not recorded.

## Requirements

- A machine with an NVIDIA GPU for the model server. The 4B model runs comfortably on a 24 GB card or larger (tested on an NVIDIA L40S, 46 GB); `LightOnOCR-3-0.8B` fits on smaller cards.
- Python 3.10 or later.
- Two separate Python environments are recommended: one for the vLLM server (`requirements-server.txt`) and one for the pipeline and notebook (`requirements.txt`).

## Setup

**1. Model server** (in its own environment, ideally inside `tmux`):

```bash
python3 -m venv vllm-env && source vllm-env/bin/activate
pip install -r requirements-server.txt

export HF_HOME=/path/with/space/hf_cache            # model download, about 10 GB
export XDG_CACHE_HOME=/path/with/space/cache        # compile caches
export VLLM_CACHE_ROOT=/path/with/space/cache/vllm
export VLLM_USE_FLASHINFER_SAMPLER=0                # see Troubleshooting

CUDA_VISIBLE_DEVICES=0 vllm serve lightonai/LightOnOCR-3-4B --port 8010 \
  --limit-mm-per-prompt '{"image": 1}' --max-model-len 18000 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --mm-processor-cache-gb 0 --no-enable-prefix-caching --gpu-memory-utilization 0.5
```

The flags follow the [LightOnOCR repository](https://github.com/lightonai/LightOnOCR), which pins vLLM 0.30.0 with transformers 5.16.1. `--gpu-memory-utilization 0.5` leaves room for other users on a shared GPU. Check that the server is up with `curl -s http://127.0.0.1:8010/v1/models`.

**2. Pipeline environment:**

```bash
python3 -m venv nb-env && source nb-env/bin/activate
pip install -r requirements.txt
```

## Usage

Put the photos of one book into a folder of their own (JPEG, PNG, TIFF or HEIC). Copy `book.example.json` into that folder as `book.json` and fill in the bibliographic details; if there is no `book.json`, the first run writes a template.

**Notebook:** open `book_ocr_pipeline.ipynb`, set `PHOTO_DIR`, and run the sections in order: (1) analyze and prepare the photos, (2) OCR, first as a pilot on 15 pages, then on the whole book, (3) language detection, quality check, TEI and alignment export, (4) review of flagged pages next to their photo.

**Command line:**

```bash
python bookocr.py photos/my_book --limit 15     # pilot
python bookocr.py photos/my_book                # whole book
python bookocr.py photos/my_book --base-url http://127.0.0.1:1234/v1   # e.g. an LM Studio server
```

OCR results are cached per page, so interrupted runs resume, and Section 3 can be rerun after editing `book.json` or correcting a page in `ocr/` without calling the model again.

### `book.json`

| key | meaning |
|---|---|
| `id_prefix` | prefix of all IDs and output file names, e.g. `R1962` |
| `title`, `author`, `translator`, `pubPlace`, `publisher`, `date`, `edition_note` | go into the TEI header; author, title and publisher are also used to recognize the parts of the title page |
| `resp_name` | person responsible for OCR and encoding |
| `exclude` | photo file names to skip, e.g. duplicates |
| `front_matter` | page numbers `n` (see `pages.csv`) of front-matter pages and their type: `titlePage`, `verso` or `epigraph` |
| `page_n_overrides` | manual `pb/@n` per page, e.g. `{"16": "[21]"}`; an empty string removes the number |
| `settings` | overrides of the defaults in `bookocr.py`, e.g. `{"layout": "spread", "sort_by": "name", "workers": 8}` |

Photos are ordered by their EXIF capture time (falling back to the file name); set `"sort_by": "name"` if that gives the wrong order.

## Sentence segmentation for alignment

Many alignment tools expect plain text with one segment per line. The pipeline writes that file per book, segmented by a rule-based sentence splitter tuned for Spanish typography: it splits after `.`, `!`, `?` or `…` when a capitalized word follows (also after a dialogue dash, `¿`, `¡` or opening quotes), keeps dialogue tags such as *—preguntó la mujer* in their sentence, and does not split after common abbreviations. The line number in `<id_prefix>.sentences.txt` leads back, through `<id_prefix>.sentences_map.tsv`, to the paragraph ID, printed page and photo, so any alignment result can be checked against the scan.

## Correcting headings

The OCR occasionally misreads a chapter heading ("CAPÍTULO L.VII") or takes a short line for a heading (a one-word exclamation set on its own line), which then opens a new `<div>` and a new chapter file. Both can be fixed in `book.json` without new OCR, matched on the exact heading text:

```json
"corrections": {
  "heading_text": {"CAPÍTULO L.VII": "CAPÍTULO LVII"},
  "not_headings": ["—¡Mamá!"]
}
```

The next build applies them and reports any entry that did not match a heading.

## Cropping the facing page

Single-page photos often catch a strip of the facing page at the image edge. The OCR reads its line beginnings or ends as short text blocks ("te, corri", "manti"), which then end up in the text. Every build lists such blocks in `edge_fragments.tsv`: blocks that lie entirely outside the page's text column and touch the image edge. To remove them at the source, crop the affected pages and OCR them again:

```bash
python bookocr.py photos/my_book --suggest-crops
```

This computes, from the block coordinates of the existing OCR, a crop for each affected page that ends just inside the innermost fragment, writes it to `book.json` under `"crop"` (page key and area to keep, 0–1000 of the page; can be edited by hand), regenerates the page images in `pages/` and deletes their OCR results. Check a few of the cropped images, then run the pipeline as usual: only these pages are OCR'd again. The original photos are not changed; removing an entry from `"crop"` restores the full page (and OCRs it again). Run `--suggest-crops` once more afterwards to confirm that no fragments remain. Alternatively, `"settings": {"drop_edge_fragments": true}` drops the detected blocks from the text without cropping.

## Quality checks

`qc.csv` flags pages whose output hit the token limit, whose output is repetitive, that contain much less text than a typical page (front matter and heading-only pages excepted), or whose detected language differs from the book's.

`page_check.csv` checks that the printed page numbers run without gaps, which catches pages that were never photographed or got lost on the way from the phone. Every build prints a summary line and lists each problem:

- `missing`: the page number jumps (157 → 160); the photo numbers skipped between the two photos (IMG_1824, IMG_1825) are listed, which helps to find the files on the phone;
- `misread?`: a single number that does not fit between two neighbors that do (503, 304, 505), with the `page_n_overrides` entry that fixes it;
- `blank?`: a jump of two next to a supplied number, typically the unphotographed blank back of a half-title; worth a look, usually fine;
- `out_of_order`: the number goes down or repeats, which points to photos in the wrong order.

Check this list before aligning or analyzing the text: a missing page looks exactly like an omission in a translation comparison. Two further checks have proven useful in practice:

1. **Supplied page numbers.** Pages without a recognized printed number get one from a directly neighboring page, in brackets. Unphotographed blank pages make this ambiguous next to half-title pages; check those against the book and set them in `page_n_overrides`.
2. **Spot checks against the photos**, particularly at curved lines near the spine and on faded pages.

## Troubleshooting

- **`nvcc fatal: Unknown option '--compress-mode=size'` / `Ninja build failed` when starting vLLM.** FlashInfer tries to compile a sampling kernel with a system CUDA compiler that is too old. `export VLLM_USE_FLASHINFER_SAMPLER=0` makes vLLM use its built-in sampler.
- **Home directory full or slow.** Point `HF_HOME`, `XDG_CACHE_HOME` and `VLLM_CACHE_ROOT` to a disk with space.
- **Port already in use.** Choose another port for vLLM (and set `BASE_URL` / `--base-url`) or for Jupyter.
- **Jupyter kernel status "Unknown" through an SSH tunnel.** Reselect the kernel (Kernel → Change Kernel) or use another browser.

## Limitations

- Italics are encoded only where the model marks them, which it does inconsistently.
- Running heads and page numbers are taken from the model's layout labels (grounding mode); the plain-text fallback for other models uses heuristics.
- The front matter has to be identified by hand in `book.json`.
- The pipeline has been tested on twentieth-century Spanish prints. Blackletter (Fraktur) and handwriting have not been evaluated.
- OCR output is not proofread. For alignment studies in which omissions matter, check differences against the photos before interpreting them.

## Copyright

This repository contains code only. Photos, OCR output and TEI files of in-copyright books belong in private storage; `.gitignore` excludes the usual locations.

## Testing

`tests/smoke_test.py` runs the whole pipeline on generated page images against a small stand-in for the model server, so it needs no GPU:

```bash
python tests/smoke_test.py
```

## Credits

- LightOnOCR-3 by LightOn (Apache 2.0): https://huggingface.co/blog/lightonai/lightonocr-3
- vLLM: https://github.com/vllm-project/vllm
- Language detection: [Lingua](https://github.com/pemistahl/lingua-py)

## Citation

See `CITATION.cff`.
