# COMUTE - collation of multilingual texts

This is the public repository for the [COMUTE project](https://www.comute-project.de/).

## Installation

We *highly* recommend using [**uv**](https://docs.astral.sh/uv/) to manage all required dependencies and run the project 
(uv will also install the correct python version without messing with your system). 

### Installing uv

Follow the uv installation guide at [https://docs.astral.sh/uv/getting-started/installation/](https://docs.astral.sh/uv/getting-started/installation/)
or simply run:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```


### Installing dependencies

To automatically create a virtual environment, install the correct python version and all dependencies, 
check out the project repository and run the `uv sync` command from the project folder:

```bash
git clone https://gitlab.informatik.uni-halle.de/hesse/comute-public.git
cd comute-public
uv sync
```

## Run comute-public

Use `uv run` to execute the main.py file without needing to manually activate a virtual environment, etc.

```bash
uv run main.py examples/mini/doc1.txt examples/mini/doc2.txt examples/mini/doc3.txt
```

This will run the alignment on the three input documents (`doc1-3.txt` from the `examples/mini` folder) and generate an HTML output file `output.html` containing the alignment table.

Use `uv run main.py --help` to see all available options.

```txt
usage: main.py [-h] [--lang [{en,de,fr,it,es,no,pl,ca,el,sv,pt,hu,fi,nl,eo,ru,hi,sa} ...]] [-s] [-t TEMP_DIR] [-o OUTPUT] [-f] input [input ...]

COMUTE: collation of multilingual texts

positional arguments:
  input                 Input text files to align (at least 2).

options:
  -h, --help            show this help message and exit
  --lang [{en,de,fr,it,es,no,pl,ca,el,sv,pt,hu,fi,nl,eo,ru,hi,sa} ...]
                        Provide languages for the input documents.
  -s, --single          Enable single source alignment-mode. Treats the first input doc as the master source and aligns all remaining docs to this one.
  -t TEMP_DIR, --temp_dir TEMP_DIR
                        Manually specify temporary working directory (default ./tmp)
  -o OUTPUT, --output OUTPUT
                        Manually specify output file (default ./output.html)
  -f, --force           Enable force mode to overwrite existing files.
```

Input documents must be plain text (no XML, PDF, DOCX, etc.), containing one segment (i.e. sentence) per line. 
The alignment is calculated based on the given segmentation. If your documents still require segmentation, 
you can use tools like [spaCy](https://spacy.io/) to do so beforehand.