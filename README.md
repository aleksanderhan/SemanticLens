# SemanticLens

**Ctrl+F for images.** Open a photo, type a phrase, and see the matching regions highlighted. Everything runs in your browser on WebGPU: images and queries never leave your device.

![Searching an aerial photo for “pool”, “tennis”, “road” and “trees”](docs/demo.gif)

**[Try the demo](https://aleksanderhan.github.io/SemanticLens/)** · needs a desktop browser with WebGPU, a hardware GPU and `shader-f16` support. The first image downloads 1.6 GB of model files, which the browser then caches.

## What it does

- **Text search:** type “pool”, “chip” or “road” and get a heatmap and a list of matching regions.
- **Reference search:** Shift-drag a box around an example and find similar regions in the same image.
- **Compound queries:** combine terms with operators, for example `building AND solar panel` or `pool NEAR building` (see [Query operators](#query-operators)).
- **Encode once:** an image is indexed one time (about 20–30 s for a 1920×1440 photo on a recent GPU); each search afterwards takes about a second or less. Indexes are saved in the browser, so reopening an image is instant.
- **Two encoders**, switchable under *Local storage & setup*:

  | Encoder | Parameters | Download | Notes |
  |---|---|---|---|
  | C-RADIOv3-B (default) | 98M | 1.6 GB | faster to load and index |
  | C-RADIOv4-SO400M | 431M | 2.4 GB | fewer false matches |

Status: a prototype, tested in Firefox on Linux with an NVIDIA GPU. Scores are relative to the image, so something always scores highest even when nothing matches.

## Run locally

Needs Node 22.18 or newer.

```sh
npm ci
npm run setup:runtime   # copies ONNX Runtime Web and Transformers.js to public/vendor
npm run dev             # http://localhost:5173
```

The viewer works straight away. Search needs the model files, which are not in this repository. Either point the app at the hosted copies:

```sh
VITE_MODEL_BASE=https://huggingface.co/aleksanderhan/semanticlens-models/resolve/main/ npm run dev
```

or export them yourself into `public/models/` (see below).

## How it works

SemanticLens follows [RADSeg+](https://radseg-ovss.github.io), a training-free recipe for open-vocabulary segmentation on NVIDIA's C-RADIO vision models.

**Indexing, once per image**

1. **Tiles.** The image is cut into overlapping 512×512 tiles and each goes through the C-RADIO encoder.
2. **Blend.** Tile outputs are blended into one feature per 16 px cell.
3. **Global aggregation.** Each cell is averaged with the cells across the image that resemble it, which removes noise. This step compares every cell with every other, so very large images index slowly.
4. **Language head.** RADIO's SigLIP 2 head maps every cell into the text embedding space. This is the stored semantic field.
5. **Mask embedding.** The whole image is encoded once for the Segment Anything mask decoder.

**Searching**

1. **Query.** A phrase is encoded with the SigLIP 2 text model (averaged over nine prompt templates). A reference region is the mean of the field cells under the box.
2. **Score.** Each cell's similarity to the query becomes a 0–1 score relative to the rest of the image.
3. **Masks.** Each group of matching cells prompts the SAM mask decoder with a point, a box and the coarse map. A confident mask replaces the coarse group, giving pixel-accurate edges.

### Query operators

Every term gets its own 0–1 score map from the stored field, and operators combine the maps cell by cell. The encoder never runs again, and a term's map is cached, so trying another combination of the same terms takes a few milliseconds.

| Query | Result |
|---|---|
| `a AND b` | the lower of the two scores |
| `a OR b` | the higher of the two scores |
| `NOT a`, `a NOT b` | inverted score; `a NOT b` means `a AND NOT b` |
| `a NEAR b`, `a NEAR/200 b` | `a` within a distance of a `b` match: 200 px here, 10% of the longer image side by default |
| `a INSIDE b` | `a` only where `b` matches |
| `a EXCLUDE b` | `a` with the `b` matches cut out |
| `selection`, `similar_to(selection)` | similarity to the box you Shift-dragged |

Operators are upper case, so `salt and pepper` is one phrase; quote a phrase to use an operator word literally. `NOT` binds tightest, then `NEAR`, `INSIDE` and `EXCLUDE`, then `AND`, then `OR`; brackets group. A "match" is a score of 0.5 or more. These combine similarity scores and are not logical judgements about the scene: `NOT car` highlights whatever looks least like a car.

All graphs are FP16 ONNX, run by ONNX Runtime Web on WebGPU with CPU fallback disabled. One worker owns the GPU device, the model sessions, the renderer and the IndexedDB cache.

## Export the models

The offline exporter needs Python, a CUDA GPU and several GB of downloads.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r tools/requirements.txt -r tools/requirements-radseg.txt
.venv/bin/python tools/export_radseg.py --encoder radseg-b16
.venv/bin/python tools/export_radseg.py --encoder radseg-so400m16   # optional
```

It downloads and runs third-party code and weights: C-RADIO from [`NVlabs/RADIO`](https://github.com/NVlabs/RADIO) (pinned commit, via `torch.hub`), the matching SigLIP 2 text model from Hugging Face, and the SAM ViT-H checkpoint from Meta (checked against its SHA-256).

Each encoder gets a directory under `public/models/` with five graphs and a `manifest.json` that lists every file with its hash:

| Graph | Does |
|---|---|
| `vision` | tile → patch features |
| `head` | patch features → language features |
| `sam_vision` | whole image → SAM image embedding |
| `text` | token embeddings → text feature |
| `sam_decoder` | embedding + prompts → mask |

The token embedding table (563 MiB) is a separate file. The browser fetches only the rows a prompt uses, with HTTP range requests.

Before the first index, the app checks every graph against reference outputs from PyTorch and the tokenizer against the official one. A failed check stops indexing with an error.

**Adding an encoder:** add an entry to `ENCODERS` in `tools/export_radseg.py` and in `src/shared/config.ts`. Feature widths, prompt templates and score calibration come from the manifest. A model that is not a RADSeg-style graph set needs its own implementation of the `Encoder` interface in `src/engine/models/encoder.ts`.

## Hosting

`.github/workflows/pages.yml` builds and deploys the site to GitHub Pages on every push to `main` (set *Settings → Pages → Source* to *GitHub Actions*).

The model files are too large for GitHub Pages, so the hosted site reads them from a Hugging Face model repository:

```sh
huggingface-cli login
.venv/bin/python tools/upload_models.py --repo <user>/semanticlens-models
```

To use your own copy, set the repository variable `MODEL_BASE` to that repository's `resolve/main/` URL. Any host works if it allows cross-origin requests and HTTP range requests.

## Development

```sh
npm test              # geometry, candidates, query expressions, scheduler
npm run test:runtime  # vendored runtime files are served unchanged
npm run test:export   # exporter tests; skipped without the Python environment
npm run build
```

## Limits

- Images up to 24 megapixels and 8192 px per side; JPEG, PNG and WebP.
- Tested on one browser, one GPU and a handful of images.
- After a page reload, the first query reloads the text model, which takes several seconds.
- Regions are areas of semantic similarity, not detected object instances.

[`SemanticLens-SPEC.md`](SemanticLens-SPEC.md) is the original design document; it predates the choice of encoder.

## Credits and licences

The code in this repository is under the [MIT licence](LICENSE). The models it downloads have their own licences:

- [RADSeg](https://github.com/RADSeg-OVSS/RADSeg) by Alama et al., MIT.
- [C-RADIO](https://github.com/NVlabs/RADIO) by NVIDIA, NVIDIA Open Model License.
- [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch16-naflex) by Google, Apache-2.0.
- [Segment Anything](https://github.com/facebookresearch/segment-anything) by Meta, Apache-2.0.
- [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html) and [Transformers.js](https://github.com/huggingface/transformers.js) (tokenizer).
