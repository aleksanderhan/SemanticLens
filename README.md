# SemanticLens prototype

![Searching an aerial photo for “pool”, “tennis”, “road” and “trees”](docs/demo.gif)

Native TypeScript + WebGPU implementation of [the specification](SemanticLens-SPEC.md). Images and queries stay in the browser. There is no inference server.

**Status:** the full flow runs in the browser: model parity gate, indexing, text search, reference-region search and cached reopen. It has been run in Firefox 148 with WebGPU on an NVIDIA GPU under Linux, and nowhere else. Generated model assets are not tracked in Git. The UI does not generate substitute results when assets are absent.

**Model.** The semantic field is no longer TIPSv2, which the specification names. On test photos TIPSv2 B/14 and L/14 did not align a word like “chip” with the body of the object, only with its edges. The app now uses [RADSeg+](https://radseg-ovss.github.io): an NVIDIA C-RADIO encoder with a SigLIP 2 text encoder and the Segment Anything mask decoder. See “How search works”.

**Encoders.** Two encoders are supported and can be switched under Local storage & setup: C-RADIOv3-B (98M parameters, the default) and C-RADIOv4-SO400M (431M). Each is exported separately and builds its own saved index; switching re-opens the current image. On the one test photo the larger model gives far fewer false matches for “chip” (22 regions against 105) and takes about 10 s longer for the first index.

## Run locally

Use Node 22.18+ (Node 24+ recommended) and a desktop browser with WebGPU, hardware acceleration and `shader-f16` support.

```sh
npm ci
npm run dev
```

Open **http://localhost:5173**. The native GPU viewer can open JPEG, PNG, and WebP files before model setup. Drag to pan, scroll to zoom, and use Fit to reset the camera. Missing GPU support is a hard error, as required by the spec. No software adapter or CPU inference fallback is enabled.

## Prepare semantic search

First install the pinned browser runtimes as local static assets:

```sh
npm run setup:runtime
```

This installs `onnxruntime-web@1.23.2` and `@huggingface/transformers@3.7.2` in `tools/runtime/` and copies their distribution files to `public/vendor/`. The separate install lets the viewer build without downloading inference packages. Retain the generated `tools/runtime/package-lock.json` after a successful online install. No CDN is used by the browser.

Then create the model artifacts with the offline Python build tool:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r tools/requirements.txt -r tools/requirements-radseg.txt
.venv/bin/python tools/export_radseg.py --encoder radseg-b16
.venv/bin/python tools/export_radseg.py --encoder radseg-so400m16   # optional
```

The exporter needs a CUDA GPU by default (`--device cpu` is untested), several GB of downloads and a few minutes. It fetches and runs third-party code and weights:

- **C-RADIOv3-B**, and for the second encoder **C-RADIOv4-SO400M**, from `NVlabs/RADIO` at commit `4ffaf15d0ff48197c194e306772bdb5fb92db230` through `torch.hub` (NVIDIA Open Model License).
- **SigLIP 2 text encoder and tokenizer** from Hugging Face (Apache-2.0): `google/siglip2-so400m-patch16-naflex` for C-RADIOv3-B, `google/siglip2-giant-opt-patch16-384` for C-RADIOv4-SO400M. These are the text models RADIO pairs with each encoder.
- **SAM ViT-H checkpoint** from Meta, checked against its SHA-256, cached in `~/.cache/semanticlens/` (Apache-2.0). Only its mask decoder, prompt encoder and neck are exported.

It writes about 1.6 GB to `public/models/radseg-b16/`, or 2.4 GB to `public/models/radseg-so400m16/`. Sizes below are for C-RADIOv3-B, with C-RADIOv4-SO400M in brackets:

| Graph | Input | Output | Size |
|---|---|---|---|
| `vision` | 512×512 tile, batch 1–4 | 1024 patch features, 768-d (1152-d) | 187 MiB weight file, shared (788 MiB) |
| `sam_vision` | whole image in 1024×1024 | SAM image embedding 256×64×64 | shares the weight file (own 186 MiB file) |
| `head` | 1024 aggregated features | 1024 unit language features, 1152-d (1536-d) | 14 MiB (17 MiB) |
| `text` | 64 token embeddings | unit text feature, 1152-d (1536-d) | 787 MiB (788 MiB) |
| `sam_decoder` | embedding, point, box, coarse mask | 256×256 mask logits, quality | 10 MiB |

The mask embedding always comes from C-RADIOv3-B: C-RADIOv4 was distilled from SAM 3 and has no adaptor that fits the original SAM decoder, so the SO400M set carries a second copy of the small model for `sam_vision`.

The 256,000-row token embedding table (563 MiB) is a separate file. The browser reads only the rows a prompt uses, with HTTP range requests, so the static server must support them (Vite does).

All graphs have FP16 weights, static shapes and no CPU operators; sessions are created with CPU fallback disabled. `MatMul`, `Gemm`, `Conv` and `ConvTranspose` run in FP32 inside the graphs, because ONNX Runtime's WebGPU kernels otherwise accumulate those sums in half precision. Under `onnxruntime-node@1.23.2`'s WebGPU provider the worst row cosine against PyTorch is 0.9998 (0.9996 for C-RADIOv4-SO400M).

`tools/export_tipsv2.py` is the previous exporter. `export_radseg.py` reuses its graph post-processing; the app no longer loads TIPSv2 assets.

**Adding an encoder.** Add an entry to `ENCODERS` in `tools/export_radseg.py` and to `ENCODERS` in `src/shared/config.ts`. The manifest carries the feature widths, prompt templates and score calibration, and the engine reads them from there. A model that is not a RADSeg-style graph set needs its own implementation of the `Encoder` interface in `src/engine/models/encoder.ts`.

## How search works

Indexing, once per image:

1. **Tiles.** 512×512 tiles at stride 448 go through C-RADIO. For C-RADIOv3-B the last block's attention is RADSeg's self-correlating attention: each token is averaged with the tokens its own attention output resembles. C-RADIOv4-SO400M keeps its own attention; on the test photo the self-correlating one washed out its maps.
2. **Blend.** Overlapping tiles are blended into one backbone feature per 16 px cell.
3. **Global aggregation.** Each cell becomes the weighted mean of all cells that resemble it more than the average pair does (RADSeg SCGA). This compares every cell with every other, so its cost grows with the square of the image area: about 4 s for 1920×1440 on the test GPU, and it will be slow for very large images.
4. **Language head.** RADIO's SigLIP 2 summary head is applied to every cell, giving the stored field (1152-d or 1536-d).
5. **Mask embedding.** The whole image, resampled to 1024 px on its longer side, goes through C-RADIOv3-B and RADIO's SAM adaptor once.

A query:

1. **Text.** The phrase is canonicalised as SigLIP 2 expects (lowercase, no punctuation), placed in nine prompt templates, encoded and averaged. A reference region is the area-weighted mean of the field cells under the rectangle.
2. **Score.** The cosine of every cell with the query is turned into a z-score within this image, then into a 0–1 score with a logistic centred at z = 1.5. Scores are relative to the image: something always scores highest, even when nothing matches.
3. **Refinement.** Connected groups of cells above 0.5 (at most 32, strongest first) each prompt the SAM mask decoder with their peak, their box and the coarse map. A mask SAM rates above 0.9 replaces the group: its edge sits at score 0.5 and its inside rises to the group's peak. Other groups keep their coarse scores.

The default threshold is 0.50 for both text and reference-region search. The constants are in `tools/export_radseg.py` and the manifest.

This departs from RADSeg in two places. RADSeg scores a pixel by softmax across a list of class names; with a single query that floods whole objects, so scoring is relative to the image instead. And the SAM input is padded to a fixed 1024×1024 square so the graph has static shapes; on the test photo the masks match the unpadded ones at IoU 0.98 or better.

The inference runtime creates the single GPU device, and the viewer, field and search share it. `onnxruntime-web@1.23.2` cannot run on a device created by the application: every run fails with “Failed to wait for the operation:3” (1.31.1 fails differently on the same path). A one-node anchor session at startup makes the runtime create the device; without the runtime files the viewer still opens on its own device, and indexing reports the missing runtime.

Measured once in Firefox on the test machine (RTX PRO 6000) with a 1920×1440 photo: first index 18 s, of which 12 s is loading and checking the models; reopening a cached image 0.3 s; a new text query about 1 s, a repeated one about 0.3 s. With C-RADIOv4-SO400M the first index takes 28 s; queries and cached reopen take the same time. Switching encoders releases one model set and loads the other, so the first index or query after a switch pays the load again. After a page reload the first query also reloads the text model, which takes several seconds.

Reload the app and open an image. Before the first uncached index, a runtime gate checks:

- Strict WebGPU session creation with CPU fallback disabled.
- Shared device identity and application-owned FP16 GPU input/output buffers.
- Browser/export parity for all five graphs, the vision graph for batches 1 through the chosen batch size.
- Browser tokenizer IDs against fixtures from the official tokenizer.

Any unsupported operator or failed parity check stops indexing with an error. This gate has passed in the one environment described above; other browsers and GPUs are unverified. Export/runtime incompatibilities may still require implementation changes. A lower batch size is an explicit scheduling choice in Local storage & setup; it does not resize the image or change model precision.

## Hosted demo (GitHub Pages)

`.github/workflows/pages.yml` builds the site and deploys it to GitHub Pages on every push to `main`. In the repository settings, set **Pages → Source** to **GitHub Actions** once.

The model files are too large for GitHub (a Pages site is limited to 1 GB, a file to 100 MB), so the hosted site reads them from a Hugging Face model repository:

```sh
huggingface-cli login
.venv/bin/python tools/upload_models.py --repo <user>/semanticlens-models
```

The workflow builds with `VITE_MODEL_BASE` set to that repository's `resolve/main/` URL; change it with the repository variable `MODEL_BASE`. `BASE_PATH` is the site's sub-path and comes from the Pages configuration. Any other host works if it allows cross-origin requests and HTTP range requests. Without `VITE_MODEL_BASE`, models are read from `public/models/` as in local development.

A visitor's first image downloads the selected encoder's model set (1.6 GB or 2.4 GB), which the browser then caches. Images and queries are still processed only in the visitor's browser; the only network requests are for the site and the model files.

## Try the workflow

1. Open a small image first. The image appears at source resolution before the model initializes. Model setup/parity checks and tile indexing have separate status messages.
2. Wait for “Index ready”, then enter a phrase. Enter submits immediately; typing also submits after 250 ms.
3. Adjust the score threshold, opacity, or heatmap/isolation/bounds mode. These do not run inference.
4. Shift-drag a tight rectangle (or choose Select region), then click Find similar regions. This pools the existing field on GPU and scores it like a text query.
5. Click a candidate to fit its source bounds. Candidate regions are connected semantic areas, not detected object instances. Scores are relative to the image, not probabilities.
6. Reopen the image from Local storage & setup. A complete, matching field loads from IndexedDB without vision inference. Delete removes that saved image and its indexes. Clear model download cache removes hashed artifact cache entries.

Images are limited to 24,000,000 oriented pixels and 8192 pixels on either axis, additionally constrained by GPU texture limits. EXIF orientation is applied once during decode. Transparency is composited on black for both display and inference. No image resizing is performed.

## Verification

```sh
npm test
npm run test:export
npm run build
python3 -m py_compile tools/export_tipsv2.py tools/export_radseg.py
```

`npm run test:runtime` checks that the vendored runtime files are served unchanged. The tests cover exact 4096² lattice counts and field size, seam weights/coverage, chunk partitioning, half-open edge clipping, camera coordinates, 8-connected components, invalid scores, negative thresholds, and serialized scheduling after failure. Run `npm run test:export` with the export Python environment activated to include the exporter tests; these are explicitly skipped when the Python dependencies are unavailable.

Production preview:

```sh
npm run build
npm run preview
```

Rebuild after generating model/vendor assets when using the production preview. Vite serves only the application and static model files; it never receives images or queries for inference.

Local GPU acceptance still required:

- Test text and reference searches on licensed aerial, illustrated-scene, and circuit-board images. No demo photos have been bundled or quality claims made.
- Replace an image while indexing, cancel midway, and type queries rapidly. Old generations/results must not replace the current image or query.
- Change the model manifest and verify it cannot reuse the old field.
- Test transparency, EXIF-rotated JPEGs, 1-pixel/partial edge images, and the supported size limits.
- Test storage quota failure, deletion, and browser device loss. A failed save must stay visibly unsaved.
- Inspect network requests: only localhost application/model assets; no image/query uploads or external runtime requests.

## Implementation boundaries

One dedicated engine worker owns the GPU device, ORT sessions, camera renderer, indexing scheduler, field, and IndexedDB operations. Tiles are 512² at stride 448, and the field is on a 16-pixel lattice. Completed FP16 chunks stay resident; the image-wide FP32 scratch buffers are freed when indexing ends. Only bounded chunk persistence and compact score grids are read back in normal operation. The one-time model validation gate additionally reads its synthetic parity outputs. There is no JS mirror of the complete field.

Qwen verification, saved layers, and performance-timing instrumentation beyond indexing/query elapsed time are not implemented. Other browsers and GPUs, large images, and model quality beyond one circuit-board photo are unverified. Session startup uses ORT's strict CPU-fallback configuration; if the runtime rejects the graph, this app stops instead of silently changing the backend.

Upstream references: [RADSeg](https://github.com/RADSeg-OVSS/RADSeg), [C-RADIO](https://github.com/NVlabs/RADIO), [SigLIP 2](https://huggingface.co/google/siglip2-giant-opt-patch16-384), [Segment Anything](https://github.com/facebookresearch/segment-anything), [ORT WebGPU GPU-buffer I/O](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html). Model weights and generated vendor assets are intentionally ignored by Git.
