# SemanticLens

**Technical specification · v1.0 · 2 December 2026**  
**Status:** Final prototype design; implementation and hardware performance not yet verified.

> Ctrl+F for images. Open an image, index its visual meaning once, and search within it using language or visual examples. Matching regions illuminate directly over the original pixels.

## 1. Objective and non-negotiable requirements

Build a local, browser-native semantic image viewer. The foundational data structure is a dense, query-independent, text-aligned semantic field over an image, not a list of captions, bounding boxes or pooled crop embeddings.

- Pure TypeScript, native HTML and CSS. Vite is build tooling only. No React, Vue, Svelte, Angular, UI framework or framework runtime.
- WebGPU for model inference, field construction, similarity computation and image/overlay rendering. Require a hardware WebGPU adapter with `shader-f16`.
- TIPSv2-B/14 is the only primary encoder. Use our own FP16 ONNX exports immediately. No CLIP, SigLIP, Qwen substitution, FP32 model variant or runtime precision switching.
- Preserve source resolution. Single dense indexing pass with one 14-source-pixel semantic lattice. No coarse indexing, image pyramid inference, automatic image resizing or scale cascade.
- Runtime is entirely client-side. No Python service, API keys, inference server, database, cloud storage, telemetry or user-image upload. Python is permitted only for offline model conversion tooling.
- No CPU/WASM inference, software WebGPU adapter or cloud fallback. CPU is allowed for ordinary orchestration, decoding, tokenization, hashing, geometry and persistence; WebAssembly may be part of ORT's control runtime but must not execute unsupported model computation as a silent fallback.
- Initial model distribution may use Hugging Face or local static assets. After assets are cached and the application is available locally, no network requests are required for image operations.
- Quality first at the chosen spatial resolution; improve execution efficiency without silently reducing that resolution or precision.

### 1.1 Deliverables

| Priority | Deliverable |
|---|---|
| P0 | FP16 TIPSv2 vision and text graphs, reproducible conversion script and artifact manifest |
| P0 | Local image import, WebGPU canvas, pan/zoom/fit and coordinate transforms |
| P0 | Native-resolution dense indexing with batched inference, overlap blending, progress and cancellation |
| P0 | Semantic text search and reference-rectangle search |
| P0 | Interactive relevance heatmap, threshold, opacity, isolation and candidate navigation |
| P0 | Persistent local field cache and reopening without re-encoding |
| P1 | Explicit point/box-prompted SlimSAM refinement and mask export |
| P1 | Multiple saved semantic layers; optional small Qwen vision verifier |
| Later | Large-image tiled IO beyond prototype limits, georeferenced imagery, SDK, video, 3D, cloud |

P0 is the minimum coherent application. P1 features must not delay or complicate the P0 execution path. No billing, login, database, custom container format, training, server, or SaaS infrastructure in this prototype.

## 2. User experience

```text
┌─────────────────────────────────────────────────────────────────┐
│ SemanticLens  Open image   [ swimming pool                 ] ↵  │
├─────────────────────────────────────────────────┬───────────────┤
│                                                 │ Search        │
│                                                 │ Text / Region │
│               Original image                    │               │
│               + relevance overlay               │ Threshold ━●━ │
│               + selected candidates             │ Opacity   ━●━ │
│                                                 │ Isolate  [ ]  │
│                                                 │               │
│                                                 │ Candidates    │
│                                                 │ 01 / 02 / 03  │
├─────────────────────────────────────────────────┴───────────────┤
│ WebGPU · FP16 · 4096×4096 · 121/121 tiles · query time           │
└─────────────────────────────────────────────────────────────────┘
```

Workflow:

1. Open a JPEG, PNG or WebP file via file picker or drag and drop. Show the source immediately once decoded, without waiting for the model.
2. Initialize models if necessary; check the cache; encode full-resolution tiles if absent. Show model download and indexing separately.
3. When indexing completes, enable semantic search. Enter a natural-language phrase and highlight its spatial relevance. No image inference is repeated for a new query.
4. Adjust threshold/opacity or toggle isolation without inference. Pan and zoom independently of the semantic grid.
5. Draw a source-space rectangle and select **Find similar**. Search the same semantic field using pooled features from that selection.
6. Click a candidate to zoom to it. P1: explicitly request a precise mask or visual verification.

The interface must distinguish a semantic region from a detected instance. Candidate-region count is not an object count. Scores are similarity measures, not confidence probabilities. A heatmap is not a pixel-accurate segmentation mask.

## 3. Stack and execution ownership

| Component | Choice |
|---|---|
| Application | TypeScript, native DOM, HTML, CSS |
| Development/build | Vite, TypeScript strict mode, npm lockfile |
| GPU | WebGPU, WGSL |
| Inference | `onnxruntime-web/webgpu`, custom ONNX graphs |
| Tokenization | `@huggingface/transformers` tokenizer API only for TIPSv2 |
| Model export | Python, PyTorch, Transformers, ONNX, ONNX tooling |
| CPU image decode | `createImageBitmap` with explicit orientation handling |
| Canvas | `OffscreenCanvas` transferred to a dedicated engine worker |
| Persistence | IndexedDB, binary chunk records; Cache Storage for model artifacts |
| P1 segmenter | `Xenova/slimsam-77-uniform`, WebGPU only |
| P1 verifier | `onnx-community/Qwen3.5-0.8B-ONNX-OPT`, explicit request only |

No external viewer is required for P0. Build a small native WebGPU image viewer with an orthographic 2D camera. All GPU resources, model sessions, scheduling and rendering live in **one dedicated engine worker**. The main thread owns DOM, controls, file picker and pointer events. It sends camera state and input commands to the worker; it never copies the full semantic field.

```text
 Main thread (DOM)                    Engine worker
 ┌──────────────────┐                ┌─────────────────────────────┐
 │ Controls / events│──commands─────>│ Scheduler / state machine   │
 │ Progress / status│<──events───────│ Tokenizer / IndexedDB       │
 └──────────────────┘                │                             │
                                     │ Shared hardware GPUDevice   │
                                     │   ├─ ORT vision session     │
                                     │   ├─ ORT text session       │
                                     │   ├─ tile preprocessing     │
                                     │   ├─ field merge / query    │
                                     │   └─ canvas renderer        │
                                     └─────────────────────────────┘
```

Request `shader-f16` and required limits explicitly. Reject missing WebGPU, unsupported adapter features, unsupported worker canvas context or incompatible model graph with a clear error. Create the device before ORT sessions; pass it to ORT using the pinned runtime's WebGPU device API. Do not create independent GPU devices for inference and rendering. Verify device identity and GPU buffer interoperability as part of implementation. Configure strict GPU placement (including ORT's disable-CPU-fallback session configuration where supported); do not assume listing only `webgpu` alone prohibits internal CPU execution. If required model operations cannot run on WebGPU, fix the export/runtime integration, not the backend selection.

## 4. TIPSv2-B/14 model contract

Upstream: `google/tipsv2-b14`, Apache-2.0. The base variant has approximately 86M vision and 110M text parameters. The native model publishes spatial patch tokens aligned to its text representation; use those documented outputs and the corresponding projected text features, not arbitrary hidden states or pooled global embeddings.

| Parameter | Value |
|---|---:|
| Vision input tile | 448 × 448 |
| Patch stride | 14 px |
| Patch token grid | 32 × 32 |
| Tokens per tile | 1,024 |
| Embedding dimensions | 768 |
| Text sequence length | 64 tokens |
| Weights and activation path | FP16, numerically sensitive ops may explicitly use FP32 |
| Field storage | FP16 |
| Merge, normalization and similarity accumulation | FP32 |
| Approximate combined FP16 weight size | 392 MB (374 MiB), excluding export overhead |

FP32 accumulation is part of the fixed numerical design, not an alternative inference mode. No FP32 ONNX deployment artifacts are required. Do not introduce INT8/INT4 or dimensionality reduction in P0.

### 4.1 Reproducible exporter

Implement `tools/export_tipsv2.py` plus pinned Python requirements. This is a build-time tool, not a browser dependency. Resolve and record an immutable revision of the official checkpoint, tokenizer and upstream implementation. Use the upstream `encode_image(...).patch_tokens` and `encode_text` semantics, or the equivalent native Transformers interfaces verified against that revision. In the native interface ensure prefix tokens are excluded and the matching text projection is included. Do not assume a generic text tower's pooled hidden state is the final shared-space representation.

The script loads the checkpoint in FP16, switches to evaluation mode, disables training behavior and exports independent vision and text wrappers. Use an exportable attention implementation and fixed spatial/token dimensions, dynamic batch `B=1..4` for vision. Text batch fixed at one in P0. Export a standard ONNX graph with a pinned supported opset (start with 18). Keep explicit FP32 reductions/casts for stable normalization and other necessary numerical operations; return FP16 embeddings. Ensure no custom CUDA/TensorRT operators or unresolved Python operations remain. If ONNX export must use intermediate float32 constants for graph construction, cast/convert the final deliverable to the specified FP16 contract during the same build; never ship a second FP32 graph. Exporter and runtime operator compatibility remain implementation work.

**Vision graph** `vision_model_fp16.onnx`:

```text
pixel_values     float16[B,3,448,448]   RGB, NCHW, range [0,1]
patch_embeddings float16[B,1024,768]  row-major spatial order, L2 normalized
```

**Text graph** `text_model_fp16.onnx`:

```text
input_ids        int64[1,64]
attention_mask   int64[1,64]
text_embeddings  float16[1,768]       projected, L2 normalized
```

Use the official tokenizer semantics including lowercasing, special tokens, truncation and padding. The actual mask and token inputs must match the pinned model's official preprocessing; the export wrapper exposes these names as the public graph contract. Generate Transformers.js-compatible tokenizer assets from the official tokenizer if not provided. The model card documents RGB `[0,1]` with no ImageNet normalization; do not use CLIP/SigLIP mean and standard deviation. Apply no resize to actual image tiles. No classification softmax, temperature scaling or per-query normalization is needed for the cosine field.

### 4.2 Model artifact layout

```text
public/models/tipsv2-b14/
  manifest.json
  LICENSE
  NOTICE                     # when applicable
  tokenizer.json
  tokenizer_config.json
  special_tokens_map.json    # if required by pinned tokenizer
  onnx/vision_model_fp16.onnx
  onnx/text_model_fp16.onnx
```

Manifest fields: schema version, upstream checkpoint/revision, exporter revision, package versions, opset, graph SHA-256 and byte lengths, tensor contracts, pixel preprocessing, tokenizer configuration/hash, precision, patch layout, embedding space identifier, license and provenance. Model assets must be immutable per manifest. Cache by content hash. Do not publish the model weights in the application Git repository; use local generated artifacts or pinned HF releases.

Hugging Face publication is a later distribution task. Apache-2.0 permits redistribution and modification of the official TIPSv2 artifact under its terms. Include license, applicable notices, original attribution and prominent modification notice. Do not imply Google endorsement. Inspect licenses of all optional models and their export repositories separately before redistribution.

## 5. Image import and coordinate system

Supported: one JPEG, PNG or WebP, at most 24,000,000 oriented pixels and 8192 pixels on either axis. Reject unsupported dimensions/formats rather than resize. Apply EXIF orientation exactly once at decode. Use oriented source pixel coordinates throughout. Decode to sRGB RGB; composite transparent pixels on a fixed black background; show the same composited source in the viewer. Ignore source alpha for inference. Retain one `ImageBitmap` only until upload, then close it. Store original blob in IndexedDB for local reopening.

Use an `rgba8unorm` source texture; perform explicit sRGB-compatible 8-bit value conversion for inference (avoid accidental linear-light normalization from an sRGB texture). Sample without filtering for tile extraction. Actual image dimension must also fit device limits; reject otherwise. Camera transforms are independent of indexing. Pixel centers and half-open source rectangles `[x0,x1) × [y0,y1)` are used consistently. DOM CSS coordinates convert via device pixel ratio and inverse camera transform. No editing of source pixels.

## 6. Dense indexing geometry

Fixed constants:

```ts
export const FIELD_CONFIG = {
  tileSize: 448,
  patchSize: 14,
  tileStride: 392,
  tileOverlap: 56,
  patchGrid: 32,
  dimensions: 768,
  batchSize: 4,
  chunkCells: 64,
} as const;
```

One tile yields 32×32 spatial embeddings. Tile origins lie on the same 14px lattice: stride 392 = 28 patches; overlap 56 = 4 patches. There is exactly one indexing scale. Tiles may see neighboring content through overlap, but every unpadded pixel is processed at original resolution.

For an axis of size `s`:

```text
N(s) = max(1, ceil((s - 448) / 392) + 1)
G(s) = ceil(s / 14)
```

Tile origins are `(392*i, 392*j)`. Never shift final tiles to fit the image: maintain alignment. Pad outside source with zero RGB. A patch is valid if its 14×14 rectangle intersects the source. Exclude entirely padded patches from the field. Clip display/selection geometry of partial edge cells to source bounds. Record valid coverage, and do not interpret padding as negative relevance.

Example for 4096×4096:

| Quantity | Value |
|---|---:|
| Tile grid | 11×11 |
| Model inputs | 121 |
| Batch submissions (B=4) | 31 |
| Raw patch embeddings before clipping/merge | 123,904 |
| Final field grid | 293×293 |
| Final embeddings | 85,849 |
| FP16 field size | 131,864,064 bytes ≈ 125.76 MiB |
| FP32 score texture | 343,396 bytes ≈ 335.35 KiB |

This is dense contextual feature sampling, not independent classification of 14×14 pixels. A token can represent nearby context, and fine objects may still be missed. Tile boundaries, scale and visual domain affect quality.

### 6.1 Tile preprocessing and batching

WGSL preprocessing reads the source texture by integer coordinates, writes normalized `[B,3,448,448]` FP16 planar input, and zero-pads out-of-image pixels. No per-tile Canvas resizing or CPU copies. Create ORT input tensors over application-owned GPU buffers. Bind output to GPU buffers using the actual pinned ORT API. A full B=4 batch uses approximately 4.59 MiB input and 6 MiB dense output, excluding intermediate activations.

Use one vision session, one text session and one serialized GPU inference scheduler. Batch tiles in deterministic row-major order, with B=4 except for the final batch. Do not spawn model replicas or independent GPU inference workers. Prepare at most the next batch while the current batch runs; no unbounded queue. Yield to pending rendering/UI and cancellation between batches. P0 exposes search only after the full field is complete; this avoids partial-field ambiguity and does not introduce coarse indexing.

### 6.2 Spatial merge

All outputs are row-major `[tile, localY, localX, D]`. Map `localX/localY` to the global lattice using `origin/14`. Normalize each patch feature in FP32 before accumulation (the exported graph already normalizes; GPU normalization after FP16 rounding is permitted).

At each overlapping edge use a deterministic linear taper. For the four overlap cells on a tile's leading edge, multiply by `(k+0.5)/4` for `k=0..3`; for the trailing edge use `(3.5-k)/4` for `k=0..3`. Apply taper only if a neighboring tile exists on that side. Multiply horizontal and vertical weights. Weights stay positive at valid cells, including source borders. Merge:

```text
A[g,d] = sum_t w(t,g) * patch(t,g,d)  # FP32
W[g]   = sum_t w(t,g)                 # FP32
v[g]   = A[g] / W[g]
F[g]   = fp16(v[g] / max(norm2(v[g]), epsilon))
```

Use epsilon `1e-12` in FP32. Mark a cell invalid if it has zero contribution, a non-finite vector, or near-zero norm; report unexpected invalid cells instead of inventing semantic data. Valid complete fields should cover every source cell. Do not average already-quantized similarity maps or merge text-dependent features.

Avoid floating point atomic updates and races: dispatch per-tile writes sequentially or assign unique destination cells to workgroups which gather contributions from the current batch. P0 implementation uses sequential per-tile merge dispatches within a batch command sequence. The GPU executes channel/cell operations in parallel. One invocation writes each unique `(cell,channel)` per dispatch; one designated invocation writes its weight. Finish a chunk only after all contributing tiles have completed. Normalize final chunks on GPU, persist and free their scratch allocations.

## 7. Field data and memory model

Logical tensor: `[gridHeight, gridWidth, 768]`, source-aligned, normalized and FP16. Store row-major within rectangular chunks of up to 64×64 cells. No vector database or ANN index: exact similarity against every valid cell is the search primitive.

```ts
interface FieldHeader {
  schemaVersion: 1;
  sourceHash: string;
  modelManifestHash: string;
  indexRevision: string;
  imageWidth: number;
  imageHeight: number;
  gridWidth: number;
  gridHeight: number;
  patchSize: 14;
  dimensions: 768;
  dtype: 'float16';
  chunkCells: 64;
  complete: boolean;
}
interface FieldChunk {
  x: number; y: number; // cell origin, not pixel origin
  width: number; height: number;
  features: ArrayBuffer; // little-endian binary16, row-major
  valid: Uint8Array;    // one byte per cell
}
```

Use FP16 storage GPU buffers (`array<f16>` with `enable f16`) and explicit FP32 math in WGSL. Treat binary16 as raw bits for serialization; do not serialize vectors as JSON. A full 64×64 chunk occupies 6 MiB in FP16 or 12 MiB in FP32 accumulation, plus weights. Each binding must fit device limits. Never allocate a single monolithic storage binding for the entire field. Allocate scratch only for chunks touched by the active tile rows; free once finalized. Keep finished feature buffers resident for rapid query. The 24 MP limit implies roughly 180 MiB of field storage, plus image texture, GPU activation/scratch resources, score texture and model weights; actual peak memory is hardware and graph dependent.

Do not duplicate the whole field in JS heap. Read back finalized chunks once for persistence via staging buffers and a bounded write queue. Keep no CPU vector mirror after persistence. Use GPU completion barriers and resource ownership rules to release buffers safely, particularly ORT-owned tensors. On close/replacement, cancel pending work, free image/field/score buffers and discard stale results; retain model sessions for the next image until app shutdown.

## 8. Semantic queries

### 8.1 Text

Normalize user input (trim, official tokenizer casing and special-token rules), reject empty input, tokenize to 64 tokens. Warn if truncation occurs. Encode with the TIPSv2 text graph. Raw user phrase is the default; do not automatically append a caption template or rewrite it using Qwen. Query vector is FP16 output; renormalize in FP32 before scoring. Cache recent query vectors per model manifest (bounded 32-entry LRU). Submit a new query on Enter or after 250 ms of inactivity; supersede older pending queries. No generative model in the search path.

### 8.2 Reference region

Convert user rectangle to source space, clamp and reject zero-area/empty valid selection. Pool field vectors weighted by the intersection area of each cell with the rectangle. Compute FP32 weighted mean on GPU and L2-normalize. Use it as query vector. This is reference search over the existing contextual features, not a new vision model call. The selection should be tight; large mixed-object rectangles may yield broad concepts. Text and reference searches have independently configurable thresholds.

### 8.3 GPU similarity

For normalized vectors:

```text
score[y,x] = sum_d float32(F[y,x,d]) * float32(q[d])
```

Clamp rounding excursions to [-1,1]. FP16 rounding means vectors may not be perfectly unit length; if exact cosine is required compute field norm during the same reduction. P0 uses normalized FP16 dot-product approximation to cosine and labels it similarity. Invalid cells have a separate validity flag, not a fake score. Compute each chunk independently and write one FP32 score per global cell into the shared score grid/texture. Example workgroup: 128 lanes per cell, each sums 6 channels then shared-memory tree reduction. Chunk dispatches avoid workgroup-count and storage-binding limits. Keep field, query and score on the GPU; no field readback per query. Read back only compact score grid when candidate extraction needs it.

4096² workload: 85,849×768 = 65,932,032 multiply-accumulates and ~126 MiB field read. The dominant costs may be bandwidth, text encoding and queue contention. GPU dot product is the computationally simple part, not a guarantee of instantaneous inference.

## 9. Renderer and candidate extraction

Use one WebGPU canvas in the worker, with source image and aligned semantic score textures. Render a full viewport quad through an inverse camera transform. Compute source grid lookup from pixel coordinate divided by 14. Associate each score with its cell center; handle last partial cells and image boundaries explicitly. Bilinear interpolation smooths visualization only; never claim that it increases underlying spatial resolution. Outside-image pixels render neutral background. Invalid cells have transparent overlay.

Render modes:
- Heatmap: fixed color ramp, user threshold and opacity; absolute scores, no per-query min/max stretching.
- Isolation: dim nonmatching source pixels, retain matches. Same score texture, no inference.
- Outline: draw candidate bounds from thresholded grid geometry. Distinguish this from P1 precise masks.

Threshold range [-1,1], starting provisional text threshold 0.20 and reference threshold 0.50, adjustable by user. These are UI starting values, not calibrated accuracy thresholds. Use threshold/opacity uniform updates and redraw only on state changes; avoid continuous GPU render loops when idle. Smooth zoom and pan target refresh rate without rebuilding the field.

Candidate generation is lightweight CPU geometry on compact score readback: threshold valid cells, find 8-connected components, calculate max/mean score, area, source bounding box, stable ID, order by max score. Do not filter small components silently. A component may contain multiple objects or part of one object. Update candidates after threshold change settles (100 ms debounce); shader overlay updates immediately. Clicking candidate fits its source box with margin. Provide clear no-match state. P0 exports optional candidate JSON only if implemented as ordinary geometry; no invented object labels or GeoJSON for unreferenced pixels.

## 10. Optional segmentation and Qwen

P1 only. The primary search pipeline remains unchanged.

**SlimSAM:** explicit button after selecting a region or candidate. Load on demand with WebGPU, provide the original source crop and point/box prompts using the model's documented image processor and coordinate transforms. Standard SlimSAM is spatially prompted, not a text-conditioned detector. Use box prompt by default; allow positive/negative points. Return refined mask and map to source coordinates exactly, separate from semantic overlay. Keep model-native crop preprocessing (resizing a segmentation input does not change the full-resolution semantic index). Export PNG binary mask and source-pixel polygons. Do not run SAM on every patch or promise complete detection. Verify optional FP16 graph availability and compatibility before enabling; do not add CPU fallback.

**Qwen:** optional explicit verification of a selected crop using Qwen3.5-0.8B vision-capable ONNX export, with constrained short structured response such as `match | non_match | uncertain` and optional explanation. This is a hypothesis for improving ambiguous matches, not an authoritative detector. It does not produce the primary field. No Qwen3-Embedding-0.6B or Qwen3-Reranker-0.6B: those are text-only and would not serve this visual search task. No Qwen reranking of all patches. Load only when requested, require compatible WebGPU artifacts, and release optional sessions when done if memory requires. Do not switch to Qwen on primary model failure.

## 11. Local persistence

IndexedDB stores original image blob, field metadata, chunks, and lightweight settings (saved layers in P1). Cache identity = SHA-256 of original file bytes + model manifest hash + index algorithm revision + oriented dimensions + preprocessing/geometry configuration. Do not reuse cache across changed feature space, model revision, normalization or merge algorithm.

Write chunks to an incomplete generation; commit a complete marker only after every required chunk is persisted and dimensions/byte lengths are consistent. On interrupted indexing delete incomplete records when reopening; no resume complexity in P0. On reopen, load complete chunks and upload to GPU without running the vision encoder. Provide visible storage use, delete image/index and clear model cache actions. If storage quota is insufficient, explicitly report persistence failure; keep current GPU field usable only as a clearly indicated unsaved session. No server persistence. No hidden uploads. Model files are separately cached by immutable hash; fetch only model/app assets, not queries or user images.

## 12. Worker protocol and state

Use discriminated TypeScript unions. All image-scoped messages carry monotonically increasing `generation`; request/response pairs carry `requestId`; query messages also carry `queryId`. Ignore stale generations and superseded queries. Transfer canvas and binary payloads, not GPU object handles between threads.

| Main → engine | Purpose |
|---|---|
| `init` | Transfer canvas, viewport, model manifest |
| `openImage` | File/blob and generation |
| `cancelIndex` | Stop at next safe batch boundary |
| `queryText` | Phrase, query ID |
| `queryRegion` | Oriented pixel rectangle, query ID |
| `setView` | Camera, canvas dimensions, DPR |
| `setOverlay` | Threshold, opacity, render mode |
| `selectCandidate` | Candidate ID |
| `closeImage` | Release active image resources |
| `segment`, `verify` | P1 explicit action |

| Engine → main | Purpose |
|---|---|
| `ready` | Hardware and model state |
| `imageReady` | Oriented dimensions |
| `modelProgress` | Artifact/download/init phase |
| `indexProgress` | Completed tiles, total, elapsed |
| `fieldReady` | Complete field metadata, cache status |
| `queryResult` | Ranked regions, score range, latency, query ID |
| `maskResult`, `verificationResult` | P1 result |
| `error` | Typed code, actionable message, scope |
| `closed` | Resource release complete |

States: `idle → loading-image → loading-model/cache → indexing → ready`; `error`, `cancelled`, `closed` are explicit. Cached complete field bypasses indexing; text session still required for text search. Query allowed only in `ready`. GPU loss stops active processing, releases state and displays a reload-required error. No automatic device switching, hidden reduced batch or precision fallback. User may explicitly select a lower batch size if their hardware cannot sustain 4; this is scheduling configuration, not quality degradation.

## 13. Project layout

```text
semanticlens/
  SPEC.md
  index.html
  package.json
  package-lock.json
  tsconfig.json
  vite.config.ts
  tools/
    export_tipsv2.py
    requirements.txt
  public/models/tipsv2-b14/
  src/
    main.ts
    style.css
    ui/
      controls.ts
      viewport-input.ts
    shared/
      protocol.ts
      config.ts
      geometry.ts
    engine/
      worker.ts
      scheduler.ts
      gpu.ts
      image.ts
      models/
        manifest.ts
        tipsv2.ts
        tokenizer.ts
      field/
        layout.ts
        indexer.ts
        merge.ts
        persistence.ts
      search/
        query.ts
        reference.ts
        candidates.ts
      render/
        camera.ts
        renderer.ts
      shaders/
        preprocess.wgsl
        accumulate.wgsl
        normalize.wgsl
        similarity.wgsl
        reference.wgsl
        overlay.wgsl
```

Import WGSL as raw text via Vite. Use `@webgpu/types` if needed by TypeScript. Pin npm/runtime and Python packages when the selected exports are integrated; don't invent a verified version combination. Keep model loading, GPU resource management, semantic indexing, querying and UI independent modules with typed contracts. Do not introduce a general plugin system or unnecessary abstraction in P0.

## 14. Performance targets and observability

Reference environment: desktop Chromium, discrete GPU roughly RTX 3060 12 GB class, hardware WebGPU and `shader-f16`. The following are targets only, not measured outcomes.

| Metric | Target |
|---|---|
| Initial supported size | 24 MP, max 8192 per axis |
| Index 4096×4096 at full resolution | <60 s after models initialized (121 tiles) |
| Warm text query end-to-end | <300 ms |
| Warm reference query | <100 ms |
| GPU field scoring | <30 ms for 4096² |
| Pan/zoom and threshold overlay | 60 FPS when hardware/queue permit |
| Repeat image open | No vision inference when cache valid |
| Per-query full-field CPU transfer | 0 bytes |
| User image/query network traffic | 0 bytes |

Record model download bytes and duration, model initialization, batch size, tiles/s, preprocessing/vision/merge times, field allocation size, persistence time, cache hit, text encode/score/render latency and adapter info where available. Separate cold initialization from warm query timing. Display elapsed measurements; don't report predicted VRAM as measured GPU memory. GPU timestamp queries are optional diagnostics when available; otherwise measure submission-to-completion with an appropriate synchronization point, not just dispatch time. Avoid inserting timing stalls into production render loop. Model assets (~392 MB nominal weights) and 448px attention computation make first-run and indexing performance the primary unknowns.

## 15. Implementation order and completion criteria

1. **Model integration gate.** Produce only FP16 graphs and tokenizer assets; ensure native 1024×768 spatial features and matching text projection, fixed preprocessing, dynamic batch and WebGPU GPU-buffer compatibility. Establish strict GPU execution and actual operator support. Resolve graph incompatibility before building around it.
2. **Viewer.** Import an image at full resolution, display it, and maintain exact source coordinates under zoom/pan/selection.
3. **Indexer.** GPU preprocess batches, execute vision model, accumulate overlapping features, normalize and persist chunked fields. Implement cancellation and resource cleanup.
4. **Text search.** Encode queries, GPU-score the whole field and render aligned overlay with interactive threshold and opacity.
5. **Reference search and regions.** Pool selection features, rank candidate components and navigate to them.
6. **Persistence and UX.** Reopen cached fields without re-indexing; expose progress, errors, cancellation and deletion.
7. **P1 optional features.** Integrate SlimSAM only after core workflow is usable; Qwen verification and saved layers afterward.

Completion means a user can open an ordinary local image, index it at native resolution in FP16, repeatedly search its visual contents by text or selected region without re-running image inference, change display settings without inference, and reopen the same indexed image locally. No network transfer of user data. No unannounced fallback. These are acceptance criteria for the implementer/user; this specification does not include executed tests or benchmark results.

Use three representative demo images supplied or licensed for use: aerial photograph (pools/buildings), dense illustrated scene (distinctive character or object), circuit-board photograph (repeated components). These illustrate cross-domain behavior, not guaranteed performance. Model quality and hardware behavior must determine which demos are practical.

## 16. Known risks and explicit design decisions

- TIPSv2's upstream dense patch/text representations are documented; the exact custom FP16 WebGPU graph has not been produced or executed here. Existing ONNX exports establish feasibility of conversion, not browser GPU compatibility. Native Transformers APIs and exported graph operators must be checked against pinned revisions. This is the only blocking prerequisite to the chosen architecture.
- FP16 immediately is a deliberate decision. No FP32 model reference deployment or runtime fallback; FP32 numerical reductions remain mandatory for the semantic field. Performance and embedding quality are unmeasured.
- Fixed 448px context/14px lattice gives native spatial sampling, but may miss tiny, very large, unusual or ambiguous objects. High-quality single-resolution indexing does not imply exhaustive detection. No coarse or multi-scale inference is included.
- Prototype limits, fixed batch default, 64-cell chunks, black transparency background, provisional thresholds, text-on-completion behavior and native WebGPU renderer are engineering choices made to keep the first implementation bounded; they may be revised explicitly after real use.
- Browser GPU limits, storage quotas, model initialization, device loss and cache availability can affect usability. Explicit errors, not hidden backend or quality changes, are required.
- No commercial model redistribution has taken place. License and notice compliance must precede publication.

## 17. Primary references

- TIPSv2 official checkpoint, model card, license, preprocessing and spatial feature examples: https://huggingface.co/google/tipsv2-b14
- TIPSv2 paper: https://arxiv.org/abs/2604.12012
- Project: https://gdm-tipsv2.github.io/
- Transformers native model documentation: https://huggingface.co/docs/transformers/model_doc/tipsv2
- Independent dense ONNX export (reference only, not a runtime dependency): https://huggingface.co/Armaggheddon/tips-v2-b14-onnx
- Separate ONNX export (reference only; not evidence of dense browser support): https://huggingface.co/AX1Y2JP/tipsv2-b14-ONNX
- ORT WebGPU inference and GPU I/O binding: https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html
- ORT WebGPU device options: https://onnxruntime.ai/docs/api/js/interfaces/InferenceSession.WebGpuExecutionProviderOption.html
- ORT web configuration: https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html
- WebGPU specification: https://www.w3.org/TR/webgpu/
- Transformers.js: https://huggingface.co/docs/transformers.js/
- Optional SlimSAM: https://huggingface.co/Xenova/slimsam-77-uniform
- Optional Qwen: https://huggingface.co/onnx-community/Qwen3.5-0.8B-ONNX-OPT

---

**Core principle:** encode once, query many times. A semantic field is an image-aligned texture of meaning; the model builds it, the GPU searches it, and the viewer makes it tangible.
