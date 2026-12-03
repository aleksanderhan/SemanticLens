#!/usr/bin/env python3
"""Export a RADSeg+ model set (C-RADIO encoder, SigLIP 2 text, SAM decoder) as FP16 ONNX.

RADSeg (https://radseg-ovss.github.io, MIT) is a training-free recipe on NVIDIA
C-RADIO: the SigLIP 2 summary head applied to every patch token gives dense
language-aligned features, a self-correlating attention replaces the last
block's attention, and RADIO's SAM adaptor feeds the original SAM mask decoder.

Each entry of ENCODERS is one model set the app can switch to. Graphs written
(all FP16 weights, static shapes, no CPU operators); W is the encoder's backbone
width, D its language feature width and T its text model's token width:
  vision       [B,3,512,512] pixels in 0..1   -> [B,1024,W] backbone patch features
  sam_vision   [1,3,1024,1024] + valid mask   -> [1,256,64,64] SAM image embedding
  head         [1024,W] aggregated features   -> [1024,D] unit language features
  text         [1,64,T] token embeddings      -> [1,D] unit text feature
  sam_decoder  embedding, point+box, mask     -> [1,1,256,256] logits, [1,1] IoU
The SAM embedding always comes from C-RADIOv3-B, the RADIO model with a SAM
adaptor that fits the original SAM decoder; C-RADIOv4 was distilled from SAM 3.
When the encoder is that same model, vision and sam_vision share one weight
file. The 256k-row token table is written separately so the browser reads only
the rows a query uses.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import string
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from export_tipsv2 import check_static, digest, freeze, widen  # noqa: E402

RADIO_REPO = "NVlabs/RADIO"
RADIO_COMMIT = "4ffaf15d0ff48197c194e306772bdb5fb92db230"
# Encoder id -> RADIO version, its SigLIP 2 adaptor and the text model RADIO pairs with it,
# backbone and language feature widths, and whether RADSeg's self-correlating attention replaces the last block's.
ENCODERS = {
    "radseg-b16": {"label": "C-RADIOv3-B", "version": "c-radio_v3-b", "adaptor": "siglip2",
                   "text": "google/siglip2-so400m-patch16-naflex", "width": 768, "dimensions": 1152, "scra": True},
    # On the test photo the larger model is best with the global aggregation alone.
    "radseg-so400m16": {"label": "C-RADIOv4-SO400M", "version": "c-radio_v4-so400m", "adaptor": "siglip2-g",
                        "text": "google/siglip2-giant-opt-patch16-384", "width": 1152, "dimensions": 1536, "scra": False},
}
MASK_VERSION = "c-radio_v3-b"
SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
SAM_SHA256 = "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e"
EXPORT_REVISION = "semanticlens-radseg-fp16-v2"
TILE, PATCH, TOKENS, ROWS, SAM_SIDE = 512, 16, 64, 1024, 1024
SCRA_SCALE = SCGA_SCALE = 10.0
TEMPLATES = ["itap of a {}.", "a bad photo of a {}.", "a origami {}.", "a photo of the large {}.", "a {} in a video game.",
             "art of the {}.", "a photo of the small {}.", "a photo of many {}.", "a photo of {}s."]
# A text query is scored against the image's own distribution of similarities.
SCORE = {"center": 1.5, "slope": 3.0}
REFINE = {"threshold": 0.5, "maskScale": 0.005, "iou": 0.9, "minimumCells": 2, "maximumRegions": 32}


def canonicalize(text: str) -> str:
    """SigLIP 2 text canonicalisation, as in RADIO's adaptor: no punctuation, lowercase."""
    return " ".join(text.replace("_", " ").translate(str.maketrans("", "", string.punctuation)).lower().split())


def hoist(model):
    """Turn Constant nodes into initializers so weights can be shared and stored externally."""
    keep = []
    for node in model.graph.node:
        if node.op_type == "Constant" and node.attribute[0].name == "value":
            tensor = model.graph.initializer.add()
            tensor.CopyFrom(node.attribute[0].t)
            tensor.name = node.output[0]
        else:
            keep.append(node)
    del model.graph.node[:]
    model.graph.node.extend(keep)
    return model


def externalize(models, directory: Path, name: str, minimum: int = 4096) -> None:
    """Move large initializers of several graphs into one file, storing equal tensors once."""
    import hashlib
    import onnx
    offsets, size = {}, 0
    with open(directory / name, "wb") as file:
        for model in models:
            for init in model.graph.initializer:
                if len(init.raw_data) < minimum:
                    continue
                key = (hashlib.sha256(init.raw_data).hexdigest(), init.data_type)
                if key not in offsets:
                    offsets[key] = (size, len(init.raw_data))
                    file.write(init.raw_data)
                    size += len(init.raw_data)
                    pad = -size % 16
                    file.write(b"\0" * pad)
                    size += pad
                offset, length = offsets[key]
                init.ClearField("raw_data")
                init.data_location = onnx.TensorProto.EXTERNAL
                del init.external_data[:]
                for k, v in (("location", name), ("offset", str(offset)), ("length", str(length))):
                    entry = init.external_data.add()
                    entry.key, entry.value = k, v


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", choices=list(ENCODERS), default="radseg-b16")
    parser.add_argument("--output", type=Path, help="Default: public/models/<encoder>")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda", help="Offline export device only")
    parser.add_argument("--sam-checkpoint", type=Path, default=Path.home() / ".cache/semanticlens/sam_vit_h_4b8939.pth")
    parser.add_argument("--only", nargs="*", help="Debug: export only these graphs to --output/onnx, no manifest")
    args = parser.parse_args()
    spec = ENCODERS[args.encoder]
    WIDTH, DIMENSIONS = spec["width"], spec["dimensions"]
    args.output = args.output or Path("public/models") / args.encoder

    import numpy as np
    import onnx
    import torch
    from segment_anything import sam_model_registry

    F = torch.nn.functional
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    dev = args.device
    if not args.sam_checkpoint.exists():
        args.sam_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(SAM_URL, str(args.sam_checkpoint))
    if digest(args.sam_checkpoint) != SAM_SHA256:
        raise RuntimeError("SAM checkpoint does not match the official ViT-H SHA-256")

    import transformers
    shared = spec["version"] == MASK_VERSION
    if shared and not spec["scra"]:
        raise RuntimeError("The mask backbone uses self-correlating attention; an encoder sharing it must too")
    # Record which text checkpoint RADIO actually loads, so the manifest cannot misname it.
    requested, original = [], transformers.AutoModel.from_pretrained
    transformers.AutoModel.from_pretrained = lambda name, *a, **k: (requested.append(name), original(name, *a, **k))[1]
    try:
        radio = torch.hub.load(f"{RADIO_REPO}:{RADIO_COMMIT}", "radio_model", version=spec["version"], progress=False,
                               trust_repo=True, adaptor_names=[spec["adaptor"]] + (["sam"] if shared else [])).eval()
    finally:
        transformers.AutoModel.from_pretrained = original
    mask_radio = radio if shared else torch.hub.load(f"{RADIO_REPO}:{RADIO_COMMIT}", "radio_model", version=MASK_VERSION, progress=False,
                                                     trust_repo=True, adaptor_names=["sam"]).eval()
    language, sam_adaptor = radio.adaptors[spec["adaptor"]], mask_radio.adaptors["sam"]
    radio.adaptors = mask_radio.adaptors = None
    vit = radio.model
    for model in (radio, mask_radio):
        if model.patch_size != PATCH or not isinstance(model.feature_normalizer, torch.nn.Identity):
            raise RuntimeError("Unexpected C-RADIO configuration")
    if vit.embed_dim != WIDTH or WIDTH % 128 or DIMENSIONS % 128 or requested != [spec["text"]]:
        raise RuntimeError(f"Unexpected C-RADIO configuration: width {vit.embed_dim}, text model {requested}")
    tokenizer, text_model = language.tokenizer._proc.tokenizer, language.text_model
    sam = sam_model_registry["vit_h"](checkpoint=str(args.sam_checkpoint)).eval()
    neck, prompt, decoder = sam.image_encoder.neck, sam.prompt_encoder, sam.mask_decoder

    def unit(value):
        value = value.float()
        return (value / value.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)).half()

    class SelfCorrelatingAttention(torch.nn.Module):
        """RADSeg SCRA: the block's own attention output decides, per head, which tokens are averaged."""
        def __init__(self, attention):
            super().__init__()
            self.qkv, self.proj, self.heads = attention.qkv, attention.proj, attention.num_heads

        def forward(self, x, *_, **__):
            b, n, c = x.shape
            split = lambda t: t.reshape(b, n, self.heads, c // self.heads).transpose(1, 2)
            q, k, v = (split(t) for t in self.qkv(x).chunk(3, dim=-1))
            join = lambda t: t.transpose(1, 2).reshape(b, n, c)
            first = self.proj(join(F.softmax(q @ k.transpose(-1, -2) * (c // self.heads) ** -0.5, dim=-1) @ v))
            tokens = unit(split(first))
            similar = (tokens @ tokens.transpose(-1, -2)).float() * SCRA_SCALE
            similar = similar.masked_fill(similar < 0, float("-inf"))
            return self.proj(join(F.softmax(similar, dim=-1).half() @ v))

    if spec["scra"]:
        vit.blocks[-1].attn = SelfCorrelatingAttention(vit.blocks[-1].attn)
    if not shared:
        mask_radio.model.blocks[-1].attn = SelfCorrelatingAttention(mask_radio.model.blocks[-1].attn)
    for module in (radio, mask_radio, language.head_mlp, sam_adaptor.feat_mlp, text_model, neck, prompt.mask_downscaling, decoder):
        module.to(device=dev, dtype=torch.float16)
    prompt.to(dev)
    for module in (radio, mask_radio, language, sam_adaptor, sam):
        module.requires_grad_(False)  # traced through closures, so weights become graph constants

    def patches(model, sides):
        """Patch features of a RADIO model at fixed input sizes."""
        model.input_conditioner.dtype = torch.float16
        # Interpolate RADIO's position table once per fixed input size, so the graphs
        # carry a small FP16 constant and no runtime Resize of the 128x128 table.
        generator = model.model.patch_generator
        positions = {(side, side): generator._get_pos_embeddings(1, (side, side)).clone() for side in sides}
        generator._get_pos_embeddings = lambda batch, dims, flatten=True: positions[tuple(int(d) for d in dims)]
        return lambda pixels: model.model.forward_features(model.input_conditioner(pixels))[:, generator.num_skip:]

    backbone = patches(radio, (TILE // PATCH, SAM_SIDE // PATCH) if shared else (TILE // PATCH,))
    mask_backbone = backbone if shared else patches(mask_radio, (SAM_SIDE // PATCH,))

    class Vision(torch.nn.Module):
        def forward(self, pixel_values):
            return backbone(pixel_values)

    class SamVision(torch.nn.Module):
        """RADIO features mapped into SAM's embedding space; cells outside the image are zeroed as in RADSeg."""
        def forward(self, pixel_values, valid):
            side = SAM_SIDE // PATCH
            features = sam_adaptor.feat_mlp(mask_backbone(pixel_values)).reshape(1, side, side, -1).permute(0, 3, 1, 2)
            return neck(features * valid)

    class Head(torch.nn.Module):
        def forward(self, features):
            return unit(language.head_mlp(features))

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("positions", text_model.embeddings.position_embedding.weight[None].clone())

        def forward(self, token_embeddings):
            x = text_model.encoder(inputs_embeds=token_embeddings + self.positions).last_hidden_state
            return unit(text_model.head(text_model.final_layer_norm(x)[:, -1]))

    class SamDecoder(torch.nn.Module):
        """SAM prompt encoder and mask decoder for one positive point plus one box and a coarse mask."""
        def __init__(self):
            super().__init__()
            labels = torch.cat([prompt.point_embeddings[i].weight for i in (1, 2, 3)]).float()
            self.register_buffer("labels", labels[None])
            self.register_buffer("dense", prompt.get_dense_pe().half())

        def forward(self, image_embeddings, point_coords, mask_input):
            sparse = prompt.pe_layer.forward_with_coords(point_coords + 0.5, (SAM_SIDE, SAM_SIDE)) + self.labels
            masks, iou = decoder(image_embeddings=image_embeddings, image_pe=self.dense, sparse_prompt_embeddings=sparse.half(),
                                 dense_prompt_embeddings=prompt.mask_downscaling(mask_input), multimask_output=False)
            return masks, iou

    # SAM repeats the image embedding once per prompt; with a single prompt that is
    # the identity, and tracing it would add shape arithmetic.
    torch.repeat_interleave = lambda value, repeats, dim=0: value

    def ids_for(texts):
        return tokenizer([canonicalize(t) for t in texts], return_tensors="pt", max_length=TOKENS, padding="max_length", truncation=True)["input_ids"]

    table = text_model.embeddings.token_embedding.weight
    phrases = ["swimming pool", "A RED CAR", " café\tbuilding\n", "電路板", "a small component, on a circuit-board!", "🐈 cat", "pool " * 100]
    fixtures = [{"text": p, "canonical": canonicalize(p), "input_ids": ids_for([p])[0].tolist()} for p in phrases]

    side = SAM_SIDE // PATCH
    pixels = torch.rand(1, 3, TILE, TILE, dtype=torch.float16, device=dev)
    sam_pixels = torch.rand(1, 3, SAM_SIDE, SAM_SIDE, dtype=torch.float16, device=dev)
    valid = torch.zeros(1, 1, side, side, dtype=torch.float16, device=dev)
    valid[:, :, :48] = 1
    sam_pixels = sam_pixels * F.interpolate(valid.float(), scale_factor=PATCH).half()
    wrappers = {"vision": Vision().eval(), "sam_vision": SamVision().eval(), "head": Head().eval(), "text": Text().eval().to(dev), "sam_decoder": SamDecoder().eval().to(dev)}
    features = wrappers["vision"](pixels)
    embedding = wrappers["sam_vision"](sam_pixels, valid)
    ids = ids_for([TEMPLATES[1].format("chip")]).to(dev)
    coarse = torch.zeros(1, 1, 256, 256, dtype=torch.float16, device=dev)
    coarse[:, :, 60:120, 80:150] = REFINE["maskScale"]
    points = torch.tensor([[[460.0, 360.0], [320.0, 240.0], [600.0, 480.0]]], device=dev)
    inputs = {
        "vision": ((pixels,), ["pixel_values"], ["patch_features"], {"pixel_values": {0: "batch"}, "patch_features": {0: "batch"}}),
        "sam_vision": ((sam_pixels, valid), ["pixel_values", "valid"], ["image_embeddings"], None),
        "head": ((features[0],), ["features"], ["language_features"], None),
        "text": ((table[ids],), ["token_embeddings"], ["text_embeddings"], None),
        "sam_decoder": ((embedding, points, coarse), ["image_embeddings", "point_coords", "mask_input"], ["low_res_logits", "iou"], None),
    }
    expected = {kind: wrappers[kind](*inputs[kind][0]) for kind in wrappers}
    shapes = {"vision": (1, ROWS, WIDTH), "sam_vision": (1, 256, side, side), "head": (ROWS, DIMENSIONS), "text": (1, DIMENSIONS)}
    for kind, shape in shapes.items():
        if expected[kind].shape != shape or expected[kind].dtype != torch.float16 or not torch.isfinite(expected[kind]).all():
            raise RuntimeError(f"{kind} wrapper produced {expected[kind].shape} {expected[kind].dtype}")
    if expected["sam_decoder"][0].shape != (1, 1, 256, 256) or not all(torch.isfinite(v).all() for v in expected["sam_decoder"]):
        raise RuntimeError("SAM decoder wrapper produced invalid output")
    # The FP16 wrappers must agree with the unmodified upstream text path.
    reference = unit(language.encode_text({"input_ids": ids}))
    if F.cosine_similarity(reference.float(), expected["text"].float()).item() < 0.999:
        raise RuntimeError("Text wrapper does not match the upstream SigLIP 2 text model")

    kinds = args.only or list(wrappers)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.only:
        (args.output / "manifest.json").unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="semanticlens-export-") as temp:
        out = Path(temp)
        (out / "onnx").mkdir()
        graphs = {}
        for kind in kinds:
            tensors, input_names, output_names, dynamic_axes = inputs[kind]
            path = out / "onnx" / f"{kind}_raw.onnx"
            print(f"Exporting {kind} FP16 graph…", flush=True)
            torch.onnx.export(wrappers[kind], tensors, str(path), input_names=input_names, output_names=output_names, opset_version=18,
                              dynamic_axes=dynamic_axes, dynamo=False, do_constant_folding=True, external_data=False)
            graph = widen(freeze(hoist(onnx.load(path)), 18, dynamic_batch=dynamic_axes is not None), ops=("MatMul", "Gemm", "Conv", "ConvTranspose"))
            path.unlink()
            check_static(graph)
            if any(n.domain not in ("", "ai.onnx") for n in graph.graph.node):
                raise RuntimeError("Custom operators are not permitted in the exported graphs")
            if any(o.type.tensor_type.elem_type != onnx.TensorProto.FLOAT16 for o in graph.graph.output):
                raise RuntimeError("Only FP16 outputs are allowed")
            if any(w.data_type != onnx.TensorProto.FLOAT16 for w in graph.graph.initializer if len(w.dims) >= 2 and np.prod(w.dims) > 4096 and w.data_type != onnx.TensorProto.FLOAT):
                raise RuntimeError("Unexpected large non-float weight tensor")
            wide = [(w.name, list(w.dims)) for w in graph.graph.initializer if w.data_type == onnx.TensorProto.FLOAT and np.prod(w.dims) > 1 << 16]
            if wide:
                raise RuntimeError(f"Large FP32 weight tensor found; this is not the FP16 deployment contract: {wide}")
            graphs[kind] = graph
            raw = lambda v: v.detach().cpu().numpy().astype("<f4" if v.dtype == torch.float32 else "<f2").tobytes()
            for name, tensor in zip(input_names, tensors):
                (out / f"{kind}_{name}.bin").write_bytes(raw(tensor))
            result = expected[kind] if isinstance(expected[kind], tuple) else (expected[kind],)
            for name, tensor in zip(output_names, result):
                (out / f"{kind}_{name}.expected.bin").write_bytes(raw(tensor))
        files = {"vision.bin": ("vision", "sam_vision") if shared else ("vision",), "mask.bin": () if shared else ("sam_vision",), "text.bin": ("text",)}
        groups = {name: [k for k in members if k in graphs] for name, members in files.items()}
        for name, members in groups.items():
            if members:
                externalize([graphs[k] for k in members], out / "onnx", name)
        for kind, graph in graphs.items():
            path = out / "onnx" / f"{kind}_fp16.onnx"
            onnx.save(graph, path)
            onnx.checker.check_model(str(path), full_check=True)

        if not args.only:
            (out / "text_embeddings.bin").write_bytes(table.detach().cpu().numpy().astype("<f2").tobytes())
            tokenizer.save_pretrained(str(out / "tokenizer"))
            shutil.move(str(out / "tokenizer" / "tokenizer.json"), out / "tokenizer.json")
            shutil.rmtree(out / "tokenizer")
            (out / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizer", "model_max_length": TOKENS,
                "padding_side": "right", "truncation_side": "right", "pad_token": tokenizer.pad_token, "eos_token": tokenizer.eos_token,
                "unk_token": tokenizer.unk_token}, indent=2) + "\n")
            (out / "tokenizer_fixtures.json").write_text(json.dumps(fixtures, ensure_ascii=False, indent=2) + "\n")
            licenses = Path(__file__).parent / "licenses"
            shutil.copyfile(licenses / "Apache-2.0.txt", out / "LICENSE-Apache-2.0")
            (out / "NOTICE").write_text(
                f"{' and '.join(dict.fromkeys([spec['label'], 'C-RADIOv3-B']))} by NVIDIA, NVIDIA Open Model License (https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).\n"
                "SigLIP 2 text encoder and tokenizer by Google, Apache-2.0. Segment Anything mask decoder by Meta, Apache-2.0.\n"
                "RADSeg method (self-correlating attention and aggregation, SAM refinement) by Alama et al., MIT.\n"
                "Modified for SemanticLens: FP16 ONNX graphs with FP32 dot products, fixed input sizes, token table split from the text graph, "
                "single-prompt SAM decoder. No endorsement by NVIDIA, Google or Meta is implied.\n")
            packages = ["torch", "transformers", "onnx", "tokenizers", "huggingface-hub", "numpy", "protobuf", "safetensors", "timm", "einops", "open_clip_torch", "segment-anything"]
            manifest = {
                "schemaVersion": 3, "family": "radseg", "id": args.encoder, "label": spec["label"],
                "parameters": sum(p.numel() for p in vit.parameters()),
                "checkpoint": f"{RADIO_REPO}:{spec['version']}", "revision": RADIO_COMMIT,
                "exporterRevision": EXPORT_REVISION, "exporterSHA256": digest(Path(__file__)),
                "packages": {p: importlib.metadata.version(p) for p in packages},
                "opset": 18, "precision": "float16", "patchSize": PATCH, "width": WIDTH, "dimensions": DIMENSIONS, "tileSize": TILE,
                "sequenceLength": TOKENS, "headRows": ROWS, "patchLayout": "row-major; no prefix tokens",
                "embeddingSpace": f"{RADIO_REPO}:{spec['version']}@{RADIO_COMMIT}:radseg-{'scra-' if spec['scra'] else ''}scga-{spec['adaptor']}:fp16-v1",
                "aggregation": {"scale": SCGA_SCALE, "selfCorrelatingAttention": spec["scra"]},
                "query": {"templates": TEMPLATES, "score": SCORE},
                "sam": {"side": SAM_SIDE, "grid": side, "channels": 256, "maskSide": 256, **REFINE},
                "preprocessing": {"range": [0, 1], "layout": "NCHW", "color": "sRGB", "alpha": "black", "resize": False, "normalization": "in graph"},
                "tokenizer": {"canonicalize": "replace _ with space; strip ASCII punctuation; lowercase; collapse whitespace",
                              "addSpecialTokens": True, "padId": tokenizer.pad_token_id, "eosId": tokenizer.eos_token_id,
                              "truncation": "right", "padding": "right", "vocabulary": table.shape[0], "width": table.shape[1], "embeddings": "text_embeddings.bin"},
                "graphs": {kind: {"path": f"onnx/{kind}_fp16.onnx",
                                  "externalData": next((n for n, members in groups.items() if kind in members), None),
                                  "inputs": {n: {"type": "float32" if t.dtype == torch.float32 else "float16", "shape": list(t.shape), "fixture": f"{kind}_{n}.bin"}
                                             for n, t in zip(inputs[kind][1], inputs[kind][0])},
                                  "outputs": {n: {"shape": list(t.shape), "fixture": f"{kind}_{n}.expected.bin"}
                                              for n, t in zip(inputs[kind][2], expected[kind] if isinstance(expected[kind], tuple) else (expected[kind],))}}
                           for kind in wrappers},
                "batchRange": [1, 4],
                "license": "NVIDIA Open Model License; Apache-2.0; MIT", "provenance": f"https://github.com/{RADIO_REPO}/tree/{RADIO_COMMIT}",
                "sources": {"text": spec["text"], "mask": f"{RADIO_REPO}:{MASK_VERSION}", "sam": SAM_URL, "samSHA256": SAM_SHA256, "method": "https://github.com/RADSeg-OVSS/RADSeg"},
                "validation": {"onnxChecker": True, "staticShapes": True, "fp32DotProducts": True, "wrapperShapeAndFinite": True, "webgpuExecuted": False},
                "artifacts": [{"path": str(p.relative_to(out)), "bytes": p.stat().st_size, "sha256": digest(p)} for p in sorted(out.rglob("*")) if p.is_file()],
            }
        for p in out.iterdir():
            target = args.output / p.name
            if p.is_dir():
                shutil.copytree(p, target, dirs_exist_ok=True)
            else:
                shutil.copy2(p, target)
        if not args.only:
            (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Artifacts written to {args.output}. Run the browser model gate before claiming WebGPU compatibility.")


if __name__ == "__main__":
    main()
