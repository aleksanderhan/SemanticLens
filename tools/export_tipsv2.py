#!/usr/bin/env python3
"""Export the official TIPSv2 spatial/text space to the SemanticLens FP16 contract.

Build-time only; no Python process is used by the app. The immutable default
checkpoint uses Google's trusted implementation imported from its pinned snapshot.
This produces artifacts for browser validation, not a claim of WebGPU support.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import re
import shutil
import sys
import tempfile
import types
from pathlib import Path

CHECKPOINT = "google/tipsv2-b14"
REVISION = "0e4a47ad9275abd1f0c929fc377c1adc9e78e912"
EXPORT_REVISION = "semanticlens-fp16-v3"
# Prompt ensemble and scoring from Google's TIPSv2 zero-shot segmentation demo
# (https://huggingface.co/spaces/google/TIPSv2). Raw patch-text cosines sit in a
# narrow band (about 0.0 to 0.15) and only mean something relative to other
# prompts, so a text query is scored against these generic alternatives.
TEMPLATES = ["itap of a {}.", "a bad photo of a {}.", "a origami {}.", "a photo of the large {}.", "a {} in a video game.",
             "art of the {}.", "a photo of the small {}.", "a photo of many {}.", "a photo of {}s."]
NEGATIVES = ["background", "surface", "texture", "object", "thing", "floor", "wall", "table", "ground", "sky", "person",
             "building", "plant", "text", "material", "pattern", "shadow", "edge", "color", "stuff"]
CONTRAST_TEMPERATURE = 0.01
CONTRAST_MASK_COSINE = 0.975  # a negative this close to the query is the query itself


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_checkpoint_class(source: Path):
    """Import the pinned implementation without Transformers' dynamic cache.

    HF snapshot files are symlinks into a content-addressed blobs directory.
    Transformers' local-source hashing resolves those links before finding
    relative imports, so it searches for siblings in blobs/ instead of the
    snapshot. A normal Python package import preserves the snapshot paths.
    It also keeps dynamically loaded image/text siblings beside modeling_tips.
    The trusted upstream files and shared HF cache are never modified.
    """
    source = source.absolute()
    name = "_semanticlens_tipsv2_" + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(source)]
        package.__package__ = name
        package.__spec__ = importlib.util.spec_from_loader(name, loader=None, is_package=True)
        sys.modules[name] = package
    return importlib.import_module(f"{name}.modeling_tips").TIPSv2Model


def check_snapshot(source: Path) -> None:
    required = ("config.json", "configuration_tips.py", "modeling_tips.py",
                "image_encoder.py", "text_encoder.py", "tokenizer.model")
    missing = [name for name in required if not (source / name).is_file()]
    if missing:
        raise RuntimeError(f"Incomplete TIPSv2 snapshot; missing: {', '.join(missing)}")
    if not (source / "model.safetensors").is_file():
        raise RuntimeError(
            "This checkpoint revision has no model.safetensors weights. "
            f"Run again with --revision {REVISION}; the previous 9513273 revision contains code only."
        )


def convert_tokenizer(model_path: Path):
    """Convert the checkpoint's SentencePiece BPE, preserving IDs and normalization."""
    from sentencepiece import sentencepiece_model_pb2
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers
    from transformers.tokenization_utils_base import generate_merges

    proto = sentencepiece_model_pb2.ModelProto()
    proto.ParseFromString(model_path.read_bytes())
    if proto.trainer_spec.model_type != sentencepiece_model_pb2.TrainerSpec.BPE:
        raise RuntimeError("Expected the pinned TIPSv2 SentencePiece BPE tokenizer.")
    if proto.trainer_spec.treat_whitespace_as_suffix or not proto.normalizer_spec.escape_whitespaces:
        raise RuntimeError("Unsupported SentencePiece whitespace configuration.")
    vocab = {piece.piece: i for i, piece in enumerate(proto.pieces)}
    # SentencePiece BPE prioritizes piece scores. Control/byte pieces retain
    # their IDs but must not become ordinary text merges or added special tokens.
    scores = {p.piece: p.score for p in proto.pieces if p.type in (1, 4)}
    excluded = {p.piece for p in proto.pieces if p.type not in (1, 4)}
    tokenizer = Tokenizer(models.BPE(
        vocab=vocab, merges=generate_merges(vocab, scores, skip_tokens=excluded),
        unk_token=proto.trainer_spec.unk_piece, fuse_unk=True,
        byte_fallback=proto.trainer_spec.byte_fallback,
    ))
    steps = []
    if proto.normalizer_spec.precompiled_charsmap:
        steps.append(normalizers.Precompiled(proto.normalizer_spec.precompiled_charsmap))
    if proto.normalizer_spec.remove_extra_whitespaces:
        steps.extend([normalizers.Replace(Regex(" {2,}"), " "), normalizers.Strip()])
    tokenizer.normalizer = normalizers.Sequence(steps)
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(
        replacement="▁", prepend_scheme="always" if proto.normalizer_spec.add_dummy_prefix else "never",
    )
    tokenizer.decoder = decoders.Sequence([
        decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(),
        decoders.Strip(" ", left=1 if proto.normalizer_spec.add_dummy_prefix else 0, right=0),
    ])
    return tokenizer


# ONNX Runtime keeps Shape/Gather/Concat chains that compute Reshape targets (and
# every int64 Cast) on the CPU provider. The browser session forbids that
# provider, so the deployment graphs must contain no runtime shape arithmetic.
FOLD_LIMIT = 1 << 16  # never duplicate weights; only shape/mask arithmetic is folded


def _static_shapes(model):
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {}
    for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output):
        t = v.type.tensor_type
        if t.HasField("shape") and all(d.HasField("dim_value") for d in t.shape.dim):
            shapes[v.name] = [d.dim_value for d in t.shape.dim]
    return shapes


def fold(model, opset):
    """Fold all input-independent nodes, treating graph input shapes as static."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    from onnx.reference import ReferenceEvaluator
    graph = model.graph
    const = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    while True:
        shapes = _static_shapes(model)
        keep, changed = [], False
        for node in graph.node:
            value = None
            if node.op_type == "Constant":
                attr = node.attribute[0]
                if attr.name == "value":
                    const[node.output[0]] = numpy_helper.to_array(attr.t)
            elif node.op_type == "Shape" and node.input[0] in shapes and not node.attribute:
                value = [np.array(shapes[node.input[0]], dtype=np.int64)]
            elif all(i in const for i in node.input if i) and sum(const[i].size for i in node.input if i) <= FOLD_LIMIT:
                feeds = {i: const[i] for i in node.input if i}
                inputs = [helper.make_tensor_value_info(k, helper.np_dtype_to_tensor_dtype(v.dtype), v.shape) for k, v in feeds.items()]
                outputs = [helper.make_empty_tensor_value_info(o) for o in node.output]
                mini = helper.make_model(helper.make_graph([node], "fold", inputs, outputs), opset_imports=[helper.make_opsetid("", opset)])
                value = [np.asarray(v) for v in ReferenceEvaluator(mini).run(None, feeds)]
            if value is None:
                keep.append(node)
                continue
            changed = True
            for name, array in zip(node.output, value):
                const[name] = array
                graph.initializer.append(numpy_helper.from_array(array, name))
        del graph.node[:]
        graph.node.extend(keep)
        if not changed:
            break
    # Dead code elimination.
    live, nodes = {o.name for o in graph.output}, []
    for node in reversed(graph.node):
        if any(o in live for o in node.output):
            nodes.append(node)
            live.update(i for i in node.input if i)
    nodes.reverse()
    del graph.node[:]
    graph.node.extend(nodes)
    inits = [i for i in graph.initializer if i.name in live]
    del graph.initializer[:]
    graph.initializer.extend(inits)
    del graph.value_info[:]
    return model


def set_batch(model, value):
    for v in list(model.graph.input) + list(model.graph.output):
        dim = v.type.tensor_type.shape.dim[0]
        dim.Clear()
        if isinstance(value, int):
            dim.dim_value = value
        else:
            dim.dim_param = value
    del model.graph.value_info[:]


def freeze(model, opset, dynamic_batch):
    """Return a graph with constant Reshape targets and no shape arithmetic."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    if not dynamic_batch:
        return fold(model, opset)
    one, two = onnx.ModelProto(), onnx.ModelProto()
    one.CopyFrom(model); two.CopyFrom(model)
    set_batch(one, 1); set_batch(two, 2)
    fold(one, opset); fold(two, opset)
    if [(n.op_type, list(n.input), list(n.output)) for n in one.graph.node] != [(n.op_type, list(n.input), list(n.output)) for n in two.graph.node]:
        raise RuntimeError("Graph structure depends on batch size; cannot freeze shapes")
    a = {i.name: numpy_helper.to_array(i) for i in one.graph.initializer}
    b = {i.name: numpy_helper.to_array(i) for i in two.graph.initializer}
    differs = {k for k in a if a[k].shape != b[k].shape or not np.array_equal(a[k], b[k], equal_nan=True)}
    graph, source = one.graph, one.graph.input[0]
    rank = len(source.type.tensor_type.shape.dim)
    extra, nodes, tiled = [], [], {}
    for node in graph.node:
        for slot, name in enumerate(node.input):
            if name not in differs:
                continue
            x, y = a[name], b[name]
            fresh = f"{name}_batch"
            if node.op_type == "Reshape" and slot == 1:
                # Batch stays the leading dimension: infer it, or copy it (0) when
                # the traced target already infers another dimension.
                if x.shape != y.shape or (x[0], y[0]) != (1, 2) or not np.array_equal(x[1:], y[1:]) or (x[1:] == 0).any() or (x[1:] < 0).sum() > 1:
                    raise RuntimeError(f"Unsupported batch-dependent Reshape at {node.name}: {x} / {y}")
                if name not in tiled:
                    lead = 0 if (x[1:] < 0).any() else -1
                    extra.append(numpy_helper.from_array(np.concatenate([[lead], x[1:]]).astype(np.int64), fresh))
                    tiled[name] = fresh
            elif x.ndim and x.shape[0] == 1 and y.shape == (2, *x.shape[1:]) and x.dtype.kind == "f" and np.array_equal(y, np.repeat(x, 2, 0)):
                # A constant repeated per batch item (class/register tokens):
                # constant + zeros[B,1,…] derived from the graph input on GPU, so
                # no Shape node, Expand target or int64 arithmetic remains.
                if name not in tiled:
                    p = fresh
                    extra += [numpy_helper.from_array(np.zeros(rank - 1, np.int64), p + "_s"), numpy_helper.from_array(np.ones(rank - 1, np.int64), p + "_e"),
                              numpy_helper.from_array(np.arange(1, rank, dtype=np.int64), p + "_a"),
                              numpy_helper.from_array(np.array([-1] + [1] * (x.ndim - 1), np.int64), p + "_r"),
                              numpy_helper.from_array(np.zeros((), x.dtype), p + "_z")]
                    nodes += [helper.make_node("Slice", [source.name, p + "_s", p + "_e", p + "_a"], [p + "_slice"], name=p + "/Slice"),
                              helper.make_node("Reshape", [p + "_slice", p + "_r"], [p + "_col"], name=p + "/Reshape"),
                              helper.make_node("Mul", [p + "_col", p + "_z"], [p + "_zero"], name=p + "/Mul"),
                              helper.make_node("Add", [name, p + "_zero"], [fresh], name=p + "/Add")]
                    tiled[name] = fresh
            else:
                raise RuntimeError(f"Batch-dependent constant {name} feeds unsupported {node.op_type} {node.name}")
            node.input[slot] = tiled[name]
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    graph.initializer.extend(extra)
    live = {i for n in graph.node for i in n.input}
    inits = [i for i in graph.initializer if i.name in live]
    del graph.initializer[:]
    graph.initializer.extend(inits)
    set_batch(one, "batch")
    return one


def check_static(model):
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    banned = {"Shape", "Size", "ConstantOfShape", "Range", "NonZero"}
    found = sorted({n.op_type for n in model.graph.node if n.op_type in banned})
    if found:
        raise RuntimeError(f"Runtime shape operators remain: {found}")
    const = {i.name for i in model.graph.initializer} | {o for n in model.graph.node if n.op_type == "Constant" for o in n.output}
    for n in model.graph.node:
        if n.op_type in ("Reshape", "Expand", "Tile") and n.input[1] not in const:
            raise RuntimeError(f"{n.op_type} {n.name} has a runtime-computed shape")


def widen(model, ops=("MatMul", "Gemm", "Conv")):
    """Run the long dot products in FP32 while weights and activations stay FP16.

    ONNX Runtime's WebGPU kernels accumulate these sums in half precision. On
    real tiles that left the worst patch at cosine 0.97 to the FP32 model
    (mean 0.999); with FP32 accumulation it is 0.9998, for about 10% more time.
    The runtime folds the weight casts once at session creation.
    """
    import onnx
    from onnx import TensorProto, helper
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    types = {v.name: v.type.tensor_type.elem_type for v in [*inferred.graph.value_info, *inferred.graph.input, *inferred.graph.output]}
    types.update({i.name: i.data_type for i in model.graph.initializer})
    types.update({n.output[0]: n.attribute[0].t.data_type for n in model.graph.node if n.op_type == "Constant" and n.attribute[0].name == "value"})
    nodes, wide = [], {}
    for node in model.graph.node:
        if node.op_type in ops and any(types.get(i) == TensorProto.FLOAT16 for i in node.input):
            for slot, name in enumerate(node.input):
                if types.get(name) == TensorProto.FLOAT16:
                    if name not in wide:
                        wide[name] = f"{name}_fp32"
                        nodes.append(helper.make_node("Cast", [name], [wide[name]], to=TensorProto.FLOAT, name=f"{name}/widen"))
                    node.input[slot] = wide[name]
            outputs = list(node.output)
            for slot, name in enumerate(outputs):
                node.output[slot] = f"{name}_wide"
            nodes.append(node)
            nodes += [helper.make_node("Cast", [f"{name}_wide"], [name], to=TensorProto.FLOAT16, name=f"{name}/narrow") for name in outputs]
        else:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REVISION, help="Immutable 40-character official checkpoint commit")
    parser.add_argument("--output", type=Path, default=Path("public/models/tipsv2-b14"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Offline export device only; never affects browser inference")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be an immutable checkpoint commit, not main or a tag")

    import numpy as np
    import onnx
    import sentencepiece as spm
    import torch
    from huggingface_hub import snapshot_download

    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    torch.backends.mha.set_fastpath_enabled(False)
    source = Path(snapshot_download(CHECKPOINT, revision=args.revision, local_files_only=args.local_files_only))
    check_snapshot(source)
    # Execute only the implementation in this official, immutable snapshot.
    # Direct class loading avoids both symlink resolution and unpinned sibling downloads.
    model_class = load_checkpoint_class(source)
    config = model_class.config_class.from_pretrained(source, local_files_only=True)
    model, loading_info = model_class.from_pretrained(
        source, config=config, dtype=torch.float16, local_files_only=True,
        use_safetensors=True, output_loading_info=True,
    )
    if any(loading_info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Checkpoint weights do not exactly match the pinned implementation: {loading_info}")
    # The upstream custom text modules explicitly construct FP32 layers, which
    # can override from_pretrained(dtype=...). Enforce the export contract on
    # the loaded modules before executing either tower.
    model = model.eval().to(device=args.device, dtype=torch.float16)
    if not all(hasattr(model, key) for key in ("encode_image", "encode_text", "text_encoder")):
        raise RuntimeError("This revision does not expose the pinned official encode_image / encode_text implementation. Do not substitute generic hidden states.")
    text = model.text_encoder
    for key in ("token_embedding", "pos_embedder", "transformer", "ln_final", "scale_sqrt_depth", "embedding_dim"):
        if not hasattr(text, key):
            raise RuntimeError(f"Upstream text implementation changed: missing {key}")

    def unit(value):
        value = value.float()
        return (value / value.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)).half()

    vit = model.vision_encoder
    last = vit.blocks[-1]
    for owner, key in ((vit, "prepare_tokens_with_masks"), (vit, "norm"), (vit, "num_register_tokens"), (last, "norm1"), (last, "norm2"),
                       (last, "ls1"), (last, "ls2"), (last, "mlp"), (last.attn, "qkv"), (last.attn, "proj")):
        if not hasattr(owner, key):
            raise RuntimeError(f"Upstream vision implementation changed: missing {key}")

    class Vision(torch.nn.Module):
        """Value-attention patch features, as in Google's zero-shot segmentation demo.

        encode_image().patch_tokens are tuned for dense prediction heads; their
        cosine to text barely separates regions. In the last block the official
        recipe drops the query/key mixing and keeps each token's own value
        projection, which is the representation aligned with encode_text.
        """
        def __init__(self):
            super().__init__()
            self.vit = vit

        def forward(self, pixel_values):
            x = self.vit.prepare_tokens_with_masks(pixel_values)
            for block in self.vit.blocks[:-1]:
                x = block(x)
            width = last.attn.qkv.in_features
            # qkv packs [query | key | value] along the channel axis.
            value = last.attn.qkv(last.norm1(x))[..., 2 * width:]
            x = x + last.ls1(last.attn.proj(value))
            x = x + last.ls2(last.mlp(last.norm2(x)))
            return unit(self.vit.norm(x)[:, 1 + self.vit.num_register_tokens:])

    class Text(torch.nn.Module):
        """The pinned encode_text tower, with explicit FP16 positions/masks.

        The official tower has no additional text projection: encode_text returns
        text_encoder directly. Preserve its sqrt-depth embedding scale, sinusoidal
        positions, masked transformer, final norm and masked mean. The original
        Python wrapper creates FP32 positions/masks, which promote half activations;
        cast these explicitly and accumulate the final mean/normalization in FP32.
        """
        def __init__(self):
            super().__init__()
            self.tower = text
            self.register_buffer("positions", text.pos_embedder(seq_length=64).to(device=args.device, dtype=torch.float16))
            # WebGPU has no int64 Cast kernel. A Gather lookup with the int64
            # mask as indices yields the same FP16 0/1 mask on GPU.
            self.register_buffer("mask_values", torch.tensor([0, 1], device=args.device, dtype=torch.float16))

        def forward(self, input_ids, attention_mask):
            mask = self.mask_values[attention_mask]
            x = self.tower.token_embedding(input_ids)
            if self.tower.scale_sqrt_depth:
                x = x * (self.tower.embedding_dim ** 0.5)
            x = (x + self.positions).permute(1, 0, 2)
            x = self.tower.transformer(x, mask.permute(1, 0)).permute(1, 0, 2)
            x = self.tower.ln_final(x).float()
            pooled = (x * mask.float().unsqueeze(-1)).sum(1) / (mask.float().sum(1, keepdim=True) + 1e-8)
            return unit(pooled)

    vision, text_graph = Vision().eval(), Text().eval()
    sp = spm.SentencePieceProcessor(model_file=str(source / "tokenizer.model"))
    tokenizer = convert_tokenizer(source / "tokenizer.model")
    phrases = ["swimming pool", "A RED CAR", " café\tbuilding\n", "電路板", "a small component on a circuit board", "🐈 cat", "pool " * 100]
    fixtures = []
    for phrase in phrases:
        official = sp.encode(phrase.lower(), add_bos=False, add_eos=False)[:64]
        rust = tokenizer.encode(phrase.lower(), add_special_tokens=False).ids[:64]
        if official != rust:
            raise RuntimeError(f"Tokenizer conversion changed official token IDs for {phrase!r}")
        ids = official + [0] * (64 - len(official))
        fixtures.append({"text": phrase, "input_ids": ids, "attention_mask": [int(i != 0) for i in ids]})

    def encode(phrase):
        official = sp.encode(phrase.lower(), add_bos=False, add_eos=False)[:64]
        ids = torch.tensor([official + [0] * (64 - len(official))], dtype=torch.int64, device=args.device)
        return text_graph(ids, (ids != 0).long()).float()

    # Same arithmetic as the browser: mean of the FP16 unit outputs, renormalized.
    negatives = torch.cat([unit(torch.cat([encode(t.format(word)) for t in TEMPLATES]).mean(0, keepdim=True)) for word in NEGATIVES])

    args.output.mkdir(parents=True, exist_ok=True)
    # Only publish a manifest after every graph/check succeeds. Never retain a
    # stale success marker when regenerating assets in place.
    (args.output / "manifest.json").unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="semanticlens-export-") as temp:
        out = Path(temp)
        (out / "onnx").mkdir()
        tokenizer.save(str(out / "tokenizer.json"))
        # Transformers.js only prepends the Metaspace marker when the legacy
        # add_prefix_space field is present; current tokenizers omits it.
        saved = json.loads((out / "tokenizer.json").read_text())
        saved["pre_tokenizer"]["add_prefix_space"] = saved["pre_tokenizer"]["prepend_scheme"] != "never"
        (out / "tokenizer.json").write_text(json.dumps(saved, ensure_ascii=False))
        config = {"tokenizer_class": "PreTrainedTokenizer", "model_max_length": 64,
                  "padding_side": "right", "truncation_side": "right",
                  "pad_token": sp.id_to_piece(0), "unk_token": sp.id_to_piece(sp.unk_id()),
                  "add_bos_token": False, "add_eos_token": False}
        (out / "tokenizer_config.json").write_text(json.dumps(config, indent=2) + "\n")
        (out / "tokenizer_fixtures.json").write_text(json.dumps(fixtures, ensure_ascii=False, indent=2) + "\n")
        pixels = torch.rand(1, 3, 448, 448, dtype=torch.float16, device=args.device)
        ids = torch.tensor([fixtures[0]["input_ids"]], dtype=torch.int64, device=args.device)
        mask = (ids != 0).long()
        patch = vision(pixels)
        embedding = text_graph(ids, mask)
        if patch.shape != (1, 1024, 768) or embedding.shape != (1, 768):
            raise RuntimeError(f"Unexpected shared-space shapes: {patch.shape}, {embedding.shape}")
        for value in (patch, embedding):
            if value.dtype != torch.float16 or not torch.isfinite(value).all():
                raise RuntimeError("FP16 wrapper produced invalid embeddings")
            torch.testing.assert_close(value.float().norm(dim=-1), torch.ones_like(value[..., 0]).float(), atol=0.002, rtol=0)

        graphs = [
            ("vision", vision, (pixels,), ["pixel_values"], ["patch_embeddings"],
             {"pixel_values": {0: "batch"}, "patch_embeddings": {0: "batch"}}),
            ("text", text_graph, (ids, mask), ["input_ids", "attention_mask"], ["text_embeddings"], None),
        ]
        for kind, wrapper, inputs, input_names, output_names, dynamic_axes in graphs:
            path = out / "onnx" / f"{kind}_model_fp16.onnx"
            print(f"Exporting {kind} FP16 graph…", flush=True)
            torch.onnx.export(wrapper, inputs, str(path), input_names=input_names, output_names=output_names,
                              opset_version=18, dynamic_axes=dynamic_axes, dynamo=False,
                              do_constant_folding=True, external_data=False)
            graph = widen(freeze(onnx.load(path), 18, dynamic_batch=dynamic_axes is not None))
            onnx.checker.check_model(graph, full_check=True)
            check_static(graph)
            onnx.save(graph, path)
            if any(n.domain not in ("", "ai.onnx") for n in graph.graph.node):
                raise RuntimeError("Custom operators are not permitted in the exported graphs")
            for node in graph.graph.output:
                if node.type.tensor_type.elem_type != onnx.TensorProto.FLOAT16:
                    raise RuntimeError("Only FP16 embedding outputs are allowed")
            floating_weights = [w for w in graph.graph.initializer if len(w.dims) >= 2 and np.prod(w.dims) > 4096]
            if any(w.data_type != onnx.TensorProto.FLOAT16 for w in floating_weights):
                raise RuntimeError("Large FP32 weight tensor found; this is not the FP16 deployment contract")
            # Bundle small deterministic parity vectors, not a second model.
            sample = wrapper(*inputs).detach().cpu().numpy().astype("<f2")
            (out / f"{kind}_expected.bin").write_bytes(sample.tobytes())
        (out / "contrast_negatives.bin").write_bytes(negatives.cpu().numpy().astype("<f2").tobytes())
        (out / "vision_input.bin").write_bytes(pixels.cpu().numpy().astype("<f2").tobytes())
        (out / "text_input.json").write_text(json.dumps({"input_ids": ids.cpu().tolist()[0], "attention_mask": mask.cpu().tolist()[0]}))

        # License must be present before the artifact set is considered complete.
        license_path = next((p for p in (source / "LICENSE", source / "LICENSE.txt") if p.exists()), None)
        if license_path:
            shutil.copyfile(license_path, out / "LICENSE")
        else:
            # Keep cached/offline exports offline, including the license step.
            shutil.copyfile(Path(__file__).parent / "licenses" / "Apache-2.0.txt", out / "LICENSE")
        original_notice = (source / "NOTICE").read_text() if (source / "NOTICE").exists() else ""
        (out / "NOTICE").write_text(original_notice + "\nTIPSv2 by Google DeepMind. Copyright Google LLC.\n"
            "Modified for SemanticLens: independent FP16 ONNX vision/text graphs, explicit FP32 normalization, "
            "value-attention patch features, fixed 448px inputs and 64-token text, converted tokenizer. No endorsement by Google is implied.\n")
        versions = {p: importlib.metadata.version(p) for p in ["torch", "transformers", "onnx", "tokenizers", "huggingface-hub", "numpy", "sentencepiece", "protobuf", "safetensors"]}
        manifest = {
            "schemaVersion": 1, "checkpoint": CHECKPOINT, "revision": args.revision,
            "exporterRevision": EXPORT_REVISION, "exporterSHA256": digest(Path(__file__)), "packages": versions,
            "opset": 18, "precision": "float16", "patchSize": 14, "dimensions": 768,
            "tileSize": 448, "sequenceLength": 64, "patchLayout": "row-major; no prefix tokens",
            "embeddingSpace": f"{CHECKPOINT}@{args.revision}:value-attention-patch-text:fp16-v2",
            "contrast": {"templates": TEMPLATES, "negatives": NEGATIVES, "temperature": CONTRAST_TEMPERATURE,
                         "maskCosine": CONTRAST_MASK_COSINE, "embeddings": "contrast_negatives.bin"},
            "preprocessing": {"range": [0, 1], "layout": "NCHW", "color": "sRGB", "alpha": "black", "resize": False, "normalization": None},
            "tokenizer": {"lowercase": True, "addSpecialTokens": False, "padId": 0, "mask": "input_ids != 0", "truncation": "right", "padding": "right"},
            "contracts": {"vision": {"pixel_values": "float16[B,3,448,448]", "patch_embeddings": "float16[B,1024,768]", "batchRange": [1, 4]},
                          "text": {"input_ids": "int64[1,64]", "attention_mask": "int64[1,64]", "text_embeddings": "float16[1,768]"}},
            "license": "Apache-2.0", "provenance": f"https://huggingface.co/{CHECKPOINT}/tree/{args.revision}",
            "validation": {"onnxChecker": True, "staticShapes": True, "fp32DotProducts": True, "wrapperShapeAndFinite": True, "tokenizerPythonParity": True, "webgpuExecuted": False, "batch2to4Executed": False},
            "artifacts": [{"path": str(p.relative_to(out)), "bytes": p.stat().st_size, "sha256": digest(p)} for p in sorted(out.rglob("*")) if p.is_file()],
        }
        for p in out.iterdir():
            target = args.output / p.name
            if p.is_dir():
                shutil.copytree(p, target, dirs_exist_ok=True)
            else:
                shutil.copy2(p, target)
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Artifacts written to {args.output}. Run the browser model gate before claiming WebGPU compatibility.")


if __name__ == "__main__":
    main()
