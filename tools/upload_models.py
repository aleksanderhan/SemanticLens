#!/usr/bin/env python3
"""Upload exported model sets to a Hugging Face model repository for the hosted demo.

GitHub Pages cannot serve the model files (a site is limited to 1 GB and a file
to 100 MB). The Hugging Face Hub serves large files with cross-origin and HTTP
range support, which is what the browser needs.

  huggingface-cli login
  python tools/upload_models.py --repo <user>/semanticlens-models

Then build the site with VITE_MODEL_BASE=https://huggingface.co/<user>/semanticlens-models/resolve/main/
(the Pages workflow reads it from the repository variable MODEL_BASE).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CARD = """---
license: other
license_name: mixed-nvidia-open-model-apache-2.0-mit
library_name: onnx
tags: [webgpu, onnx, open-vocabulary-segmentation]
---

# SemanticLens model sets

FP16 ONNX graphs for the SemanticLens browser demo, exported by `tools/export_radseg.py`.
Each directory is one encoder; its `manifest.json` lists every file with its SHA-256,
and its `NOTICE` file states the sources and the modifications.

{sets}

Licences of the parts: C-RADIO by NVIDIA under the
[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/);
SigLIP 2 text encoder and tokenizer by Google, Apache-2.0; Segment Anything mask decoder by Meta, Apache-2.0;
RADSeg method by Alama et al., MIT. No endorsement by NVIDIA, Google or Meta is implied.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="Hugging Face model repository, <user>/<name>")
    parser.add_argument("--models", type=Path, default=Path("public/models"))
    parser.add_argument("--encoder", nargs="*", help="Encoder ids to upload; default: every exported schema-3 set")
    parser.add_argument("--private", action="store_true", help="Create the repository private (the public demo cannot read it)")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    found = {}
    for manifest in sorted(args.models.glob("*/manifest.json")):
        data = json.loads(manifest.read_text())
        if data.get("schemaVersion") == 3 and (not args.encoder or data["id"] in args.encoder):
            found[manifest.parent.name] = data
    if not found or (args.encoder and set(args.encoder) - {m["id"] for m in found.values()}):
        raise SystemExit(f"No matching exported model sets under {args.models}. Run tools/export_radseg.py first.")

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    sets = "\n".join(f"- `{name}/`: {m['label']} ({m['checkpoint']}), text model `{m['sources']['text']}`" for name, m in found.items())
    api.upload_file(path_or_fileobj=CARD.format(sets=sets).encode(), path_in_repo="README.md", repo_id=args.repo, repo_type="model")
    for name in found:
        print(f"Uploading {name}…", flush=True)
        api.upload_folder(folder_path=str(args.models / name), path_in_repo=name, repo_id=args.repo, repo_type="model")
    print(f"Done. Model base URL: https://huggingface.co/{args.repo}/resolve/main/")


if __name__ == "__main__":
    main()
