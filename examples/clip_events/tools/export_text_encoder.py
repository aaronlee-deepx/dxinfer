#!/usr/bin/env python3
"""Export the text half of a CLIP checkpoint to ONNX, and check the result.

Build-time tool: needs torch, open_clip_torch, onnx and onnxruntime. The app does not.

    python export_text_encoder.py --out ../models/clip-text_vit-b32_datacomp-s34b-b86k.onnx

The text encoder must come from the SAME checkpoint as the image encoder (.dxnn). Two
different CLIP checkpoints have unrelated embedding spaces: the scores look plausible and
mean nothing. --bank compares the export with a prompt_bank.json made for the image encoder
(dx_app ships one for clip-img_vit-b32_256x256_datacomp-s34b-b86k).

ONNX interface
    tokens     int64   [N, 77]   CLIP BPE ids: <start> ... <end>, zero padded
    embedding  float32 [N, 512]  L2-normalised
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import open_clip
import torch

CHECKPOINT = "hf-hub:laion/CLIP-ViT-B-32-256x256-DataComp-s34B-b86K"
OPSET = 17       # both limits keep the file loadable by ONNX Runtime 1.20,
MAX_IR = 10      # the version the DX-RT 3.5.0 Windows package ships


class TextEncoder(torch.nn.Module):
    def __init__(self, clip):
        super().__init__()
        self.clip = clip

    def forward(self, tokens):
        return self.clip.encode_text(tokens, normalize=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=CHECKPOINT, help="open_clip model id, or local-dir:<path>")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bank", type=Path, help="prompt_bank.json to compare with")
    args = ap.parse_args()

    clip = open_clip.create_model(args.checkpoint).eval().float()
    tokenizer = open_clip.get_tokenizer(args.checkpoint)
    model = TextEncoder(clip).eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sample = tokenizer(["a photo of a dog", "a person lying on the floor"])
    torch.onnx.export(model, (sample,), str(args.out), opset_version=OPSET, dynamo=False,
                      input_names=["tokens"], output_names=["embedding"],
                      dynamic_axes={"tokens": {0: "n"}, "embedding": {0: "n"}})
    m = onnx.load(str(args.out))
    if m.ir_version > MAX_IR:
        m.ir_version = MAX_IR
        onnx.save(m, str(args.out))
    onnx.checker.check_model(str(args.out))

    # the C++ tokenizer derives its whole vocabulary from the merge list
    ranks = tokenizer.bpe_ranks
    merges = args.out.parent / "clip-bpe-merges.txt"
    merges.write_text("#version: 0.2\n" + "".join(" ".join(p) + "\n" for p in sorted(ranks, key=ranks.get)),
                      encoding="utf-8", newline="\n")

    # ONNX vs PyTorch, with batch sizes other than the traced one
    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    prompts = ["a photo", "a dog", "a person wearing a red jacket, standing next to a bicycle!",
               "an empty room", "two people shaking hands", "smoke or fire in a building", "word " * 90]
    for batch in (prompts[:1], prompts):
        tokens = tokenizer(batch)
        with torch.no_grad():
            want = model(tokens).numpy()
        got = sess.run(None, {"tokens": tokens.numpy()})[0]
        worst = float(np.abs(want - got).max())
        print(f"ONNX vs PyTorch, batch {len(batch)}: largest difference {worst:.2e}")
        if worst > 1e-4:
            raise SystemExit("FAILED: the export does not reproduce the checkpoint")

    if args.bank:
        bank = json.loads(args.bank.read_text(encoding="utf-8"))
        want = np.asarray(bank["embeddings"], np.float32)
        got = sess.run(None, {"tokens": tokenizer(bank["prompts"]).numpy()})[0]
        cos = (want * got).sum(1) / np.linalg.norm(want, axis=1)
        print(f"ONNX vs {args.bank.name} ({bank['checkpoint']}): lowest cosine {cos.min():.6f} over {len(cos)} prompts")
        if cos.min() < 0.999:
            raise SystemExit("FAILED: the bank was made from another checkpoint")

    print(f"wrote {merges}")
    print(f"wrote {args.out}  {args.out.stat().st_size / 1e6:.0f} MB, opset {OPSET}, IR {m.ir_version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
