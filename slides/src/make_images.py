"""Encode the showcase images embedded in the deck as base64 JPEG (slides/src/images.js).

    python slides/src/make_images.py <round2_1024 images dir> slides/src/images.js
Keys are <variant>_<prompt index>. Variants are the folders of the 1024 px quality run (server, 20 prompts x 2 seeds), seed 0.
"""
import base64
import io
import json
import pathlib
import sys

from PIL import Image, ImageChops, ImageFilter, ImageOps

VARIANTS = {
    "bf16": "bf16",                                                              # reference (bf16 eager)
    "fp8L": "fp8_trim_xcudnn_sage2_compile",                                     # fp8 + the same levers
    "stock": "stock",                                                            # stock torchao NVFP4
    "ours": "module_be=cuda_swizzled_concat_selective_trim_xcudnn_sage2_compile",  # final stack F
}
PROMPTS = (7, 0, 4, 13, 10)
SIZE = 260
BIG_PROMPT, BIG = 7, 460


def enc(im):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    root, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    res = {}
    for p in PROMPTS:
        for key, folder in VARIANTS.items():
            im = Image.open(root / folder / f"s0_p{p}.png").convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80)
            res[f"{key}_{p}"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    # enlarged view of one prompt + |image - bf16| difference maps (what LPIPS sees)
    full = {k: Image.open(root / VARIANTS[k] / f"s0_p{BIG_PROMPT}.png").convert("RGB") for k in ("bf16", "stock", "ours")}
    for key, im in full.items():
        res[f"big_{key}"] = enc(im.resize((BIG, BIG), Image.LANCZOS))
    for key in ("stock", "ours"):
        diff = ImageChops.difference(full[key], full["bf16"]).convert("L").filter(ImageFilter.GaussianBlur(2))
        diff = diff.point(lambda v: min(255, v * 3))
        res[f"diff_{key}"] = enc(ImageOps.colorize(diff, black="#0E1A3A", white="#FFC078", mid="#F28C28").resize((BIG, BIG), Image.LANCZOS))
    out.write_text("const IMG=" + json.dumps(res) + ";\n")
    print(len(res), "images,", sum(len(v) for v in res.values()) // 1024, "KB")


if __name__ == "__main__":
    main()
