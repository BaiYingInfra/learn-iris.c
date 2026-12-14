"""Exercise the actual loader without fetching or touching any weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def check(binary, root, unsupported):
    output = root / "unused.png"
    result = subprocess.run(
        [binary, "-d", root, "-p", "a red cube", "-W", "1280", "-H", "720",
         "-s", "8", "-S", "42", "-o", output],
        capture_output=True, text=True, timeout=20,
    )
    expected = ("Unsupported transformer architecture: " + unsupported
                if unsupported else "Failed to load VAE")
    if result.returncode != 1 or expected not in result.stderr or output.exists():
        raise RuntimeError(f"expected {expected!r}, got {result!r}")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("qwen", type=Path, help="official Diffusers configuration directory")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "transformer").mkdir()
        for name, digest in [
            ("model_index.json", "97e2febeb19d93cb41fa44807cde8bd42757950b5dffeacdb0331fb2d390cf20"),
            ("transformer/config.json", "2c567038ca190824728844b8d06d94ae02360e668707afd9734e789a7eb58ce3"),
        ]:
            data = (args.qwen / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"unexpected configuration: {name}")
            (root / name).write_bytes(data)
        print(check(binary, root, "QwenImage21Transformer2DModel"))
        (root / "model_index.json").unlink()
        count = 0
        for name in (None, "Flux2Transformer2DModel", "ZImageTransformer2DModel",
                     "Flux3Transformer2DModel", "QwenImage21Transformer2DModel",
                     "OtherTransformer2DModel", "Flux2Transformer2DModelX"):
            for heads in (24, 32, 48):
                obj = {"num_attention_heads": heads}
                if name:
                    obj["_class_name"] = name
                if name == "ZImageTransformer2DModel":
                    obj["cap_feat_dim"] = 2560
                if heads == 32:
                    obj = dict(reversed(list(obj.items())))
                (root / "transformer/config.json").write_text(
                    json.dumps(obj, indent=2 if heads == 32 else None,
                               separators=(",", ": " if heads == 48 else ":")))
                unsupported = name if name in {
                    "QwenImage21Transformer2DModel", "OtherTransformer2DModel",
                    "Flux2Transformer2DModelX"} else None
                check(binary, root, unsupported)
                count += 1
        print(f"loader cases passed: {count}, generated images: 0")


if __name__ == "__main__":
    main()
