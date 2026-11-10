"""Download the small OpenCV-4-compatible official YuNet model, verify its LFS SHA."""
import argparse
import hashlib
from pathlib import Path
import urllib.request

URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/"
       "f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/"
       "face_detection_yunet_2023mar.onnx")
SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="weights/face_detection_yunet_2023mar.onnx")
    args = p.parse_args()
    target = Path(args.output)
    if target.exists():
        data = target.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Face detector digest mismatch: {digest}; nothing overwritten")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(data)
    print(f"Verified {target.resolve()} ({len(data)} bytes), sha256={digest}")


if __name__ == "__main__":
    main()
