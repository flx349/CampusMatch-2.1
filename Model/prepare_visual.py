"""Fetch the original assets, or copy from CampusMatch/model. Verify before writing."""
import argparse, hashlib, io, json, urllib.request, zipfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--local",type=Path,help="Path to CampusMatch/model")
args = parser.parse_args()
dest = Path(__file__).resolve().parent / "visual"
manifest = json.loads((dest/"sources.json").read_text(encoding="utf8"))

def get(url):
    with urllib.request.urlopen(url,timeout=180) as response:
        return response.read()

def digest(data):
    return hashlib.sha256(data).hexdigest()

archive = None
for name, expected in manifest.items():
    target = dest/name
    if target.exists() and digest(target.read_bytes()) == expected:
        print("OK",name)
        continue
    print("Preparing",name,flush=True)
    if args.local:
        data = (args.local/name).read_bytes()
    elif name.startswith("ch_PP"):
        if archive is None:
            meta = json.loads(get("https://pypi.org/pypi/rapidocr-onnxruntime/1.4.4/json"))
            wheel = next(x for x in meta["urls"] if x["filename"].endswith(".whl"))
            archive = zipfile.ZipFile(io.BytesIO(get(wheel["url"])))
        data = archive.read(next(x for x in archive.namelist() if x.endswith("/"+name)))
    elif name=="u2netp.onnx":
        data = get("https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx")
    else:
        path = "onnx/"+name if name.endswith(".onnx") else name
        data = get("https://modelscope.cn/models/Xenova/chinese-clip-vit-base-patch16/resolve/master/"+path)
    if digest(data)!=expected:
        raise SystemExit("SHA-256 mismatch: "+name+". Use --local with original version 2.1.")
    target.write_bytes(data)
print("Visual models ready.")
