"""CPU image analysis and local multimodal retrieval on one illustrated sample."""
from vision import ROOT, read_image, image_vector, index, text_vector, SAMPLES
from regions import region_features, analyze_details
from search import search
import numpy as np

im = read_image((ROOT.parent/"Dataset/queries/query6.jpg").read_bytes())
v = image_vector(im)
features = region_features(im)
print(analyze_details(im, v, features))
images = index()["images"]
parts = np.load(ROOT/"visual/regions.npy")
from evaluate_photos import NAMES
def record(i,kind,text):
    return dict(id=i,kind=kind,category="",text=text,area="其他区域",day="2026-12-14",closed=False)
posts = [(dict(record(i,"found",t),_regions=parts[i+1]),text_vector(t),images[i+1])
         for i,t in enumerate(NAMES)]
for row in search(record(-1,"lost","绿色保温杯"),posts,v,features[2])[:3]:
    print(SAMPLES[row["id"]+1], row["text"], row["score"],row["evidence"])
