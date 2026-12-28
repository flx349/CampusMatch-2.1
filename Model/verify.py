"""Offline evaluation of the shipped forest. Python standard library only."""
import json
import struct
from pathlib import Path
from matching import encode, compare, predict

base = Path(__file__).resolve().parent
def read(name):
    return json.loads((base / name).read_text(encoding="utf-8"))

groups = read("../Dataset/groups.json")
params = read("parameters/weights.json")
trees = read("parameters/forest.json")
ref = read("results/metrics.json")

def forest(features):
    values = struct.unpack("11f", struct.pack("11f", *features))
    total = 0.
    for tree in trees:
        i = 0
        while True:
            left, right, column, threshold, prob = tree[i]
            if left == -1:
                total += prob
                break
            i = left if values[column] <= threshold else right
    return total / len(trees)

ranks = {key: [] for key in ("baseline", "model", "forest")}
for group in groups:
    if group["fold"] != 6:
        continue
    candidates = [(row["item"],encode(row,params["idf"])) for row in group["found"]]
    for query in group["lost"]:
        q = encode(query,params["idf"])
        scores = []
        for item,candidate in candidates:
            features,_ = compare(q,candidate)
            scores.append((item,features[0],predict(params["weights"],features),forest(features)))
        for column,key in enumerate(ranks,1):
            ordered = sorted(scores,key=lambda pair:-pair[column])
            ranks[key].append(1+[pair[0] for pair in ordered].index(query["item"]))
for key,items in ranks.items():
    actual = dict(n=len(items),top1=items.count(1),top3=sum(i<=3 for i in items),
                  mrr=round(sum(1/i for i in items)/len(items),6))
    print(key,actual)
    if actual != ref[key]:
        raise SystemExit("Mismatch: "+key+" expected "+str(ref[key]))
print("PASS")
