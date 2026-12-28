"""Combine a supervised text ranker with optional local image/text embeddings."""
import json
import re
import numpy as np
from matching import compare, encode, predict
from vision import MODEL, text_vector

W = json.loads((MODEL.parent/'parameters'/'weights.json').read_text(encoding='utf8'))
TREES = json.loads((MODEL.parent/'parameters'/'forest.json').read_text(encoding='utf8'))
METRICS = json.loads((MODEL.parent/'results'/'metrics.json').read_text(encoding='utf8'))


def structured(features):
    if METRICS['selected']=='model':
        return predict(W['weights'],features)
    values=np.asarray(features,np.float32).tolist()
    total=0
    for tree in TREES:
        left,right,idx,threshold,prob=tree[0]
        while left!=-1:
            node=left if values[idx]<=threshold else right
            left,right,idx,threshold,prob=tree[node]
        total+=prob
    return total/len(TREES)


def scale(value,low,high):
    return min(1.,max(0.,(float(value)-low)/(high-low)))


def visual_scores(image,text,other_image,other_text):
    # Cosine ranges differ between modalities. These are ranking heuristics.
    comparisons=[]
    if image is not None and other_image is not None:
        comparisons.append(('照片相似',scale(image@other_image,.40,1.),.55))
    if text is not None and other_image is not None:
        comparisons.append(('文字对照片',scale(text@other_image,.30,.49),.18))
    if image is not None and other_text is not None and (text is not None or other_image is None):
        comparisons.append(('照片对文字',scale(image@other_text,.30,.56),.18))
    return comparisons


def combine(parts):
    return sum(value*w for _,value,w in parts)/sum(w for _,_,w in parts)


def local_clues(text):
    labels=set(re.findall(r'雏菊|山峰|花朵|玫瑰|卡通|海浪|树叶|彩虹|圆点|字母|蝴蝶|猫咪|小猫|笑脸',text))
    words=set(re.findall('[a-zA-Z]{3,}[0-9]*',text.lower()))
    return labels,words


def search(query,posts,image=None,regions=None,fetch=None):
    source=encode(query,W['idf'])
    words=text_vector(query['text']) if query['text'] else None
    results=[]
    labels,words_seen=local_clues(query['text'])
    for item,description,picture in posts:
        if item['kind']==query['kind'] or item['closed']:
            continue
        if query['category'] and item['category']!=query['category']:
            continue
        inputs,reasons=compare(source,encode(item,W['idf']))
        parts=visual_scores(image,words,picture,description)
        other=item.pop('_regions',None)
        if regions is not None and isinstance(other,int):
            other=fetch(other)
        if regions is not None and other is not None:
            # Compare corresponding zones, while allowing for small shifts.
            sim=regions@other.T
            val=.7*sim.diagonal().mean()+.3*sim.max(axis=1).mean()
            parts.append(('局部外观',scale(val,.62,1.),.48))
            if val>.84:reasons.insert(0,'局部外观相似')
        if words is not None:
            patterns,lettering=local_clues(item['text'])
            for name,a,b in [('图案',labels,patterns),('印字',words_seen,lettering)]:
                if a and b:
                    common=sorted(a&b)
                    if common:
                        parts.append((name+'重合',1.,.24))
                        reasons.insert(0,name+'相符（'+common[0][:18]+'）')
                    elif name=='图案':
                        parts.append(('图案重合',.15,.12))
                        reasons.append('图案不同')
            parts.append(('特征匹配',structured(inputs),.46))
            parts.append(('语义相似',scale(words@description,.38,.91),.20))
            if source['marks']:
                # Missing information is weaker than a match, stronger than a conflict.
                parts.append(('独特标记',1. if inputs[5] else 0. if inputs[6] else .5,.14))
        else:
            reasons=[r for r in reasons if '日期' not in r and '区域' not in r and '相差' not in r]
        if not parts:
            continue
        score=combine(parts)
        evidence={name:round(value*100,1) for name,value,_ in parts}
        if any(name=='照片相似' and value>.72 for name,value,_ in parts):
            reasons.insert(0,'照片相似')
        results.append(dict(item,score=round(100*score,2),reasons=reasons,evidence=evidence))
    return sorted(results,key=lambda r:(-r['score'],-r['id']))
