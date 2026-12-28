"""Offline Chinese CLIP inference, prompt classification and short Chinese captions."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
from io import BytesIO
import json
import re
import unicodedata

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'visual'
WEB = ROOT.parent / 'Dataset' / 'gallery'
SAMPLES = ['umbrella.png'] + [str(i)+'.jpg' for i in range(16)]
CLASSES = {
    "雨伞":["折叠雨伞","长柄雨伞","打开的雨伞"],
    "耳机":["无线蓝牙耳机充电盒","头戴式耳机","有线耳机"],
    "水杯":["保温杯","水杯","水壶","马克杯"],
    "钥匙":["一串钥匙","钥匙扣"],
    "证件":["学生证卡套","校园卡","身份证件"],
    "背包":["双肩背包","帆布手提袋","书包"],
    "书本":["笔记本","课本","书籍"],
    "数码配件":["充电宝","U盘","数据线","充电器","电脑鼠标"],
    "眼镜":["黑框眼镜","眼镜","太阳镜"],
    "衣帽":["棒球帽","外套","围巾","手套","运动鞋"],
    "手机":["智能手机","手机壳"],
    "其他":["钱包","手表","文具盒","签字笔","笔记本电脑","平板电脑","自行车","其他物品"]
}
COLORS = list("黑白蓝绿粉紫红黄灰棕橙银")
LABELS = [(cat, label) for cat, values in CLASSES.items() for label in values]
CFG = json.loads((MODEL/'preprocessor_config.json').read_text(encoding='utf8'))
MEAN = np.asarray(CFG["image_mean"], np.float32)
STD = np.asarray(CFG["image_std"], np.float32)
VOCAB = json.loads((MODEL/'tokenizer.json').read_text(encoding='utf8'))['model']['vocab']
LOCK = Lock()


@lru_cache(maxsize=1)
def session():
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 4
    settings.inter_op_num_threads = 1
    settings.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(MODEL/'model_quantized.onnx'),settings,providers=['CPUExecutionProvider'])


def tokenize(text):
    # Chinese characters and punctuation each form one token. Latin runs use WordPiece.
    text = unicodedata.normalize('NFKC', text).lower()
    ids = [VOCAB['[CLS]']]
    for word in re.findall(r'[a-z0-9]+|[^\s]', text):
        start = 0
        while start < len(word):
            for stop in range(len(word),start,-1):
                part = ('##' if start else '') + word[start:stop]
                if part in VOCAB:
                    ids.append(VOCAB[part])
                    start = stop
                    break
            else:
                ids.append(VOCAB['[UNK]'])
                break
    return ids[:51]+[VOCAB['[SEP]']]


def infer(texts, pictures, output):
    seqs = [tokenize(t) for t in texts]
    tokens = np.zeros((len(seqs),max(map(len,seqs))),np.int64)
    for row, seq in zip(tokens,seqs):
        row[:len(seq)] = seq
    inputs = {'input_ids':tokens,'attention_mask':(tokens!=0).astype(np.int64),'pixel_values':pictures}
    opts = ort.RunOptions()
    opts.only_execute_path_to_fetches = True
    with LOCK:
        vectors = session().run([output],inputs,opts)[0]
    return vectors / np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-8)


def texts(lines):
    return np.vstack([infer(lines[i:i+16], np.zeros((1,3,224,224),np.float32),'text_embeds')
                      for i in range(0,len(lines),16)])


@lru_cache(maxsize=384)
def text_vector(line):
    return texts([line])[0]


def read_image(data):
    try:
        with Image.open(BytesIO(data),formats=['JPEG','PNG','WEBP']) as src:
            if min(src.size)<32 or src.width*src.height>25000000:
                raise ValueError("图片过小或超过 2500 万像素。")
            image = ImageOps.exif_transpose(src).convert('RGB')
            image.thumbnail((1280,1280))
            return image
    except (OSError,Image.DecompressionBombError) as exc:
        raise ValueError("请使用有效的 JPG、PNG 或 WebP 图片。") from exc


def image_vector(image):
    rgb = np.asarray(image.resize((224,224),Image.Resampling.BICUBIC),dtype=np.float32)
    pixels = ((rgb / 255 - MEAN) / STD).transpose(2,0,1)[None]
    return infer(['图片'],pixels,'image_embeds')[0]


def build_index():
    names = [v for _,v in LABELS]
    classes = texts(['一张'+v+'的照片' for v in names]) + texts(names)
    classes /= np.linalg.norm(classes,axis=1,keepdims=True)
    colors = texts([c+'色的'+v for v in names for c in COLORS]).reshape(len(names),len(COLORS),-1)
    vectors = np.stack([image_vector(read_image((WEB/p).read_bytes())) for p in SAMPLES])
    np.savez_compressed(MODEL/'vision.npz',classes=classes,colors=colors,images=vectors)


@lru_cache(maxsize=1)
def index():
    with np.load(MODEL/'vision.npz') as data:
        return {k:data[k] for k in data.files}


def describe(vector):
    scores = index()['classes'] @ vector
    i = int(scores.argmax())
    cat, name = LABELS[i]
    colors = index()['colors'][i] @ vector
    best, second = np.argsort(colors)[-2:][::-1]
    color = COLORS[best]+'色' if colors[best]-colors[second] > .004 else ''
    if name=='黑框眼镜':
        color = ''
    if scores[i]<.18:
        return '其他','物品类别待核实'
    return cat, color+name


if __name__=='__main__':
    build_index()
    for filename, vector in zip(SAMPLES,index()['images']):
        print(filename,describe(vector),round(float(max(index()['classes']@vector)),3))
