"""Shared Chinese text features for offline training and local inference."""
from collections import Counter
from datetime import date
from math import exp, log, sqrt
import re
import unicodedata

CATEGORIES = ["雨伞", "耳机", "水杯", "钥匙", "证件", "背包", "书本", "数码配件", "衣帽", "眼镜", "手机", "其他"]
PLACES = ["图书馆", "第一教学楼", "第二教学楼", "食堂", "宿舍区", "操场", "体育馆", "实验楼", "校门", "其他区域"]
FEATURES = ["描述相似度", "区域一致", "日期接近度", "颜色一致", "颜色冲突", "标记一致", "标记冲突", "款式一致", "款式冲突", "楼层一致", "楼层冲突"]
COLOR_PATTERN = re.compile(r"蓝(?!牙)|白(?!天)|黑(?!板)|金(?!属)|银(?!行)|[绿灰紫红黄粉橙棕]")
MARKS = "月亮 星星 小熊 小猫 兔子 小狗 樱花 爱心 笑脸 贴纸 恐龙 蝴蝶 草莓 熊猫 皮卡丘 向日葵 条纹 格子 小鱼 鲸鱼 海豚 小鸟 小鸭 松鼠 格纹".split()
ALIASES = {"月牙":"月亮", "月亮形":"月亮", "星形":"星星", "五角星":"星星", "猫咪":"小猫",
           "小兔":"兔子", "格纹":"格子", "黑色":"黑", "白色":"白", "蓝色":"蓝",
           "折叠雨伞":"雨伞", "折叠伞":"雨伞", "折伞":"雨伞", "保温杯":"水杯", "双肩包":"背包",
           "饭卡":"校园卡", "无线耳机":"蓝牙耳机", "挂饰":"吊坠", "挂件":"吊坠"}


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    for source, target in ALIASES.items():
        text = text.replace(source, target)
    return re.sub(r"[^\w]", "", text)


def tokens(text):
    text = normalize(text)
    return list(text) + [text[i:i + 2] for i in range(len(text) - 1)]


def fit_idf(records):
    counts = Counter()
    for record in records:
        counts.update(set(tokens(record["text"])))
    return {t: 1 + log((1 + len(records)) / (1 + n)) for t, n in sorted(counts.items())}


STYLES = [("折叠","折伞","三折"),("长柄","直柄"),("入耳","耳塞"),("头戴",),("保温",),("玻璃",),("帆布",),("双肩",),("机械",),("金属",),("皮质",),("塑料",),("圆框",),("方框",),("棒球",),("针织",),("有线",),("无线","蓝牙"),("螺旋","线圈"),("活页",),("磁吸",),("拉链",),("翻盖",)]
FLOORS = str.maketrans("一二三四五六七八九","123456789")


def encode(record, idf):
    text = normalize(record["text"])
    vector = {token: count * idf[token] for token, count in Counter(tokens(text)).items() if token in idf}
    length = sqrt(sum(v*v for v in vector.values())) or 1
    raw = record['text']
    return {
        "styles": {words[0] for words in STYLES if any(word in raw for word in words)},
        "floors": set(re.findall(r"[1-9]楼", raw.translate(FLOORS))),
        "v": {k:v / length for k, v in vector.items()},
        "day": date.fromisoformat(record["day"]),
        "area": record["area"],
        # Decorative colors remain in the semantic text, not the body color.
        "colors": set(COLOR_PATTERN.findall(normalize(re.sub(
            r'(?:^|[，,])[^，,]*点缀(?=[，,]|$)', '', raw)))) if '点缀' in raw else set(COLOR_PATTERN.findall(text)),
        "marks": {m for m in MARKS if m in text and m != "贴纸"},
    }


def compare(a, b):
    similarity = sum(v * b["v"].get(k, 0) for k, v in a["v"].items())
    same_area = a["area"] == b["area"] and a["area"] != "其他区域"
    days = abs((a["day"] - b["day"]).days)
    features = [similarity, int(same_area), 1 / (1 + days)]
    reasons = ["同一区域"] if same_area else []
    if days <= 1:
        reasons.append("日期相同" if days == 0 else "相差 1 天")
    for attr, name in [("colors", "颜色"), ("marks", "标记"), ("styles","款式"), ("floors","楼层")]:
        common = a[attr] & b[attr]
        conflict = bool(a[attr] and b[attr] and not common)
        features.extend([int(bool(common)), int(conflict)])
        if common:
            reasons.append(name + "相符（" + "、".join(sorted(common)) + "）")
        elif conflict:
            reasons.append(name + "不同")
    return features, reasons


def sigmoid(value):
    return 1 / (1 + exp(-max(-40, min(40, value))))


def predict(weights, features):
    return sigmoid(weights[0] + sum(w*x for w, x in zip(weights[1:], features)))


