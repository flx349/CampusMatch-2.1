"""Generate synthetic, labelled lost/found groups. No personal information is used."""
import json
import random
from datetime import date, timedelta
from pathlib import Path
from matching import PLACES, MARKS

DATA = Path(__file__).resolve().parents[1] / "Dataset"
NAMES = {
    "雨伞": ["晴雨伞", "折叠伞", "自动伞", "折伞"],
    "耳机": ["无线耳机", "耳机盒", "蓝牙耳机", "耳机"],
    "水杯": ["保温杯", "杯子", "水壶", "水杯"],
    "钥匙": ["一串钥匙", "门钥匙", "宿舍钥匙", "钥匙串"],
    "证件": ["学生证", "饭卡", "校园卡", "一卡通"],
    "背包": ["书包", "双肩包", "背包", "帆布包"],
    "书本": ["笔记本", "练习册", "教材", "课本"],
    "眼镜":["眼镜","眼镜盒","近视镜"], "衣帽":["棒球帽","帽子","鸭舌帽"],
    "数码配件": ["移动电源", "充电宝", "U盘", "充电器"]
}
HINTS = ["自习时落下了", "寻找", "有没有人看见", "丢了", "找不到我的"]
FOUND = ["捡到", "拾到", "有人落下了", "发现", "代为保管"]
PALETTE = ["黑", "白", "蓝", "灰", "绿", "红", "紫"]
DETAILS = [s for s in MARKS if s not in ("贴纸", "格纹")]
VARIANTS = {"月亮":"月牙", "星星":"五角星", "小猫":"猫咪", "兔子":"小兔"}
SYNONYMS = {"雨伞":["伞"], "耳机":["耳机"], "水杯":["杯子"], "钥匙":["钥匙"],
            "证件":["证件"], "背包":["包"], "书本":["书"], "眼镜":["眼镜"],"衣帽":["帽子"],"数码配件":["电子配件"]}



STYLE = {
    '雨伞':['折叠','长柄'], '耳机':['入耳式','头戴式'], '水杯':['保温款','玻璃款'],
    '钥匙':['金属扣','皮质扣'], '证件':['皮质卡套','塑料卡套'], '背包':['双肩款','帆布款'],
    '书本':['线圈本','活页本'], '数码配件':['磁吸款','有线款'], '眼镜':['圆框','方框'], '衣帽':['棒球款','针织款']
}


def generate():
    groups = []
    for fold in range(7):
        rng = random.Random(26271 + fold)
        for category, names in NAMES.items():
            group = dict(fold=fold, category=category, lost=[], found=[])
            # Pairs of distinct objects deliberately share type, area, date and color.
            for slot in range(11):
                area = rng.choice(PLACES[:9])
                day = date(2026,fold+1,rng.randint(1,23))
                color = rng.choice(PALETTE)
                for j, mark in enumerate(rng.sample(DETAILS,2)):
                    name, style = rng.choice(names), rng.choice(STYLE[category])
                    floor = rng.choice("一二三四五")+"楼" if area in PLACES[:4]+['实验楼','宿舍区'] else ''
                    key = f"{fold}-{category}-{slot}-{j}"
                    for side in ('lost','found'):
                        found = side == 'found'
                        place = rng.choice(PLACES[:9]) if found and rng.random()<.18 else area
                        delta = rng.choice([0,0,0,1,1,2]) if found else 0
                        shown = rng.choice(PALETTE) if found and rng.random()<.055 else color
                        item = name if rng.random()<.72 else SYNONYMS[category][0]
                        text = rng.choice(FOUND if found else HINTS)
                        if rng.random()<.85:
                            text += shown+'色'
                        text += item
                        if rng.random()<.72:
                            text += '，'+style
                        if rng.random()<.7:
                            text += '，有'+(VARIANTS.get(mark,mark) if found else mark)+rng.choice(['图案','标志','贴纸'])
                        if floor and area==place and rng.random()<.8:
                            text += '，在'+floor
                        group[side].append(dict(item=key,text=text,area=place,day=(day+timedelta(days=delta)).isoformat()))
            rng.shuffle(group['found'])
            groups.append(group)
    return groups


if __name__=='__main__':
    groups=generate()
    (DATA/'groups.json').write_text(json.dumps(groups,ensure_ascii=False,indent=2),encoding='utf8')
    with (DATA/'labels.jsonl').open('w',encoding='utf8') as out:
        for g in groups:
            for a in g['lost']:
                for b in g['found']:
                    label = int(a['item']==b['item'])
                    hard = not label and a['item'][:-1]==b['item'][:-1]
                    print(json.dumps(dict(lost=a['item'],found=b['item'],label=label,hard=hard),ensure_ascii=False),file=out)

