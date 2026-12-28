"""16 pairs of independently illustrated concepts, not photographs of the same real object."""
import json
import numpy as np
from vision import ROOT, MODEL, index, image_vector, read_image, text_vector, describe
from search import visual_scores,combine

NAMES=['黑色折伞带黄色星星挂件','黑色折叠伞有粉色手绳','黑色弯柄长伞','蓝色折叠伞',
       '白色无线耳机和充电盒','头戴式黑色耳机','绿色保温杯上贴笑脸','粉色金属水壶',
       '挂小熊的钥匙串','蓝色工作证卡套','深蓝色双肩包','向日葵帆布手提袋',
       '绿色线圈本','白色充电宝','黑框眼镜','米色棒球帽']


def main():
    records=[]
    gallery=index()['images'][1:]
    for i,name in enumerate(NAMES):
        im=image_vector(read_image((ROOT.parent/'Dataset'/'queries'/f'query{i}.jpg').read_bytes()))
        text=text_vector(name)
        entry=dict(id=i,description=name,auto=describe(im)[1])
        for mode,a,b in [('image',im,None),('text',None,text),('both',im,text)]:
            scores=[combine(visual_scores(a,b,candidate,None)) for candidate in gallery]
            order=np.argsort(-np.array(scores),kind='stable').tolist()
            entry[mode]=order.index(i)+1
        records.append(entry)
    metrics={mode:{'top1':sum(r[mode]==1 for r in records),'top3':sum(r[mode]<=3 for r in records)}
             for mode in ('image','text','both')}
    print(metrics)
    (ROOT/'results'/'photos.json').write_text(json.dumps(dict(metrics=metrics,queries=records),indent=2,ensure_ascii=False),encoding='utf8')


if __name__=='__main__':
    main()
