"""Offline foreground palette, overlapping local descriptors and pattern prompts."""
from functools import lru_cache
from threading import Lock
from vision import Image, np, ort, MODEL, image_vector, texts, describe
from PIL import ImageFilter
import colorsys

PATTERNS='花朵 雏菊 玫瑰 山峰 海浪 树叶 卡通猫 卡通狗 卡通熊 兔子 熊猫 卡通人物 动漫人物 卡通动物 蝴蝶 小鸟 星星 月亮 爱心 笑脸 条纹 格子 圆点 彩虹 字母 数字 汉字 标志 贴纸'.split()
NEG=['空白纯色表面','没有图案的物品','纯色塑料','金属表面','手拿着物品','桌面背景','杯盖','物品的边缘','拉链和绳子']
GUARD=Lock()

@lru_cache(None)
def engine(file):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=3
    opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(MODEL/file),opts,providers=['CPUExecutionProvider'])

def forward(net,x):
    return net.run([net.get_outputs()[0].name],{net.get_inputs()[0].name:x})[0]

def foreground(im):
    net=engine('u2netp.onnx')
    x=np.array(im.resize((320,320)),np.float32)
    x/=max(x.max(),1.)
    x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    y=forward(net,x.transpose(2,0,1)[None])[0,0]
    y=(y-y.min())/max(float(np.ptp(y)),1e-6)
    mask=Image.fromarray((y>.58).astype('uint8')*255).filter(ImageFilter.MinFilter(7))
    box=mask.getbbox()
    if not box or np.mean(y>.58)<.035:
        box=(48,40,272,280)
        mask=Image.new('L',(320,320))
        mask.paste(255,box)
    return tuple(v/320 for v in box),mask

def name(rgb):
    r,g,b=rgb
    h,s,v=colorsys.rgb_to_hsv(r,g,b)
    h*=360
    if v<53:return '黑'
    if s<.12 and v>184 and r-b>7 and r>=g:return '米白'
    if s<.115:return '白' if v>=192 else '深灰' if v<116 else '灰'
    if (h<17 or h>320) and r>159 and s<.55:return '粉'
    if h<14 or h>=345:return '红'
    if h<48 and v<169:return '棕'
    if h<50 and v>174 and s<.29:return '米白'
    if h<40:return '橙'
    if h<67:return '黄'
    if h<172:return '绿'
    if h<257:return '深蓝' if v<140 else '蓝'
    if h<316:return '紫'
    return '粉'

def palette(im,mask):
    # Deterministic K-means in perceptual Lab space, merge related shades.
    import cv2
    pixels=np.asarray(im.resize((320,320)))[np.asarray(mask)>0][::3].copy()
    lab=cv2.cvtColor(pixels.reshape(-1,1,3),cv2.COLOR_RGB2LAB).reshape(-1,3).astype('float32')
    cv2.setRNGSeed(13)
    _,labels,centers=cv2.kmeans(lab, min(7,len(lab)),None,(3,20,.3),3,cv2.KMEANS_PP_CENTERS)
    groups={}
    for j in range(len(centers)):
        cluster=pixels[labels.ravel()==j]
        color=name(cluster.mean(0))
        groups.setdefault(color,[]).append(cluster)
    result=[]
    for c,clusters in groups.items():
        a=np.concatenate(clusters)
        result.append(dict(color=c+'色',hex='#%02x%02x%02x'%tuple(a.mean(0).astype(int)),share=round(100*len(a)/len(pixels),1)))
    return sorted(result,key=lambda p:-p['share'])

def boxes(box):
    x,y,r,b=box
    w,h=r-x,b-y
    for i in range(3):
        if h>=w:
            yield [x,y+i*.28*h,r,y+(i*.28+.44)*h]
        else:
            yield [x+i*.28*w,y,x+(i*.28+.44)*w,b]

def crop(im,rect):
    return im.crop(tuple(round(v*d) for v,d in zip(rect,im.size*2)))

@lru_cache(None)
def prompts():
    return np.load(MODEL/'patterns.npy')

def build():
    v=texts(['印有'+p+'图案' for p in PATTERNS]+NEG)+texts([p+'的图案' for p in PATTERNS]+NEG)
    np.save(MODEL/'patterns.npy',v/np.linalg.norm(v,axis=1,keepdims=True))

def local(im,box):
    return np.stack([image_vector(crop(im,r)) for r in boxes(box)])


def region_features(im):
    box,mask=foreground(im)
    return box,mask,local(im,box)

def analyze_details(im,vec,features=None):
    from letters import read_letters
    cat,original=describe(vec)
    item=original.split('色',1)[-1]
    box,mask,patches=features if features is not None else region_features(im)
    clusters=palette(im,mask)
    primary=clusters[0]['color'] if clusters[0]['share']>=27 else ''
    hint=original[:-len(item)] if item else ''
    # For a near tie prefer a corroborated hue. Dark fabric often has cool highlights.
    if len(clusters)>1 and clusters[0]['share']-clusters[1]['share']<6 and hint==clusters[1]['color']:
        primary=hint
    if primary=='黄色' and hint=='绿色' and clusters[0]['share']>65:
        primary='绿色'
    if item=='黑框眼镜':
        primary=''
    # Count chromatic patches independently. Neutrals of varying brightness
    # are often cast shadows, so they are not extra decorative colors.
    pixels=np.asarray(im.resize((320,320)))[np.asarray(mask)>0].astype(float)
    r,g,b=pixels.T
    accents=[]
    for label,which in [('粉色',(r-g>17)&(r-b>10)&(b>=g-9)&(r>151)),('深蓝色',(b-r>7)&(b-g>5)&(b<154))]:
        if label!=primary and which.mean()>.014:
            accents.append(label)
    for entry in clusters[1:]:
        label=entry['color']
        if entry['share']>=6 and label not in ('白色','灰色','米白色','深灰色','黑色','棕色') and label!=primary:
            if label=='黄色' and int(entry['hex'][1:3],16)<160:continue
            if label not in accents:accents.append(label)
    patterns=[]
    for rect,scores in zip(boxes(box),patches@prompts().T):
        best=int(scores.argmax())
        if best>=len(PATTERNS) or scores[best]<.395 or scores[best]-max(scores[len(PATTERNS):])<.012:
            continue
        label=PATTERNS[best]
        if label in ('动漫人物','卡通人物','卡通动物'):label='卡通'
        if label in ('字母','汉字','数字','标志'):continue
        if not any(p['label']==label for p in patterns):
            patterns.append(dict(label=label,rect=rect))
    letters=read_letters(im,mask)
    if primary in ('黑色','深蓝色','蓝色') or item=='黑框眼镜':
        accents=[c for c in accents if c not in ('深蓝色','蓝色')]
    labels='、'.join(p['label'] for p in patterns)
    words=' '.join(p['label'] for p in letters if len(p['label'])>=3 and any(c.isalpha() for c in p['label']))[:48]
    accents='、'.join(accents[:2])
    title=primary+item
    summary='，'.join(v for v in [title,accents+'点缀' if accents else '',labels+'图案' if labels else '',words] if v)
    return dict(category=cat,description=summary,primary=primary,item=item,accents=accents,box=box,
                swatch=clusters[0]['hex'],patterns=patterns,letters=letters,words=words)

if __name__=='__main__':
    from vision import WEB, SAMPLES, read_image
    build()
    np.save(MODEL/'regions.npy',np.stack([region_features(read_image((WEB/f).read_bytes()))[2] for f in SAMPLES]))

