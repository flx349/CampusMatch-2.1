"""PaddleOCR v4 detection and CTC decoding with local ONNX models."""
import cv2
import numpy as np
from regions import engine,forward
import re


def recognize(net,arr):
    h,w=arr.shape[:2]
    width=max(32,min(576,round(48*w/h)))
    x=cv2.resize(arr,(width,48)).astype(np.float32)/127.5-1
    buf=np.zeros((48,max(width,320),3),np.float32)
    buf[:,:width,:]=x
    probs=forward(net,buf.transpose(2,0,1)[None])[0]
    ids=probs.argmax(axis=1)
    keep=(ids!=0)&(ids!=np.roll(ids,1))
    keep[0]=ids[0]!=0
    if not keep.any():return '',0
    chars=['']+net.get_modelmeta().custom_metadata_map['character'].split('\n')+[' ']
    return ''.join(chars[i] for i in ids[keep]).strip(),float(probs[keep].max(axis=1).mean())


def read_letters(im,mask):
    det=engine('ch_PP-OCRv4_det_infer.onnx')
    rec=engine('ch_PP-OCRv4_rec_infer.onnx')
    img=np.asarray(im)[:,:,::-1].copy()
    h,w=img.shape[:2]
    ratio=min(1.8,1024/max(h,w))
    dw,dh=[max(32,round(n*ratio/32)*32) for n in (w,h)]
    x=cv2.resize(img,(dw,dh)).astype(np.float32)/255
    x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    prob=forward(det,x.transpose(2,0,1)[None])[0,0]
    regions=cv2.findContours((prob>.30).astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
    found=[]
    for c in sorted(regions,key=cv2.contourArea,reverse=True)[:16]:
        a,b,u,v=cv2.boundingRect(c)
        if u<10 or v<5 or u<v*.7 or mask.getpixel((min(319,int(320*(a+u/2)/dw)),min(319,int(320*(b+v/2)/dh))))==0:continue
        if prob[b:b+v,a:a+u].mean()<.4:continue
        pad=v*.42
        l,t=max(0,int((a-pad)*w/dw)),max(0,int((b-pad)*h/dh))
        r,d=min(w,int((a+u+pad)*w/dw)),min(h,int((b+v+pad)*h/dh))
        line,confidence=recognize(rec,img[t:d,l:r])
        # A tall logo touching Latin text can hide thin letters. Recheck
        # the baseline with several crop heights, accepting repeated readings.
        if re.fullmatch('[A-Z]{4,}',line) and (d-t)*len(line)>2.6*(r-l):
            from collections import Counter
            votes=Counter()
            for frac in (.32,.38,.41,.44):
                alt,probability=recognize(rec,img[t+round(frac*(d-t)):d,l:r])
                if probability>.87 and re.fullmatch('[A-Z]+',alt) and len(alt)>=len(line):
                    votes[alt]+=1
            if votes and votes.most_common(1)[0][1]>=2:
                line=votes.most_common(1)[0][0]
        if confidence<.76 or len(re.sub(r'[^a-zA-Z0-9一-龥]','',line))<2:continue
        if not any(line in entry['label'] for entry in found):
            found.append(dict(label=line[:32],rect=[l/w,t/h,r/w,d/h],confidence=round(confidence,3)))
        if len(found)>=5:break
    return sorted(found,key=lambda a:a['rect'][1])
