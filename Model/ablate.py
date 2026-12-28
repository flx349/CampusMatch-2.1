from train import *
import platform
groups=json.loads((DATA/'groups.json').read_text(encoding='utf8'))
labels={(r['lost'],r['found']):r['label'] for r in map(json.loads,(DATA/'labels.jsonl').read_text(encoding='utf8').splitlines())}
tr=[g for g in groups if g['fold']<5]
idf=make_idf(tr)
x,y=matrix(prepare(tr,labels,idf))
a,b=matrix(prepare([g for g in groups if g['fold']==6],labels,idf))
print(platform.platform())
for name,cols in [('no mark',[5,6]),('no time/location',[1,2]),('no style/floor',[7,8,9,10]),('all',[])]:
 model=random_forest(np.delete(x,cols,1),y)
 print(name,score(b,model.predict_proba(np.delete(a,cols,1))[:,1])[0])
