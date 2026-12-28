"""Group-wise cross validation and held-out retrieval evaluation. Run with python train.py."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from statistics import mean
from time import perf_counter
from matching import FEATURES, compare, encode, fit_idf

ROOT = Path(__file__).parent
DATA = ROOT.parent / "Dataset"
MODEL = ROOT / "parameters"


def make_idf(groups):
    return fit_idf([row for g in groups for side in ("lost", "found") for row in g[side]])


def prepare(groups, labels, idf):
    queries = []
    for group in groups:
        found = [(row, encode(row, idf)) for row in group["found"]]
        for lost in group["lost"]:
            left = encode(lost, idf)
            candidates = []
            for row, right in found:
                x, _ = compare(left, right)
                candidates.append((x, labels[lost["item"], row["item"]], row))
            if sum(y for _, y, _ in candidates) != 1:
                raise ValueError("Each retrieval query in this benchmark needs exactly one positive.")
            queries.append((lost, candidates))
    return queries



def matrix(queries):
    x, y = zip(*[(v,t) for _,rows in queries for v,t,_ in rows])
    return np.asarray(x),np.asarray(y)


def score(y, scores):
    y = y.reshape(-1,22)
    order = np.argsort(-scores.reshape(y.shape),axis=1,kind="stable")
    ranks = np.take_along_axis(y,order,axis=1).argmax(1)+1
    return dict(n=len(ranks),top1=int((ranks==1).sum()),top3=int((ranks<=3).sum()),
                mrr=round(float(np.mean(1/ranks)),6)),ranks


def fit(x,y,c):
    return LogisticRegression(alpha=1/c,solver='lbfgs',max_iter=400,tol=1e-7).fit(x,y)


def random_forest(x,y):
    return RandomForestClassifier(n_estimators=80,max_depth=10,random_state=42,n_jobs=1).fit(x,y)


def main():
    groups=json.loads((DATA/'groups.json').read_text(encoding='utf8'))
    rows=[json.loads(s) for s in (DATA/'labels.jsonl').read_text(encoding='utf8').splitlines()]
    labels={(r['lost'],r['found']):r['label'] for r in rows}
    train=[g for g in groups if g['fold']<5]
    trials={c:[] for c in (.1,1,10)}
    forest_cv=[]
    for fold in range(5):
        tr=[g for g in train if g['fold']!=fold]
        va=[g for g in train if g['fold']==fold]
        idf=make_idf(tr)
        x,y=matrix(prepare(tr,labels,idf))
        vx,vy=matrix(prepare(va,labels,idf))
        forest_cv.append(score(vy,random_forest(x,y).predict_proba(vx)[:,1])[0]['mrr'])
        for c in trials:
            result,_=score(vy,fit(x,y,c).decision_function(vx))
            trials[c].append(result['mrr'])
    best=max(trials,key=lambda c:mean(trials[c]))
    idf=make_idf(train)
    x,y=matrix(prepare(train,labels,idf))
    classifier=fit(x,y,best)
    forest=random_forest(x,y)
    selected='forest' if mean(forest_cv)>mean(trials[best]) else 'model'
    weights=[float(classifier.intercept_[0])]+classifier.coef_[0].tolist()
    dx,dy=matrix(prepare([g for g in groups if g['fold']==5],labels,idf))
    check,_=score(dy,classifier.decision_function(dx))
    queries=prepare([g for g in groups if g['fold']==6],labels,idf)
    tx,ty=matrix(queries)
    baseline,_=score(ty,tx[:,0])
    tree_scores=forest.predict_proba(tx)[:,1]
    tree,_=score(ty,tree_scores)
    start=perf_counter()
    logits=classifier.decision_function(tx)
    elapsed=(perf_counter()-start)*1000
    model,ranks=score(ty,logits)
    if selected=='forest':
        logits=tree_scores
        _,ranks=score(ty,logits)
    errors=[]
    for (query,candidates),rank,values in zip(queries,ranks,logits.reshape(-1,22)):
        if rank>1:
            correct=next(item for _,label,item in candidates if label)
            errors.append(dict(query=query,first=candidates[values.argmax()][2],correct=correct,rank=int(rank)))
    metrics=dict(synthetic=True,pairs=len(rows),positive=sum(labels.values()),hard=sum(r['hard'] for r in rows),
                 cv=trials,best=best,baseline=baseline,forest=tree,model=model,diagnostic=check,forest_cv=forest_cv,selected=selected,
                 features=FEATURES,weights=weights,test_ms=round(elapsed,3))
    trees=[]
    for estimator in forest.estimators_:
        t=estimator.tree_
        trees.append(list(zip(t.children_left.tolist(), t.children_right.tolist(), t.feature.tolist(),
                              t.threshold.tolist(), t.value[:,0,1].tolist())))
    for key,value in [('weights',dict(idf=idf,weights=weights)),('metrics',metrics),('errors',errors),('forest',trees)]:
        target=(MODEL if key in ('weights','forest') else ROOT/'results')/(key+'.json')
        tmp=target.with_suffix('.tmp')
        tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
        tmp.replace(target)
    print(metrics)


if __name__=='__main__':
    main()

