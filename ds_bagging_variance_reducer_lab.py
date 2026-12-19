#!/usr/bin/env python3
"""Bagging (bootstrap aggregating) lab showing how averaging unstable learners reduces prediction variance."""
import math, random
random.seed(42)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def variance(xs):
    m=mean(xs); return sum((x-m)**2 for x in xs)/len(xs) if xs else 0.0
def std(xs): return math.sqrt(variance(xs))
def rmse(a,b): return math.sqrt(mean([(x-y)**2 for x,y in zip(a,b)]))
def mae(a,b): return mean([abs(x-y) for x,y in zip(a,b)])
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def clamp(x,lo,hi): return max(lo,min(hi,x))
def fmt(xs,nd=3): return "["+", ".join(f"{x:.{nd}f}" for x in xs)+"]"
def bar(label,value,scale=40):
    n=int(clamp(abs(value),0,1)*scale) if abs(value)<=1 else int(min(scale,abs(value)))
    print(f"{label:<28} {value:8.3f} "+"#"*n)


def percentile(xs,q):
    if not xs: return 0.0
    s=sorted(xs); pos=q*(len(s)-1); lo=int(pos); hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(pos-lo)
def median(xs): return percentile(xs,0.5)
def correlation(a,b):
    ma,mb=mean(a),mean(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)) or 1.0
    return num/den
def zscores(xs):
    m,s=mean(xs),std(xs) or 1.0
    return [(x-m)/s for x in xs]
def train_test_split(X,y,test_frac=0.25,seed=42):
    idx=list(range(len(y))); random.Random(seed).shuffle(idx)
    cut=int(len(y)*(1-test_frac)); tr,te=idx[:cut],idx[cut:]
    return [X[i] for i in tr],[X[i] for i in te],[y[i] for i in tr],[y[i] for i in te]
def summary_stats(xs,label="values"):
    print(f"{label}: n={len(xs)} mean={mean(xs):.3f} median={median(xs):.3f} "
          f"std={std(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} "
          f"p25={percentile(xs,0.25):.3f} p75={percentile(xs,0.75):.3f}")
def ascii_histogram(xs,bins=10,label="histogram"):
    lo,hi=min(xs),max(xs); width=(hi-lo)/bins or 1.0
    counts=[0]*bins
    for x in xs: counts[min(bins-1,int((x-lo)/width))]+=1
    peak=max(counts) or 1
    print(label)
    for i,c in enumerate(counts):
        print(f" {lo+i*width:7.2f} |"+"#"*int(c/peak*36)+f" {c}")
    return counts

class Node:
    __slots__=("feat","thr","left","right","value")
    def __init__(self,value): self.value=value; self.feat=None; self.left=self.right=None

def build_tree(X,y,depth=0,max_depth=4,min_leaf=3):
    node=Node(mean(y))
    if depth>=max_depth or len(y)<=min_leaf or variance(y)<1e-9: return node
    best=None
    for f in range(len(X[0])):
        vals=sorted(set(x[f] for x in X))
        for a,b in zip(vals[::2],vals[1::2]):
            thr=(a+b)/2
            idxL=[i for i in range(len(y)) if X[i][f]<=thr]; idxR=[i for i in range(len(y)) if X[i][f]>thr]
            if len(idxL)<min_leaf or len(idxR)<min_leaf: continue
            sse=sum((y[i]-mean([y[j] for j in idxL]))**2 for i in idxL)+sum((y[i]-mean([y[j] for j in idxR]))**2 for i in idxR)
            if best is None or sse<best[0]: best=(sse,f,thr,idxL,idxR)
    if best is None: return node
    _,f,thr,idxL,idxR=best; node.feat,node.thr=f,thr
    node.left=build_tree([X[i] for i in idxL],[y[i] for i in idxL],depth+1,max_depth,min_leaf)
    node.right=build_tree([X[i] for i in idxR],[y[i] for i in idxR],depth+1,max_depth,min_leaf)
    return node

def tree_predict(node,x):
    while node.feat is not None: node=node.left if x[node.feat]<=node.thr else node.right
    return node.value

class Bagging:
    def __init__(self,n_trees=31): self.n_trees,self.trees,self.oob_sets=n_trees,[],[]
    def fit(self,X,y):
        n=len(y)
        for _ in range(self.n_trees):
            idx=[random.randrange(n) for _ in range(n)]
            self.oob_sets.append(set(range(n))-set(idx))
            self.trees.append(build_tree([X[i] for i in idx],[y[i] for i in idx]))
        self.X_,self.y_=X,y; return self
    def predict(self,X): return [mean([tree_predict(t,x) for t in self.trees]) for x in X]
    def oob_rmse(self):
        preds,actual=[],[]
        for i in range(len(self.y_)):
            votes=[tree_predict(self.trees[t],self.X_[i]) for t in range(self.n_trees) if i in self.oob_sets[t]]
            if votes: preds.append(mean(votes)); actual.append(self.y_[i])
        return rmse(actual,preds)

def main():
    print("=== Bagging Variance Reducer Lab ===")
    X=[[random.uniform(-3,3)] for _ in range(160)]
    y=[math.sin(x[0]*1.6)+random.gauss(0,0.35) for x in X]
    Xtr,ytr,Xte,yte=X[:110],y[:110],X[110:],y[110:]
    single=build_tree(Xtr,ytr)
    print(f"Single deep tree test RMSE: {rmse(yte,[tree_predict(single,x) for x in Xte]):.3f}")
    for k in (1,5,15,31,61):
        m=Bagging(k).fit(Xtr,ytr)
        print(f"Bagged {k:2d} trees: test RMSE={rmse(yte,m.predict(Xte)):.3f} OOB RMSE={m.oob_rmse():.3f}")
    m=Bagging(41).fit(Xtr,ytr); probe=[0.5]
    votes=[tree_predict(t,probe) for t in m.trees]
    print(f"Probe x=0.5 single-tree votes std={std(votes):.3f}, bagged mean={mean(votes):.3f}, true={math.sin(0.8):.3f}")

if __name__=="__main__":
    main()
