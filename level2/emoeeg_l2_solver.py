"""Measure an equivalent active-set Newton solver for the dense L2 SVM."""
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dsyrk
import emoeeg_crosscontext as benchmark


def squared_hinge(x, y, theta, penalty):
    return float(.5*np.dot(penalty,theta*theta)+np.square(np.maximum(1-y*(x@theta),0)).sum())


def newton(x, y, c):
    penalty=1./(c*x.scale**2)
    design=x.design
    w=np.zeros(design.shape[1])
    initial=None
    for it in range(1,36):
        margin=1-y*(design@w)
        keep=margin>0
        residual=np.where(keep,-y*margin,0)
        gradient=penalty*w+2*(design.T@residual)
        size=np.linalg.norm(gradient,np.inf)
        if initial is None:
            initial=max(1.,size)
        if size<1.e-8*initial:
            break
        active=design[keep]
        h=dsyrk(2.,active,trans=1,lower=0)
        h.flat[::h.shape[0]+1]+=penalty
        move=cho_solve(cho_factor(h,lower=False,check_finite=False),-gradient,check_finite=False)
        slope=float(gradient@move)
        objective=squared_hinge(design,y,w,penalty)
        step=1.
        while squared_hinge(design,y,w+step*move,penalty)>objective+1.e-4*step*slope:
            step*=.5
            if step<1.e-12:
                raise ArithmeticError('No decreasing Newton step')
        w+=step*move
    return w/x.scale,it,float(size/initial)


class Design:
    def __init__(self,x):
        self.scale=np.r_[np.sqrt(np.mean(np.square(x.astype('float64')),axis=0)).clip(1.e-8),1.]
        self.design=np.column_stack([x/self.scale[:-1],np.ones(len(x))])





class Result:
    def __init__(self, labels, weights):
        self.classes_ = labels
        self.coef_ = weights[:,:-1]
        self.intercept_ = weights[:,-1]

    def predict(self, x):
        score=x@self.coef_.T+self.intercept_
        if score.shape[1]==1:
            return self.classes_[(score[:,0]>0).astype(int)]
        return self.classes_[score.argmax(axis=1)]

    def score(self, x, y):
        return float(np.mean(self.predict(x)==y))


def classifier(c, x, y):
    global LAST_X, LAST_DESIGN
    if x is not LAST_X:
        LAST_X = x
        LAST_DESIGN = Design(x)
    labels=np.unique(y)
    positives=labels[1:] if len(labels)==2 else labels
    settings=[newton(LAST_DESIGN,np.where(y==target,1.,-1.),c) for target in positives]
    return Result(labels,np.stack([w for w,_,_ in settings])), any(kkt>=1.e-8 for _,_,kkt in settings)


def dispatch(spec):
    return [dict(solver='active_set_newton',**record) for record in ORIGINAL_DISPATCH(spec)]


if __name__=='__main__':
    if '--penalty' not in sys.argv or sys.argv[sys.argv.index('--penalty')+1]!='l2':
        raise SystemExit('This solver implements only L2 squared hinge')
    LAST_X=LAST_DESIGN=None
    ORIGINAL_DISPATCH=benchmark.dispatch
    benchmark.dispatch=dispatch
    benchmark.classifier=classifier
    benchmark.main()
