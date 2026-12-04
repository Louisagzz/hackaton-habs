"""Descriptive uncertainty and crossed Gaussian random-intercept REML. No prediction."""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from scipy.sparse import csr_matrix,hstack


def entropy(values):
    counts=pd.Series(values).dropna().value_counts().to_numpy(float)
    if not len(counts):return np.nan
    p=counts/counts.sum()
    return float(-(p*np.log2(p)).sum())


def cluster_interval(frame,value,clusters=('participant_id',),draws=1200,seed=11):
    """Percentile cluster bootstrap of a trial-weighted mean.

    Two factors use independent multinomial (pigeonhole) participant/video weights.
    Results describe resampling sensitivity; crossed-bootstrap coverage is approximate.
    """
    data=frame.dropna(subset=[value,*clusters]);rng=np.random.default_rng(seed)
    if len(clusters)==1:
        g=data.groupby(clusters[0])[value].agg(['sum','count'])
        weights=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=draws)
        samples=(weights@g['sum'].to_numpy())/(weights@g['count'].to_numpy())
    else:
        a,aa=pd.factorize(data[clusters[0]]);b,bb=pd.factorize(data[clusters[1]])
        sums=np.zeros((len(aa),len(bb)));counts=sums.copy()
        np.add.at(sums,(a,b),data[value].to_numpy(float));np.add.at(counts,(a,b),1.)
        wa=rng.multinomial(len(aa),np.full(len(aa),1/len(aa)),size=draws)
        wb=rng.multinomial(len(bb),np.full(len(bb),1/len(bb)),size=draws)
        samples=np.einsum('bi,ij,bj->b',wa,sums,wb,optimize=True)/np.einsum('bi,ij,bj->b',wa,counts,wb,optimize=True)
    return {'n':len(data),'IDs':int(data.participant_id.nunique()),'estimate':float(data[value].mean()),
            'lo':float(np.quantile(samples,.025)),'hi':float(np.quantile(samples,.975)),
            'clusters':list(clusters),'draws':draws}


def between_fraction(frame,y,group):
    d=frame.dropna(subset=[y,group]);v=d[y].to_numpy(float);means=d.groupby(group)[y].transform('mean').to_numpy()
    total=float(np.sum((v-v.mean())**2));within=float(np.sum((v-means)**2))
    return 1-within/total if total else np.nan


def crossed_descriptive(frame,target,draws=500):
    """OLS additive residualization with alternating projections, cluster sensitivity.

    No validation/prediction claim: this describes fits to the observed annotation table.
    """
    from scipy.sparse.linalg import lsqr
    d=frame.dropna(subset=[target,'participant_id','video','cohort','video_theme']).copy()
    y=d[target].to_numpy(float);total=np.sum((y-y.mean())**2)
    def sse(groups):
        blocks=[]
        for group in groups:
            code,levels=pd.factorize(d[group]);blocks.append(csr_matrix((np.ones(len(d)),(np.arange(len(d)),code)),shape=(len(d),len(levels))))
        z=hstack(blocks,format='csr');coef=lsqr(z,y,atol=1e-10,btol=1e-10)[0]
        return float(np.sum((y-z@coef)**2))
    groups=['cohort','video_theme','video','participant_id']
    models={'cohort':sse(['cohort']),'theme':sse(['video_theme']),'video':sse(['video']),
            'participant':sse(['participant_id']),'cohort_video':sse(['cohort','video']),
            'participant_video':sse(['participant_id','video'])}
    # Balanced sensitivity: retain first exposure for each ID/video.
    unique=d.drop_duplicates(['participant_id','video'])
    rng=np.random.default_rng(11);ids=d.participant_id.unique();boot=[]
    for _ in range(draws):
        sampled=rng.choice(ids,len(ids),replace=True);multiplicity=pd.Series(sampled).value_counts()
        w=d.participant_id.map(multiplicity).fillna(0).to_numpy(float)
        overall=np.average(y,weights=w);sst=np.sum(w*(y-overall)**2)
        group=d.assign(weight=w,weighted_y=w*y).groupby('video')[['weight','weighted_y']].sum()
        gm=group.weighted_y/group.weight.replace(0,np.nan)
        fitted=d.video.map(gm).fillna(overall).to_numpy()
        boot.append(1-np.sum(w*(y-fitted)**2)/sst)
    return {'n':len(d),'IDs':d.participant_id.nunique(),'videos':d.video.nunique(),'total_ss':float(total),
            'in_sample_R2':{k:1-v/total for k,v in models.items()},
            'video_fraction_participant_bootstrap_95':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],
            'video_fraction_first_exposure_only':float(between_fraction(unique,target,'video')),
            'participant_additional_fraction_after_video':(models['video']-models['participant_video'])/total,
            'video_additional_fraction_after_participant':(models['participant']-models['participant_video'])/total}


class CrossedREML:
    """Exact low-rank REML, fixed cohort effects; random group intercepts.

    Uses q×q sufficient statistics instead of n×n covariance. Random theme/video
    nesting is represented by separate intercepts; sessions are nested in ID.
    """
    def __init__(self,frame,groups):
        self.groups=groups;self.n=len(frame)
        self.x=pd.get_dummies(frame.cohort.astype(str),dtype=float).to_numpy()
        self.p=self.x.shape[1];blocks=[];self.sizes=[];self.codes=[]
        for name in groups:
            code,levels=pd.factorize(frame[name]);self.codes.append(code);self.sizes.append(len(levels))
            blocks.append(csr_matrix((np.ones(self.n),(np.arange(self.n),code)),shape=(self.n,len(levels))))
        self.z=hstack(blocks,format='csr');self.gram=(self.z.T@self.z).toarray()
        self.zx=np.asarray(self.z.T@self.x);self.xx=self.x.T@self.x

    def fit(self,y,start=None,maxiter=100):
        y=np.asarray(y,float);zy=np.asarray(self.z.T@y);xy=self.x.T@y;yy=float(y@y)
        def evaluate(logvars,details=False):
            var=np.exp(logvars);e=var[-1];diag=np.repeat(1/var[:-1],self.sizes)
            k=self.gram/e+np.diag(diag)
            try:
                cf=cho_factor(k,lower=True,check_finite=False)
                combined=np.column_stack([self.zx,zy]);sol=cho_solve(cf,combined,check_finite=False)
                xtx=self.xx/e-self.zx.T@sol[:,:self.p]/(e*e)
                xty=xy/e-self.zx.T@sol[:,-1]/(e*e)
                xf=cho_factor(xtx,lower=True,check_finite=False);beta=cho_solve(xf,xty,check_finite=False)
                quad=yy/e-zy@sol[:,-1]/(e*e)-xty@beta
                ld=self.n*np.log(e)+np.dot(self.sizes,logvars[:-1])+2*np.log(np.diag(cf[0])).sum()
                objective=.5*(ld+2*np.log(np.diag(xf[0])).sum()+quad+(self.n-self.p)*np.log(2*np.pi))
                return (float(objective),beta,var) if details else float(objective)
            except np.linalg.LinAlgError:return (1e100,None,None) if details else 1e100
        initial=np.log(np.r_[np.full(len(self.sizes),.4),1.5]) if start is None else start
        result=minimize(evaluate,initial,method='L-BFGS-B',bounds=[(-12,4)]*len(initial),options={'maxiter':maxiter,'ftol':1e-10})
        loss,beta,var=evaluate(result.x,True)
        return {'converged':bool(result.success),'message':str(result.message),'iterations':result.nit,
                'negative_REML':loss,'variance':dict(zip([*self.groups,'residual'],var.tolist())),
                'variance_fraction':dict(zip([*self.groups,'residual'],(var/var.sum()).tolist())),
                'boundary_components':[name for name,v in zip([*self.groups,'residual'],result.x) if v < -10],
                'logvars':result.x.tolist(),'beta':beta.tolist() if beta is not None else None,
                'n':self.n,'fixed_cohort_terms':self.p,'random_levels':dict(zip(self.groups,self.sizes))}

    def parametric_intervals(self,fit,draws=100,seed=11):
        rng=np.random.default_rng(seed);records=[];fails=0
        for _ in range(draws):
            simulated=self.x@np.asarray(fit['beta'])
            for group,code,size in zip(self.groups,self.codes,self.sizes):simulated=simulated+rng.normal(0,np.sqrt(fit['variance'][group]),size)[code]
            simulated=simulated+rng.normal(0,np.sqrt(fit['variance']['residual']),self.n)
            estimate=self.fit(simulated,start=np.asarray(fit['logvars']),maxiter=70)
            if estimate['converged']:records.append(estimate['variance_fraction'])
            else:fails+=1
        return {'draws':draws,'successful':len(records),'failed':fails,'method':'conditional-design Gaussian parametric bootstrap; not robust cluster uncertainty',
                'fraction_95':{k:[float(np.quantile([r[k] for r in records],.025)),float(np.quantile([r[k] for r in records],.975))] for k in fit['variance']} if records else {}}
