"""Synthetic document populations with independently noisy evidence streams."""
from copy import deepcopy
import numpy as np
from .domains import DOMAINS

SCENARIOS=('standard','drift','missing','ocr_noise','limited_labels','label_noise')


def generate(domain='finance',n=900,seed=0,scenario='standard'):
    if domain not in DOMAINS or scenario not in SCENARIOS or n<150: raise ValueError('Unknown domain/scenario or n < 150')
    names,topics,phrases=DOMAINS[domain]; rng=np.random.default_rng(seed); rows=[]
    # Separate yearly cohorts; prevalence varies randomly, not by deterministic ID.
    for i in range(n):
        year=2010+int(10*i/n); group=str(rng.integers(0,3)); latent=rng.normal(); y=int(rng.random()<.09)
        effect=1.2*y; drift=scenario=='drift' and year>=2018
        x=rng.normal(0,1,len(names)); x[:4]+=(effect*(.45 if drift else 1)+.35*latent); x[4:8]+=.45*y
        # Independent benign outliers and correlated fraud signal.
        if rng.random()<.10: x[:3]+=1.2
        num={k:float(v) for k,v in zip(names,x)}
        if domain=='finance':
            for k in ('DSRI','GMI','AQI','SGI','DEPI','SGAI','LVGI'): num[k]=float(np.exp(.12*num[k]))
            num['TATA']*=.09
        text=' '.join(f'{rng.choice(topics)} {rng.choice(phrases)}. ' + ('Additional explanation requested. ' if rng.random()<(.27+.27*y*(.45 if drift else 1)) else 'Routine supporting information provided. ') for _ in range(8))
        pages=[]
        for p in range(3):
            boxes={}; q=1.
            for j,k in enumerate(('header','table','notes','signature')):
                x0=.12+.025*int(group)+rng.normal(0,.025); y0=.07+.21*j+rng.normal(0,.035)
                if j in (1,2): y0+=rng.normal(.035*y,.035+.028*y)
                if rng.random()<.08: y0+=.08
                if scenario=='ocr_noise' and year>=2018: y0+=rng.normal(0,.13); q=.35
                x0=float(np.clip(x0,0,.65)); y0=float(np.clip(y0,0,.82)); boxes[k]=[x0,y0,x0+.29,y0+.10]
            pages.append({'kind':f'page-{p}','boxes':boxes,'quality':q})
        r={'id':f'{domain}-{seed}-{i:06d}','year':year,'group':group,'numeric':num,'text':text,'pages':pages,'label':y}
        if scenario=='missing' and year>=2018:
            if rng.random()<.40: r['pages']=[]
            if rng.random()<.35: r['text']=''
            for k in names:
                if rng.random()<.25: r['numeric'][k]=None
        if scenario=='label_noise' and year<=2015 and y and rng.random()<.35: r['label']=0
        rows.append(r)
    if scenario=='limited_labels':
        rows=[r for r in rows if r['year']>2015 or rng.random()<.35]
    return rows
