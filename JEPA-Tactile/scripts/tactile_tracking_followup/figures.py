"""Static figures from the follow-up's published scores and validation logs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from scipy.stats import binomtest

from status import RUN,gather


def main():
    gather()
    result=json.loads((RUN/'results.json').read_text())['panels']
    panel=[(0,result['O2-clean'])] if 'O2-clean' in result else []
    panel+=sorted((float(k[5:]),v) for k,v in result.items() if k.startswith('bias-'))
    if panel:
        fig,ax=plt.subplots(figsize=(7,4.3),layout='constrained')
        for name,label,color in [('terminal','Terminal within 5°','#0b5478'),('strict','Strict reach within 5°','#a44719')]:
            x=[t for t,_ in panel]
            counts=[v[name]/v['n'] for _,v in panel]
            intervals=[binomtest(v[name],v['n']).proportion_ci() for _,v in panel]
            ax.plot(x,counts,'o-',color=color,label=label)
            ax.fill_between(x,[i.low for i in intervals],[i.high for i in intervals],alpha=.15,color=color)
        ax.set(xlabel='Fixed orientation bias (degrees)',ylabel='Fraction of trials',ylim=(0,1.02),
               title='Oracle-relative controller sensitivity')
        ax.legend()
        ax.grid(alpha=.2)
        fig.savefig(RUN/'orientation-bias.png',dpi=170)
        plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for folder in sorted((RUN/'repair').glob('*')):
        source=folder/'validation.jsonl'
        if not source.exists():
            continue
        rows=[json.loads(s) for s in source.read_text().splitlines()]
        score=[r['validation'][3]**.5 for r in rows]
        for ax,key in zip(axs,('expert_queries','optimizer_steps')):
            ax.plot([r[key] for r in rows],score,'o-',label=folder.name)
    axs[0].set(xlabel='Expert-labeled decisions',ylabel='Validation target RMSE (rad)')
    axs[1].set(xlabel='Optimizer updates')
    for ax in axs:
        ax.grid(alpha=.2)
    if axs[1].lines:
        axs[1].legend()
    fig.savefig(RUN/'repair-validation.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    main()
