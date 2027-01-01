"""Plot the measured Yee refinement and monitor-alignment controls."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator,FixedFormatter,NullFormatter


ROOT=Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT/'docs/validation'/name).read_text('utf-8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    refinement=load('meep-yee-refinement-film.json')
    transfer=load('floquet-plane-transport.json')
    fmt=['2','1','0,5']
    colours=['#1462dc','#008477','#b45a13']
    fig,(left,right)=plt.subplots(1,2,figsize=(11.8,4.4),layout='constrained')
    for ax in (left,right):
        ax.set_axisbelow(True)
        ax.grid(which='major',color='#d9e3ed',linewidth=.75)
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#97abc1')
    keys=('yee_1','yee_2','yee_4')
    points=[refinement['runs'][k] for k in keys]
    h=[2.,1.,.5]
    left.loglog(h,[v['max_complex'] for v in points],'o-',label=r'Макс. $|\Delta S|$',color=colours[0])
    left.loglog(h,[abs(v['a_error']) for v in points],'s-',label=r'$|\Delta A|$, доля',color=colours[1])
    left.xaxis.set_major_locator(FixedLocator(h))
    left.xaxis.set_major_formatter(FixedFormatter(fmt))
    left.xaxis.set_minor_formatter(NullFormatter())
    left.set_xlim(2.2,.46)
    left.set_xlabel('Шаг Йи, мкм')
    left.set_ylabel('Расхождение с RCWA')
    left.set_title('Плёнка при фиксированном шаге CAD 2 мкм',loc='left',fontsize=11)
    left.legend(frameon=False,loc='lower left')

    def load_meep(pol):
        return next(v for v in transfer['samples'] if v['solver']=='Meep' and v['pol']==pol)

    def residuals(sample):
        from math import asin,cos,hypot,pi,sin,sqrt
        first,second=[sample[k]['analysis']['spectra'][0] for k in ('first','second')]
        fixture=sample['first']['config']
        row=first['row']
        h=sample['first']['analysis']['yee']['step_nm']
        courant=first['yee_courant']
        temporal=(sin(pi*courant*h/row['wavelength'])/courant)**2
        def kz(m,n):
            x=row['kx']/1000+m/fixture['px']
            y=row['ky']/1000+n/fixture['py']
            return 2*asin(sqrt(temporal-sin(pi*h*x)**2-sin(pi*h*y)**2))/h
        z0=kz(0,0)
        old={tuple(o[:2]):o for o in first['orders']}
        before,after=0.,0.
        for order in second['orders']:
            previous=old[tuple(order[:2])]
            zr=kz(*order[:2])
            r_phase=(z0+zr)*(first['planes_nm'][0]-second['planes_nm'][0])
            t_phase=(zr-z0)*(second['planes_nm'][1]-first['planes_nm'][1])
            for i,phase in ((6,r_phase),(8,r_phase),(10,t_phase),(12,t_phase)):
                a,b=previous[i:i+2]
                u,v=order[i:i+2]
                before=max(before,hypot(u-a,v-b))
                after=max(after,hypot(u-a*cos(phase)+b*sin(phase),v-a*sin(phase)-b*cos(phase)))
        return before,after

    for i,pol in enumerate(('p','s')):
        raw,aligned=residuals(load_meep(pol))
        right.plot([aligned,raw],[i,i],color='#9aacc2',linewidth=2,zorder=1)
        right.plot(raw,i,'o',color=colours[2],label='До переноса' if i==0 else '')
        right.plot(aligned,i,'o',color=colours[0],label='После переноса' if i==0 else '')
        for position,value in ((aligned,aligned),(raw,raw)):
            right.annotate(f'{value:.6g}'.replace('.',','),(position,i),xytext=(0,8),
                           textcoords='offset points',ha='center',color='#142f4b',fontsize=9)
    right.set_xscale('log')
    right.set_xlim(3.2e-4,.36)
    right.set_ylim(-.45,1.42)
    right.set_yticks([0,1],['p','s'])
    right.set_xlabel(r'Максимальная комплексная разность $|\Delta S|$')
    right.set_title('Два положения портов Meep на шаге Йи 1 мкм',loc='left',fontsize=11)
    right.legend(frameon=False,loc='lower center',ncols=2)
    fig.suptitle('Проверки сетки и фазовых плоскостей Meep',fontweight='bold',fontsize=14,color='#102f50')
    args.out.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.out,dpi=160,facecolor='white')


if __name__=='__main__':
    main()
