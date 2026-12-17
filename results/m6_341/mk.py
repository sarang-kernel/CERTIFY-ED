import json, math, sys
from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING
import os
W=os.path.dirname(os.path.abspath(__file__))+'/'
def dn(x,d): return str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-d),ROUND_FLOOR))
def up(x,d): return str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-d),ROUND_CEILING))
def e1(x):
    m=Decimal(repr(x)); ex=m.adjusted(); q=(m.scaleb(-ex)).quantize(Decimal('0.1'),ROUND_CEILING)
    if q>=10: q=q/10; ex+=1
    return f"\\ensuremath{{{q}\\times10^{{{ex}}}}}"
def e(x): m,ex=f"{x:.2e}".split('e'); return f"\\ensuremath{{{m}\\times10^{{{int(ex)}}}}}"
rows=[];nb=0;nv=0;maxw=0
ring=json.load(open(W+'ring/m6_spectral_bounds.json'))
for r in ring['results']:
    R={x['K']:x for x in r['runs']}; a=R[max(R)]; b=R[32]
    for x in r['runs']:
        nb+=x['n_energies']; nv+=len(x['violations'])
    S=a['S_pi_interval']; maxw=max(maxw,S[1]-S[0]); f=a['lowest_window']['fraction_of_S_pi']
    assert S[0] <= r['S_pi_reference'] <= S[1]
    rows.append(f"ring $N={r['N']}$ & $\\pi$ & {r['dimension']} & {r['seconds']['certify']:.2f} & {r['S_pi_reference']:.12f} & {e1(S[1]-S[0])} & {e(b['mean_width'])} & {e(a['mean_width'])} & $[{dn(f[0],4)}, {up(f[1],4)}]$ \\\\")
sq={}
for tag,J in (('sq0','0'),('sq05','0.5')):
    d=json.load(open(W+tag+'/m6_square_lattice.json'))
    res=d['results']
    for r in res:
        for qq in r['wavevectors']:
            R={x['K']:x for x in qq['runs']}; a=R[max(R)]; b=R[32]
            for x in qq['runs']:
                nb+=x['n_energies']; nv+=len(x['violations'])
            S=a.get('S_q_interval') or a.get('S_pi_interval'); maxw=max(maxw,S[1]-S[0])
            f=a['lowest_window'].get('fraction_of_S_q') or a['lowest_window'].get('fraction_of_S_pi')
            q=qq['label']
            ql='$(\\pi,\\pi)$' if 'pi, pi' in q.replace('pi,pi','pi, pi') else '$(\\pi,0)$'
            sq[(J,ql)]=f
            ref = qq.get('S_q_reference', qq.get('S_reference')); assert S[0] <= ref <= S[1]
            rows.append(f"$4\\times4$, $J_2={J}$ & {ql} & {r['dimension']} & {r['seconds']['certify']:.1f} & {ref:.12f} & {e1(S[1]-S[0])} & {e(b['mean_width'])} & {e(a['mean_width'])} & $[{dn(f[0],4)}, {up(f[1],4)}]$ \\\\")
out=[]
out.append("% written by mk.py from results/m6_341 (ring, sq0, sq05); version 3.4.1")
out.append("\\providecommand{\\MsixTableRows}{"+" ".join(rows)+"}")
out.append(f"\\providecommand{{\\MsixNoViolationSentence}}{{Over all models, orders and energies, {nb} certified bounds were compared with the reference and {'none was violated' if nv==0 else str(nv)+' were violated'}.}}")
m,ex=f"{maxw:.1e}".split('e')
out.append(f"\\providecommand{{\\MsixMaxSWidth}}{{\\ensuremath{{{m}\\times10^{{{int(ex)}}}}}}}")
f5=sq[('0.5','$(\\pi,0)$')]; f0=sq[('0','$(\\pi,0)$')]
out.append(f"\\providecommand{{\\MsixSqHighMin}}{{{dn(100*(1-f5[1]),1)}}}\\providecommand{{\\MsixSqHighMax}}{{{up(100*(1-f5[0]),1)}}}")
out.append(f"\\providecommand{{\\MsixSqZeroHigh}}{{{dn(100*(1-f0[1]),1)} to {up(100*(1-f0[0]),1)}}}")
open(W+'numbers_m6.tex','w').write("\n".join(out)+"\n"); print("\n".join(out)); print('bounds',nb,'viol',nv)
