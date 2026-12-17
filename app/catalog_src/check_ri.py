"""Regression tests for the shipped RefractiveIndex.INFO snapshot."""
import math
from collections import Counter
from . import ri

def main():
    cards=ri.search(limit=-1)
    assert len(cards)==ri.count()==3559
    assert ri.info()['linear_sets']=='3480'
    assert ri.info()['nonlinear_sets']=='240'
    assert ri.search('WO₃')[0]['id']=='main/WO3/Kulikova'
    assert math.isclose(ri.nk('main/SiO2/Malitson',0.55)[0],1.45991088647,abs_tol=1e-10)
    assert math.isclose(ri.nk('specs/SCHOTT-optical/N-BK7',0.5875618)[0],1.51680,abs_tol=1e-5)
    assert math.isclose(ri.nk('glass/soda-lime/Rubin-clear',0.55)[1],2.20e-7,abs_tol=1e-13)
    for wrong in [0,float('nan'),0.2,6.8]:
        try: ri.nk('main/SiO2/Malitson',wrong)
        except ValueError: pass
        else: raise AssertionError('Extrapolation guard failed')
    invalid=Counter()
    valid=0
    for card in cards:
        key=card['id']
        if not card['has_n']:
            try: ri.nk(key,card['lo'])
            except ValueError: continue
            raise AssertionError('Incomplete data accepted: '+key)
        for i in range(129):
            x=card['lo']*((card['hi']/card['lo'])**(i/128))
            try: n,k=ri.nk(key,x)
            except ValueError:
                invalid[key]+=1
                continue
            assert math.isfinite(n) and math.isfinite(k)
            valid+=1
    assert set(invalid)=={'main/CS2/Chemnitz','main/GaSe/Chen-n-o','main/GaSe/Chen-n-e','main/GaSe/Kato-o','main/GaSe/Kato-e'}
    assert valid==456519 and sum(invalid.values())==12
    print(f'{len(cards)} cards. Valid evaluations: {valid}. Rejected in resonance bands: {sum(invalid.values())}.')
if __name__=='__main__':
    main()
