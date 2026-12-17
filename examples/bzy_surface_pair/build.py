"""Paired BZY(001) initial structures. Python 3.10+, ASE, numpy."""
import argparse, json, math
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from ase import Atoms
from ase.io import write,read
from ase.geometry import get_distances

def solve(n, fraction, hydration):
    x,h=F(fraction),F(hydration)
    if not (0<x<1 and 0<=h<=1): raise ValueError('Check concentration or hydration.')
    valid=[i for i in range(1,n) if (i*h).denominator==1 and (i-i*h)%2==0]
    if n*x not in valid:
        near=sorted(valid,key=lambda i:abs(i-n*x))[:2]
        raise ValueError(f'{n} sites require {n*x} Y. Nearest count options at this hydration: {near}')
    y=int(n*x)
    return y,(y-int(y*h))//2,int(y*h)

def build(nx,ny,fraction,hydration,seed,out):
    y,v,h=solve(nx*ny*3,fraction,hydration)
    rng=np.random.default_rng(seed)
    a=4.20
    cell=[nx*a,ny*a,20+5.5*a]
    atoms=Atoms(cell=cell,pbc=[True,True,False])
    layers=[[] for _ in range(6)]
    oxy=[]
    for k in range(12):
        for i in range(nx):
            for j in range(ny):
                motif=[('Ba',0,0),('O',.5,.5)] if k%2==0 else [('Zr',.5,.5),('O',0,.5),('O',.5,0)]
                for el,u,w in motif:
                    idx=len(atoms)
                    atoms+=Atoms(el,positions=[((i+u)*a,(j+w)*a,10+(11-k)*a/2)])
                    if el=='Zr': layers[k//2].append(idx)
                    if el=='O': oxy.append(idx)
    # Place the exchanged sites in the same in-plane column.
    col=int(rng.integers(nx*ny))
    top,deep=layers[0][col],layers[2][col]
    pool=[i for row in layers[:3] for i in row if i not in (top,deep)]
    bg=list(map(int,rng.choice(pool,y-1,replace=False)))
    for i in bg: atoms[i].symbol='Y'
    vac=[]
    for t in rng.permutation(oxy):
        if len(vac)==v:break
        if not vac or min(atoms.get_distances(int(t),vac,mic=True))>=3:vac.append(int(t))
    if len(vac)<v:raise ValueError('Greedy vacancy placement failed. Try another seed.')
    ids=[i for i in range(len(atoms)) if i not in vac]
    atoms=atoms[ids]
    # O-H trial directions; disallow H within 1.35 A of any other atom.
    parents=[]
    for parent in rng.permutation([i for i in oxy if i not in vac]):
        if len(parents)==h:break
        p=ids.index(parent)
        for d in rng.permutation(np.vstack([np.eye(3),-np.eye(3)])):
            r=atoms.positions[p]+.98*d
            if r[2]<10 or r[2]>cell[2]-10:continue
            dist=get_distances([r],atoms.positions,cell=atoms.cell,pbc=atoms.pbc)[1][0]
            if np.delete(dist,p).min()>1.35:
                atoms+=Atoms('H',positions=[r])
                parents.append(int(parent))
                break
    if len(parents)!=h:raise ValueError('OH placement failed. Try another seed.')
    atoms.wrap()
    out.mkdir(parents=True,exist_ok=True)
    data=dict(seed=seed,nx=nx,ny=ny,local_fraction=str(fraction),hydration=str(hydration),
              n_Y=y,n_VO=v,n_H=h,formal_charge=-y+2*v+h,exchanged=[top,deep],
              vacancy_ids=vac,OH_parent_ids=parents,B_layers=layers,models={})
    pairs=[]
    for label,idx in [('A_L1',top),('B_L3',deep)]:
        m=atoms.copy()
        m[ids.index(idx)].symbol='Y'
        pairs.append(m)
        order=sorted(range(len(m)),key=lambda i:['Ba','Zr','Y','O','H'].index(m[i].symbol))
        path=out/('POSCAR_'+label)
        write(path,m[order],format='vasp',direct=True,vasp5=True)
        check=read(path,format='vasp')
        assert np.array_equal(check.numbers,m[order].numbers) and np.allclose(check.positions,m[order].positions)
        assert len(m)==30*nx*ny-v+h and m.symbols.count('Y')==y
        yy=sorted(bg+[idx])
        data['models'][label]=dict(Y_ids=yy,layer_counts=[len(set(yy)&set(row)) for row in layers],
            poscar_site_ids=[(ids+['H'+str(j) for j in range(h)])[i] for i in order])
    assert np.array_equal(pairs[0].positions,pairs[1].positions)
    assert [ids[i] for i in np.where(pairs[0].numbers!=pairs[1].numbers)[0]]==[top,deep]
    assert data['formal_charge']==0
    (out/'manifest.json').write_text(json.dumps(data,indent=2))
    print(len(atoms),'atoms',y,'Y',v,'vacancies',h,'H',top,deep)
    for k,z in data['models'].items(): print(k,z['layer_counts'])
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key,val in [('nx',5),('ny',4),('seed',42)]:p.add_argument('--'+key,type=int,default=val)
    p.add_argument('--fraction',default='0.20')
    p.add_argument('--hydration',default='0.50')
    p.add_argument('--out',type=Path,default=Path('results'))
    args=p.parse_args()
    if min(args.nx,args.ny)<2:p.error('nx, ny must be >=2')
    try:build(**vars(args))
    except ValueError as e:p.error(str(e))
