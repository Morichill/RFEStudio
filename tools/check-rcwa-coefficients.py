"""Verify the RCWA assembly kernels without allocating the modal eigensolver."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sys


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
import numpy as np
import capacity
from particle_gpu import GPU, RESERVE
import rcwa
import rcwa_shapes
import solver
import volume


def max_error(first,second):
    return float(np.max(np.abs(first-second)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--gpu',required=True,type=int)
    parser.add_argument('--extended',action='store_true',help='check also 841 and 961 harmonics')
    parser.add_argument('--orders',type=int,nargs='+',choices=range(5,22),
                        help='check the specified square half-orders')
    parser.add_argument('--refine-projector',action='store_true',help='also sample the largest projector at ×4')
    parser.add_argument('--projector-max',type=int,choices=(4,8),
                        help='compare ×2 with this grid at the largest harmonic basis')
    parser.add_argument('--cad-nm',type=int,choices=(750,1500),default=1500)
    args=parser.parse_args()
    if args.extended and args.orders:
        parser.error('Choose --extended or --orders.')
    args.out.mkdir(parents=True,exist_ok=True)
    fixture=json.loads((ROOT/'examples/RFE_Floquet_Analytic_Normals.optics.json')
                       .read_text(encoding='utf-8'))['settings']['volume']['config']
    c=dict(fixture,dx=args.cad_nm,lab=dict(rcwa_factorization='analytic',rcwa_projector_refinement=2))
    layers,reason=rcwa_shapes.stack(c)
    if layers is None:
        parser.error(reason)
    tags=sorted({tag for section,_ in layers for tag in (section.background,*(s.tag for s in section.shapes)) if tag})
    media=volume.material_data(c,(tag-1 for tag in tags),[c['lo']],[],{})
    epsilon=np.ones(len(c['objects'])+1,dtype=complex)
    for tag,nk in media.items():
        epsilon[tag+1]=complex(*nk[0])**2
    _,first,group=np.unique(epsilon,return_index=True,return_inverse=True)
    patterned=[(section,section.active(first[group])) for section,_ in layers]
    patterned=[(section,shapes) for section,shapes in patterned if shapes]
    if not patterned:
        parser.error('No patterned layers in the benchmark.')
    nx,ny,_=volume.bounds(c)
    scheduler=capacity.Scheduler(args.out)
    results={}
    orders=tuple(sorted(set(args.orders))) if args.orders else (11,13,14,15) if args.extended else (11,13)
    for order in orders:
        count=(2*order+1)**2
        finest=(args.projector_max or (4 if args.refine_projector else 2)) if order==orders[-1] else 2
        sizes=rcwa.gpu_sizes(nx,ny,order,order,'analytic',max(len(shapes) for _,shapes in patterned),finest)
        vram=RESERVE+sum(sizes)
        # Every difference index occurs in the convolution matrix. Compare the
        # coefficient tables once instead of expanding repeated entries.
        targets=(4*order+1)**2
        need=dict(kind='volume',ram=160*2**20+256*targets+64*finest**2*nx*ny+vram,
                  disk=8*2**20,vram=vram,limits=[])
        _,ticket=scheduler.check(need,True)
        try:
            with closing(GPU(args.gpu,1,rcwa_sizes=sizes)) as gpu:
                errors=[]
                refinements=[]
                for section,shapes in patterned:
                    params=section.background,shapes,epsilon,order,order,c
                    host=rcwa.shape_coefficients(*params,None)
                    device=rcwa.shape_coefficients(*params,gpu)
                    weights=rcwa.contour_projector(section,shapes,c,True)
                    host_p=rcwa.projector_coefficients(weights,order,order,None)
                    device_p=rcwa.projector_coefficients(weights,order,order,gpu)
                    errors.append([max_error(*pair) for pair in zip((*host,*host_p),(*device,*device_p))])
                    if finest>2:
                        fine=dict(c,lab=dict(c['lab'],rcwa_projector_refinement=finest))
                        weights=rcwa.contour_projector(section,shapes,fine,True)
                        fine_host=rcwa.projector_coefficients(weights,order,order,None)
                        fine_device=rcwa.projector_coefficients(weights,order,order,gpu)
                        refinements.append((max_error(fine_host,fine_device),max_error(fine_host,host_p)))
                values=np.max(errors,axis=0).tolist()
                if max(values)>=1.e-10:
                    raise ArithmeticError(f'OpenCL coefficient mismatch at {count} harmonics: {values}')
                results[str(count)]=dict(zip(('epsilon','inverse_epsilon','projector_xx','projector_xy'),values))
                if finest>2:
                    parity,change=np.max(refinements,axis=0).tolist()
                    if parity>=1.e-10:
                        raise ArithmeticError(f'OpenCL ×{finest} projector mismatch at {count} harmonics: {parity}')
                    results[str(count)].update({f'projector_x{finest}_gpu_error':parity,
                                                f'projector_x{finest}_change':change})
                name=gpu.name
        finally:
            scheduler.release(ticket)
    solver._save(args.out/'coefficients.json',dict(fixture=fixture,device=name,adapter=args.gpu,
                 geometry_nm=c['dx'],projector_refinement=2,bases=results))
    print(name,results)


if __name__=='__main__':
    main()
