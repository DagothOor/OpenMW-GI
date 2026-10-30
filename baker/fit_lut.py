"""Fit a 3D LUT (display sRGB -> display sRGB) from screenshot pairs
(original, graded reference).  Robust to small local differences: the
images are compared at low resolution, the LUT is a smooth field fitted by
data-weighted diffusion, identity where there is no data."""
import numpy as np, glob, sys, json
from PIL import Image, ImageFilter
N=17
def load(f,W=320,H=180):
    im=Image.open(f).convert('RGB').filter(ImageFilter.GaussianBlur(3)).resize((W,H),Image.BILINEAR)
    return np.asarray(im).astype(np.float64)/255
def mask(H,W):
    m=np.ones((H,W),bool)
    m[int(H*0.9):, :int(W*0.12)]=False   # HUD bars
    m[int(H*0.88):, int(W*0.93):]=False  # minimap
    return m
def fit(pairs, smooth_iter=400):
    acc=np.zeros((N,N,N,3)); wt=np.zeros((N,N,N))
    for src,ref,w in pairs:
        a=load(src); b=load(ref); m=mask(*a.shape[:2])
        a=a[m]; b=b[m]
        g=a*(N-1); i0=np.floor(g).astype(int).clip(0,N-2); f=g-i0
        d=b-a
        for dx in (0,1):
          for dy in (0,1):
            for dz in (0,1):
                ww=((f[:,0] if dx else 1-f[:,0])*(f[:,1] if dy else 1-f[:,1])*(f[:,2] if dz else 1-f[:,2]))*w
                idx=(i0[:,0]+dx,i0[:,1]+dy,i0[:,2]+dz)
                np.add.at(wt,idx,ww); np.add.at(acc,idx,ww[:,None]*d)
    data=acc/np.maximum(wt,1e-9)[...,None]
    conf=wt/(wt+2.0)          # confidence of a cell's mean
    D=np.zeros_like(data)
    for it in range(smooth_iter):
        P=np.pad(D,((1,1),(1,1),(1,1),(0,0)),mode='edge')
        nb=(P[2:,1:-1,1:-1]+P[:-2,1:-1,1:-1]+P[1:-1,2:,1:-1]+P[1:-1,:-2,1:-1]+P[1:-1,1:-1,2:]+P[1:-1,1:-1,:-2])/6
        # pull towards data where confident, towards 0 (identity) slightly everywhere
        D=conf[...,None]*data+(1-conf[...,None])*nb*0.995
    g=np.linspace(0,1,N)
    I=np.stack(np.meshgrid(g,g,g,indexing='ij'),-1)
    return np.clip(I+D,0,1), wt
def apply(lut, img):
    a=np.asarray(img).astype(np.float64)/255
    g=a*(N-1); i0=np.floor(g).astype(int).clip(0,N-2); f=g-i0
    out=np.zeros_like(a)
    for dx in (0,1):
      for dy in (0,1):
        for dz in (0,1):
            ww=((f[...,0] if dx else 1-f[...,0])*(f[...,1] if dy else 1-f[...,1])*(f[...,2] if dz else 1-f[...,2]))
            out+=ww[...,None]*lut[i0[...,0]+dx,i0[...,1]+dy,i0[...,2]+dz]
    return Image.fromarray((out.clip(0,1)*255+0.5).astype(np.uint8))
if __name__=='__main__':
    R='/root/work/refs/'
    def p(k,w=1.0):
        s=[f for f in glob.glob(R+k+'*.jpg') if '_ref' not in f][0]; r=[f for f in glob.glob(R+k+'*.jpg') if '_ref' in f][0]; return (s,r,w)
    groups={'day':[p('4')],'evening':[p('1'),p('2',0.5),p('5')],'night':[p('6')],'interior':[p('3')]}
    luts={}
    for name,pr in groups.items():
        lut,wt=fit(pr); luts[name]=lut
        np.save(f'/root/work/lut/lut_{name}.npy',lut)
        print(name,'cells with data',int((wt>1).sum()),'of',N**3)
        for s,r,_ in pr:
            im=Image.open(s).convert('RGB')
            out=apply(lut,im)
            h=360; ims=[im,out,Image.open(r).convert('RGB')]
            ims=[x.resize((int(x.width*h/x.height),h)) for x in ims]
            c=Image.new('RGB',(sum(x.width for x in ims),h)); x0=0
            for x in ims: c.paste(x,(x0,0)); x0+=x.width
            c.save('/tmp/claude-0/lutcmp_'+s.split('/')[-1])
