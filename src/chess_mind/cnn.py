"""Small spatial value network with explicit NumPy gradients."""
import json
import numpy as np
from .value import INPUTS, FEATURE_VERSION, SCALE

def conv(x,w,b):
    windows=np.lib.stride_tricks.sliding_window_view(np.pad(x,((0,0),(0,0),(1,1),(1,1))), (3,3),axis=(2,3))
    return np.einsum("ncyxij,ocij->noyx",windows,w,optimize=True)+b[None,:,None,None]

def conv_backward(x,w,g):
    padded=np.pad(x,((0,0),(0,0),(1,1),(1,1)))
    windows=np.lib.stride_tricks.sliding_window_view(padded,(3,3),axis=(2,3))
    gw=np.einsum("noyx,ncyxij->ocij",g,windows,optimize=True)
    gx=np.zeros_like(padded)
    for i in range(3):
        for j in range(3):
            gx[:,:,i:i+8,j:j+8]+=np.einsum("noyx,oc->ncyx",g,w[:,:,i,j],optimize=True)
    return gx[:,:,1:-1,1:-1],gw,g.sum(axis=(0,2,3))

class ConvValueNet:
    def __init__(self,hidden=32,seed=0):
        if hidden<1: raise ValueError("hidden must be positive")
        self.hidden=hidden
        rng=np.random.default_rng(seed)
        self.w1=rng.normal(0,.05,(hidden,18,3,3)); self.b1=np.zeros(hidden)
        self.w2=rng.normal(0,.04,(hidden,hidden,3,3)); self.b2=np.zeros(hidden)
        self.wh=rng.normal(0,.015,(hidden*64+4,hidden)); self.bh=np.zeros(hidden)
        self.v=rng.normal(0,.025,hidden); self.c=np.zeros(1)
    def parameters(self):
        return (self.w1,self.b1,self.w2,self.b2,self.wh,self.bh,self.v,self.c)
    def forward(self,x):
        a=x[:,:1152].reshape(-1,18,8,8)
        h1=np.tanh(conv(a,self.w1,self.b1))
        h2=np.tanh(conv(h1,self.w2,self.b2))
        z=np.concatenate((h2.reshape(len(x),-1),x[:,1152:]),axis=1)
        h=np.tanh(z@self.wh+self.bh)
        y=np.tanh(h@self.v+self.c)
        return (a,h1,h2,z,h),y
    def gradients(self,x,y):
        (a,h1,h2,z,h),pred=self.forward(x)
        dy=2*(pred-y)*(1-pred**2)/len(y)
        gv=h.T@dy; gc=np.array([dy.sum()])
        dh=np.outer(dy,self.v)*(1-h**2)
        gwh=z.T@dh; gbh=dh.sum(axis=0)
        gh2=(dh@self.wh.T)[:,:self.hidden*64].reshape(h2.shape)*(1-h2**2)
        gh1,gw2,gb2=conv_backward(h1,self.w2,gh2)
        _,gw1,gb1=conv_backward(a,self.w1,gh1*(1-h1**2))
        return (gw1,gb1,gw2,gb2,gwh,gbh,gv,gc)
    def fit_epoch(self,x,y,lr=.01):
        if not np.isfinite(lr) or lr<=0 or not len(y): raise ValueError("invalid training input")
        loss=float(np.mean((self.forward(x)[1]-y)**2))
        for p,g in zip(self.parameters(),self.gradients(x,y)): p-=lr*g
        return loss
    def evaluate(self,board):
        from .value import features
        return float(self.forward(features(board)[None])[1][0])
    def evaluate_cp(self,board):
        return int(round(SCALE*np.arctanh(np.clip(self.evaluate(board),-.999,.999))))
    def save(self,path,metadata):
        with open(path,"wb") as f:
            np.savez_compressed(f,**dict(zip(("w1","b1","w2","b2","wh","bh","v","c"),self.parameters())),metadata=np.array(json.dumps(metadata,sort_keys=True)))
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z["metadata"]))
            if meta["feature_version"]!=FEATURE_VERSION or meta["architecture"]!="cnn": raise ValueError("incompatible checkpoint")
            m=cls(int(meta["hidden"]))
            for name,p in zip(("w1","b1","w2","b2","wh","bh","v","c"),m.parameters()):
                a=z[name]
                if a.shape!=p.shape or not np.isfinite(a).all(): raise ValueError("invalid checkpoint")
                p[...] = a
        return m,meta
