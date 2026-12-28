"""Chess Mind policy/value Transformer. PyTorch is an optional dependency."""
from dataclasses import asdict,dataclass
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from .transformer_data import encode_state,legal_actions

ENCODING_VERSION=1

@dataclass(frozen=True)
class Config:
    d_model:int=64
    n_heads:int=4
    n_layers:int=4
    ffn_dim:int=256
    dropout:float=0.1
    side_relative:bool=False
    @classmethod
    def preset(cls,name):
        return {'tiny':cls(),'small':cls(192,6,6,768),'base':cls(384,8,8,1536)}[name]

class Block(nn.Module):
    """Pre-LN attention and GELU feed-forward residual block."""
    def __init__(self,cfg):
        super().__init__();d=cfg.d_model
        self.norm1=nn.LayerNorm(d);self.norm2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.Linear(d,cfg.ffn_dim),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(cfg.ffn_dim,d))
        self.drop=nn.Dropout(cfg.dropout);self.heads=cfg.n_heads
    def forward(self,x):
        b,n,d=x.shape;y=self.norm1(x)
        q,k,v=self.qkv(y).reshape(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,dropout_p=self.drop.p if self.training else 0.)
        a=a.transpose(1,2).contiguous().view(b,n,d)
        x=x+self.drop(self.proj(a));return x+self.drop(self.ff(self.norm2(x)))

class ChessTransformer(nn.Module):
    """a1=0; candidate actions=(from,to,promotion ID).
    WDL order: White win, draw, White loss. Full repetition is not encoded.
    side_relative shows the network every board from the mover's side, so both
    colours share weights. Inputs, token order and WDL outputs stay absolute.
    """
    def __init__(self,config=Config()):
        super().__init__();self.config=config;d=config.d_model
        if d%config.n_heads or min(d,config.n_heads,config.n_layers,config.ffn_dim)<1:raise ValueError('invalid transformer dimensions')
        self.piece=nn.Embedding(13,d);self.rank=nn.Embedding(8,d);self.file=nn.Embedding(8,d)
        self.cls=nn.Parameter(torch.zeros(1,1,d));self.meta=nn.Sequential(nn.Linear(12,d),nn.GELU(),nn.Linear(d,d))
        self.blocks=nn.ModuleList([Block(config) for _ in range(config.n_layers)]);self.norm=nn.LayerNorm(d)
        self.promotion=nn.Embedding(5,d//4);self.policy=nn.Sequential(nn.Linear(3*d+d//4,d),nn.GELU(),nn.Linear(d,1))
        self.value=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,3))
        self.register_buffer('ranks',torch.arange(64)//8,persistent=False);self.register_buffer('files',torch.arange(64)%8,persistent=False)
        self.register_buffer('mirror',torch.arange(64)^56,persistent=False)
    def to_mover(self,squares,metadata):
        """Mirror ranks and swap colours for rows where Black is to move."""
        black=metadata[:,:1]<.5
        flipped=squares[:,self.mirror];flipped=torch.where(flipped==0,flipped,(flipped+5)%12+1)
        meta=metadata[:,[0,3,4,1,2,5,6,7,8,9,10,11]].clone();meta[:,0]=1.
        return torch.where(black,flipped,squares),torch.where(black,meta,metadata)
    def white_wdl(self,logits,metadata):
        """Convert WDL logits from the mover's side to White's when needed."""
        if not self.config.side_relative:return logits
        black=(metadata[:,0]<.5).view(-1,*[1]*(logits.ndim-1))
        return torch.where(black,logits.flip(-1),logits)
    def wdl(self,encoded,metadata):
        return self.white_wdl(self.value(encoded[:,0]),metadata)
    def encode(self,squares,metadata):
        if squares.ndim!=2 or squares.shape[1]!=64 or metadata.shape!=(squares.shape[0],12):raise ValueError('expected [B,64] squares and [B,12] metadata')
        black=metadata[:,0]<.5
        if self.config.side_relative:squares,metadata=self.to_mover(squares,metadata)
        x=self.piece(squares)+self.rank(self.ranks)+self.file(self.files)
        x=torch.cat((self.cls.expand(x.shape[0],-1,-1)+self.meta(metadata).unsqueeze(1),x),dim=1)
        for block in self.blocks:x=block(x)
        x=self.norm(x)
        if self.config.side_relative:
            # Return tokens in absolute square order so action gathering is unchanged.
            x=torch.cat((x[:,:1],torch.where(black[:,None,None],x[:,1:][:,self.mirror],x[:,1:])),dim=1)
        return x
    def forward(self,squares,metadata,actions,legal_mask):
        if actions.ndim!=3 or actions.shape[-1]!=3 or legal_mask.shape!=actions.shape[:2] or legal_mask.dtype!=torch.bool:raise ValueError('invalid action mask')
        if not legal_mask.any(dim=1).all():raise ValueError('each row requires at least one legal action; handle terminal positions separately')
        x=self.encode(squares,metadata);b,n,_=actions.shape
        src=actions[:,:,0].unsqueeze(-1).expand(-1,-1,x.shape[-1]);dst=actions[:,:,1].unsqueeze(-1).expand_as(src)
        hs=x[:,1:].gather(1,src);ht=x[:,1:].gather(1,dst);hg=x[:,:1].expand(-1,n,-1)
        logits=self.policy(torch.cat((hs,ht,hg,self.promotion(actions[:,:,2])),dim=-1)).squeeze(-1)
        logits=logits.masked_fill(~legal_mask,float('-inf'))
        return logits,self.wdl(x,metadata)
    def parameter_count(self):return sum(p.numel() for p in self.parameters())

@torch.inference_mode()
def predict(model,board,device=None,clocks_known=False,history_available=False):
    """Raw 0-ply policy, no search or terminal shortcut."""
    device=device or next(model.parameters()).device;moves,actions=legal_actions(board)
    if not moves:raise ValueError('terminal position has no legal policy; handle outcome externally')
    sq,meta=encode_state(board,history_available=history_available,clocks_known=clocks_known);model.eval()
    logits,wdl=model(torch.tensor([sq],device=device),torch.tensor([meta],dtype=torch.float32,device=device),
                     torch.tensor([actions],device=device),torch.ones((1,len(moves)),dtype=torch.bool,device=device))
    return moves,logits.softmax(-1)[0].cpu(),wdl.softmax(-1)[0].cpu()

def save_checkpoint(path,model,metadata):
    if 'dataset_sha256' not in metadata or 'metrics' not in metadata:raise ValueError('checkpoint requires dataset hash and metrics')
    torch.save({'encoding_version':ENCODING_VERSION,'config':asdict(model.config),'state_dict':model.state_dict(),'metadata':metadata},Path(path))

def load_checkpoint(path,device='cpu'):
    obj=torch.load(Path(path),map_location=device,weights_only=True)
    if obj['encoding_version']!=ENCODING_VERSION:raise ValueError('incompatible encoding')
    model=ChessTransformer(Config(**obj['config']));model.load_state_dict(obj['state_dict'],strict=True);model.to(device).eval()
    return model,obj['metadata']
