"""Chess Mind policy/value Transformer. PyTorch is an optional dependency."""
from dataclasses import asdict,dataclass
from pathlib import Path
import chess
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
    move_aware:bool=False
    loops:int=0
    @classmethod
    def preset(cls,name):
        return {'tiny':cls(),'small':cls(192,6,6,768),'base':cls(384,8,8,1536)}[name]

def movement_tables():
    """Empty-board rules from python-chess, indexed by piece code 0..12.

    attacks[p,i,j]: piece p on i attacks j. pushes[p,i,j]: pawn p on i may advance
    to j. between[s,i,j]: square s lies strictly between i and j.
    """
    attacks=torch.zeros(13,64,64,dtype=torch.bool);pushes=torch.zeros(13,64,64,dtype=torch.bool)
    between=torch.zeros(64,64,64)
    for code in range(1,13):
        piece=chess.Piece((code-1)%6+1,code<7)
        for i in chess.SQUARES:
            b=chess.BaseBoard.empty();b.set_piece_at(i,piece)
            for j in b.attacks(i):attacks[code,i,j]=True
            if piece.piece_type==chess.PAWN:
                step=8 if piece.color else -8;home=1 if piece.color else 6
                for j in (i+step,i+2*step) if chess.square_rank(i)==home else (i+step,):
                    if 0<=j<64:pushes[code,i,j]=True
    for i in chess.SQUARES:
        for j in chess.SQUARES:
            for s in chess.SquareSet.between(i,j):between[s,i,j]=1.
    return attacks,pushes,between.view(64,4096)

class Movement(nn.Module):
    """Current piece movement as three [B,64,64] relations between squares.

    Rules only: attacks, attacks blocked by a piece, and pawn advances, each seen
    from the moving piece; attacks and blocked attacks also from the target.
    """
    def __init__(self):
        super().__init__();attacks,pushes,between=movement_tables()
        self.register_buffer('attacks',attacks,persistent=False);self.register_buffer('pushes',pushes,persistent=False)
        self.register_buffer('between',between,persistent=False)
    def forward(self,squares):
        origin=torch.arange(64,device=squares.device);occupied=squares>0;blocked=(occupied.to(self.between.dtype)@self.between).view(-1,64,64)>.5
        reach=self.attacks[squares,origin];hit=reach&~blocked;ray=reach&blocked
        push=self.pushes[squares,origin]&~blocked&~occupied[:,None,:]
        return hit,ray,push

class MoveBias(nn.Module):
    """Learned attention preference per head for each piece's movement and for square offsets."""
    def __init__(self,heads):
        super().__init__();self.out=nn.Parameter(torch.zeros(3,13,heads));self.into=nn.Parameter(torch.zeros(2,13,heads))
        self.offset=nn.Parameter(torch.zeros(225,heads))
        s=torch.arange(64);d=(s[None]//8-s[:,None]//8+7)*15+s[None]%8-s[:,None]%8+7
        self.register_buffer('delta',d,persistent=False)
    def forward(self,squares,relations):
        bias=self.offset[self.delta].permute(2,0,1)[None]
        for k,r in enumerate(relations):
            bias=bias+self.out[k][squares].permute(0,2,1)[:,:,:,None]*r[:,None]
            if k<2:bias=bias+self.into[k][squares].permute(0,2,1)[:,:,None,:]*r.transpose(1,2)[:,None]
        return F.pad(bias,(1,0,1,0))  # the summary token has no square

class Block(nn.Module):
    """Pre-LN attention and GELU feed-forward residual block."""
    def __init__(self,cfg):
        super().__init__();d=cfg.d_model
        self.norm1=nn.LayerNorm(d);self.norm2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.Linear(d,cfg.ffn_dim),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(cfg.ffn_dim,d))
        self.drop=nn.Dropout(cfg.dropout);self.heads=cfg.n_heads
        self.moves=MoveBias(cfg.n_heads) if cfg.move_aware else None
    def forward(self,x,squares=None,relations=None):
        b,n,d=x.shape;y=self.norm1(x)
        q,k,v=self.qkv(y).reshape(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        bias=None if self.moves is None else self.moves(squares,relations).to(q.dtype)
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=bias,dropout_p=self.drop.p if self.training else 0.)
        a=a.transpose(1,2).contiguous().view(b,n,d)
        x=x+self.drop(self.proj(a));return x+self.drop(self.ff(self.norm2(x)))

class ChessTransformer(nn.Module):
    """a1=0; candidate actions=(from,to,promotion ID).
    WDL order: White win, draw, White loss. Full repetition is not encoded.
    side_relative shows the network every board from the mover's side, so both
    colours share weights. Inputs, token order and WDL outputs stay absolute.
    move_aware lets attention follow how the pieces on this board can move.
    loops reuses all blocks that many times; 0 is the plain single pass.
    """
    def __init__(self,config=Config()):
        super().__init__();self.config=config;d=config.d_model
        if d%config.n_heads or min(d,config.n_heads,config.n_layers,config.ffn_dim)<1:raise ValueError('invalid transformer dimensions')
        self.piece=nn.Embedding(13,d);self.rank=nn.Embedding(8,d);self.file=nn.Embedding(8,d)
        self.cls=nn.Parameter(torch.zeros(1,1,d));self.meta=nn.Sequential(nn.Linear(12,d),nn.GELU(),nn.Linear(d,d))
        self.blocks=nn.ModuleList([Block(config) for _ in range(config.n_layers)]);self.norm=nn.LayerNorm(d)
        self.promotion=nn.Embedding(5,d//4);self.policy=nn.Sequential(nn.Linear(3*d+d//4,d),nn.GELU(),nn.Linear(d,1))
        self.value=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,3))
        self.movement=Movement() if config.move_aware else None
        if config.loops<0:raise ValueError('loops must be nonnegative')
        self.loops=config.loops;self.carry=nn.LayerNorm(d) if config.loops else None  # loops may be raised after training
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
    def encode_steps(self,squares,metadata,loops=None):
        """Encoded board after each loop; a plain model has exactly one.

        Every loop reuses the same blocks and sees the original board again, so
        more loops add calculation without adding parameters.
        """
        if squares.ndim!=2 or squares.shape[1]!=64 or metadata.shape!=(squares.shape[0],12):raise ValueError('expected [B,64] squares and [B,12] metadata')
        loops=(self.loops or 1) if loops is None else loops
        if loops<1 or (loops>1 and self.carry is None):raise ValueError('this model cannot run that many loops')
        black=metadata[:,0]<.5
        if self.config.side_relative:squares,metadata=self.to_mover(squares,metadata)
        x=self.piece(squares)+self.rank(self.ranks)+self.file(self.files)
        x=start=torch.cat((self.cls.expand(x.shape[0],-1,-1)+self.meta(metadata).unsqueeze(1),x),dim=1)
        relations=None if self.movement is None else self.movement(squares)
        for step in range(loops):
            if step:x=start+self.carry(x)
            for block in self.blocks:x=block(x,squares,relations)
            y=self.norm(x)
            if self.config.side_relative:
                # Return tokens in absolute square order so action gathering is unchanged.
                y=torch.cat((y[:,:1],torch.where(black[:,None,None],y[:,1:][:,self.mirror],y[:,1:])),dim=1)
            yield y
    def encode(self,squares,metadata,loops=None):
        for x in self.encode_steps(squares,metadata,loops):pass
        return x
    def heads(self,x,metadata,actions,legal_mask):
        b,n,_=actions.shape
        src=actions[:,:,0].unsqueeze(-1).expand(-1,-1,x.shape[-1]);dst=actions[:,:,1].unsqueeze(-1).expand_as(src)
        hs=x[:,1:].gather(1,src);ht=x[:,1:].gather(1,dst);hg=x[:,:1].expand(-1,n,-1)
        logits=self.policy(torch.cat((hs,ht,hg,self.promotion(actions[:,:,2])),dim=-1)).squeeze(-1)
        logits=logits.masked_fill(~legal_mask,float('-inf'))
        return logits,self.wdl(x,metadata)
    def forward_steps(self,squares,metadata,actions,legal_mask,loops=None):
        """Move scores and WDL after every loop."""
        if actions.ndim!=3 or actions.shape[-1]!=3 or legal_mask.shape!=actions.shape[:2] or legal_mask.dtype!=torch.bool:raise ValueError('invalid action mask')
        if not legal_mask.any(dim=1).all():raise ValueError('each row requires at least one legal action; handle terminal positions separately')
        return [self.heads(x,metadata,actions,legal_mask) for x in self.encode_steps(squares,metadata,loops)]
    def forward(self,squares,metadata,actions,legal_mask):
        return self.forward_steps(squares,metadata,actions,legal_mask)[-1]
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
