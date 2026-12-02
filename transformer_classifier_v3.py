import torch
import torch.nn as nn
from PatchEmbedding import *
from transformer_encoder import *

class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len=100):
        super().__init__()

        pe=torch.zeros(max_len,d_model)#[100,512]

        position=torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)#[100,1]
        div_term=torch.exp(torch.arange(0,d_model,2).float()*(-torch.log(torch.tensor(10000.0))/d_model)).unsqueeze(0)#[1,256]

        pe[:,0::2]=torch.sin(position*div_term)
        pe[:,1::2]=torch.cos(position*div_term)

        pe=pe.unsqueeze(0)#方便广播到批次维
        self.register_buffer('pe',pe)

    def forward(self,x):
        x=x+self.pe[:,:x.size(1),:]#[B,S,D]
        return x


class VisionTransformer(nn.Module):
    def __init__(self,in_channels=3,patch_size=4,d_model=512,max_len=100,
                 num_heads=8,d_ff=2048,dropout=0.1,num_layers=6,num_classes=10):
        super().__init__()
        self.patch_embedding=PatchEmbedding(in_channels,patch_size,d_model)#变成transformer认识的结构
        self.pos_encoding=PositionalEncoding(d_model,max_len)#加上位置信息
        self.cls_token=nn.Parameter(torch.randn(1,1,d_model))#面对动态的批次，初始化的参数是静态的，无法事先拿到批次信息，那就先定义一个静态的模板
        self.layers=nn.ModuleList([
            TransformerEncoderBlock(d_model,num_heads,d_ff,dropout)for _ in range(num_layers)
        ])
        self.norm=nn.LayerNorm(d_model)
        self.head=nn.Linear(d_model,num_classes)
    def forward(self,x,mask=None):#[B,3,32,32]
        x=self.patch_embedding(x)
        cls_token = self.cls_token.expand(x.size(0), -1, -1)  # 先扩展
        x = torch.cat((cls_token, x), dim=1)  # 拼接
        x=self.pos_encoding(x)
        for layer in self.layers:
            x,attn_weights=layer(x,mask=mask)
        x=self.norm(x)
        x=x[:,0,:]
        x=self.head(x)

        return x,attn_weights

if __name__ == '__main__':
    x=torch.randn(4,3,32,32)
    vt=VisionTransformer()
    x,att=vt(x)
    print(x.shape)
    print(att.shape)
