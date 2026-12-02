import torch
import torch.nn as nn
from multi_head_attention import MultiHeadAttention

class TransformerEncoderBlock(nn.Module):
    def __init__(self,d_model,num_heads,d_ff,dropout=0.1):
        super().__init__()
        self.attention=MultiHeadAttention(d_model,num_heads)

        self.norm1=nn.LayerNorm(d_model)
        self.norm2=nn.LayerNorm(d_model)

        self.ffn=nn.Sequential(
            nn.Linear(d_model,d_ff),
            nn.ReLU(),
            nn.Linear(d_ff,d_model)
        )

        self.dropout=nn.Dropout(dropout)

    def forward(self,x,mask=None):
        attn_output,attn_weights=self.attention(x,x,x,mask)
        x=self.norm1(x+self.dropout(attn_output))

        ffn_output=self.ffn(x)
        x=self.norm2(x+self.dropout(ffn_output))

        return x,attn_weights

if __name__=='__main__':
    B,S,D=2,3,512
    h=8
    d_ff=2048
    dropout=0.1

    x=torch.randn(B,S,D)
    mask=torch.tensor([
        [1,1,0],
        [1,1,1]
    ]).unsqueeze(1)

    encoder_block=TransformerEncoderBlock(D,h,d_ff,dropout=dropout)

    out,attn_weights=encoder_block(x,mask=mask)

    print(f"Encoder 输出形状: {out.shape}")
    print(f"注意力权重形状: {attn_weights.shape}")
    print(f"out:{out}")