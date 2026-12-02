import torch.nn as nn
from attention_mask import ScaledDotProductAttention
import torch

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model//num_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)

        self.fc = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(d_k = self.d_k)

    def forward(self, Q, K, V, mask = None):
        Q = self.W_Q(Q)
        K = self.W_K(K)
        V = self.W_V(V)

        batch_size, seq_len, _ = Q.shape
        Q = Q.view(batch_size,seq_len,self.num_heads,self.d_k).transpose(1,2)
        K = K.view(batch_size,seq_len,self.num_heads,self.d_k).transpose(1,2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        if mask is not None:
            mask=mask.unsqueeze(1)

        output, attention_weights=self.attention(Q,K,V,mask=mask)

        output=output.transpose(1,2).contiguous().view(batch_size,seq_len,self.d_model)

        output=self.fc(output)

        return output,attention_weights

if __name__ == '__main__':
    B,S,D=2,3,512
    h=8

    x=torch.randn(B,S,D)

    mask=torch.tensor([[1,1,0],[1,1,1]])
    mask=mask.unsqueeze(1)

    multiheadattention=MultiHeadAttention(D,h)
    output,attention_weights=multiheadattention(x,x,x,mask)

    print(output.shape)
    print(attention_weights.shape)

    print(attention_weights)