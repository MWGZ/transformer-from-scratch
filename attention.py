import torch.nn as nn
import torch
import math
class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super().__init__()
        self.d_k = d_k

    def forward(self, Q, K, V):
        scores = torch.matmul(Q, K.transpose(-2, -1))/math.sqrt(self.d_k)

        attention_weights = torch.softmax(scores, dim=-1)

        output = torch.matmul(attention_weights, V)

        return output, attention_weights


if __name__ == '__main__':
    B, S, D = 2, 3, 512

    Q = torch.randn(B, S, D)
    K = torch.randn(B, S, D)
    V = torch.randn(B, S, D)

    attention = ScaledDotProductAttention(d_k=D)
    output, attention_weights = attention(Q, K, V)

    print(f"输出output形状：{output.shape}")
    print(f"输出attention_weights形状：{attention_weights.shape}")

    print(attention_weights.sum(dim=-1))
    print(attention_weights)