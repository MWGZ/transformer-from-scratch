import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self,in_channels=3,patch_size=4,d_model=512):
        super().__init__()

        self.proj=nn.Conv2d(
            in_channels=in_channels,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self,x):#[B,3,32,32]
        x=self.proj(x)#[B,512,8,8]
        x=x.flatten(2)#[B,512,64]
        x=x.transpose(1,2)#[B,64,512]
        return x

