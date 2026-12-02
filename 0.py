import torch
import matplotlib.pyplot as plt
import math

d_model = 512
max_len = 100

pe = torch.zeros(max_len, d_model)
position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

pe[:, 0::2] = torch.sin(position * div_term)
pe[:, 1::2] = torch.cos(position * div_term)

# 画图
plt.figure(figsize=(15, 5))
plt.imshow(pe.numpy(), cmap='viridis', aspect='auto')
plt.colorbar()
plt.title("Positional Encoding (Visualization)")
plt.xlabel("Feature Dimension (d_model)")
plt.ylabel("Position (pos)")
plt.show()