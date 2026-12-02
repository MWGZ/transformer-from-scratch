import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from transformer_classifier_v4 import VisionTransformer  # 导入你的模型
from torch.utils.tensorboard import SummaryWriter
#加数据增强和cls(cls不加pos)+后面让学习率下降
# 1. 固定的数据加载（还是 CIFAR-10）
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


dataset_train = datasets.CIFAR10(root='./data', train=True, transform=transform_train, download=True)
dataset_test = datasets.CIFAR10(root='./data', train=False, transform=transform_test ,download=True)#数据增强只能用于训练集

train_loader = DataLoader(dataset=dataset_train, batch_size=256, shuffle=True)
test_loader = DataLoader(dataset=dataset_test, batch_size=256, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 2. 实例化模型
model = VisionTransformer().to(device)

# 3. 论文 5.4 的狠活：Label Smoothing
# 注意：不能光用 nn.CrossEntropyLoss()，要加 label_smoothing=0.1
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# 4. 优化器（加 weight_decay 防止 Transformer 过拟合）
optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

# 5. 论文 5.3 的狠活：Warmup 学习率调度
# 我们手写一个最简单的 warmup（前 5 个 epoch 从 1e-6 线性升到 1e-4）
# def adjust_lr(optimizer, epoch, warmup_epochs=5, base_lr=1e-4):
#     if epoch < warmup_epochs:
#         lr = base_lr * epoch / warmup_epochs
#     else:
#         lr = base_lr
#     for param_group in optimizer.param_groups:
#         param_group['lr'] = lr
# 把原来的 adjust_lr 改成这样，前5轮 warmup，5轮之后指数衰减
def adjust_lr(optimizer, epoch, warmup_epochs=5, base_lr=1e-4):
    if epoch < warmup_epochs:
        lr = base_lr * epoch / warmup_epochs
    else:
        # 从第 5 轮开始，每过 10 轮，学习率除以 10
        decay_epochs = epoch - warmup_epochs
        lr = base_lr * (0.1 ** (decay_epochs // 10))

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def train(epoch):
    writer = SummaryWriter("./logs_ViT_train")
    #loss_total_train = 0.0
    #loss_avg_train = 0.0
    best_loss = float('inf')
    for i in range(epoch):
        ep=i+1

        print(f"======第{ep}轮训练======")

        adjust_lr(optimizer, ep)

        loss_total_train = 0.0
        samples_amount_train = 0

        model.train()
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs,_ = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            loss_total_train += loss.item() * images.size(0)
            samples_amount_train += images.size(0)

        loss_avg_train = loss_total_train / samples_amount_train
        writer.add_scalar('loss/train', loss_avg_train, ep)
        print(f"第{ep}轮训练loss_avg:{loss_avg_train}")

        print(f"======第{ep}轮测试======")

        loss_total_test = 0.0
        samples_amount_test = 0
        correct = 0

        model.eval()
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs,_ = model(images)
                loss = criterion(outputs, labels)

                loss_total_test += loss.item()*images.size(0)
                samples_amount_test += images.size(0)

                _, predicted = torch.max(outputs.data, 1)
                correct += (predicted == labels).sum().item()

        loss_avg_test = loss_total_test / samples_amount_test
        correct_avg = correct / samples_amount_test * 100

        writer.add_scalar('loss/test', loss_avg_test, ep)
        writer.add_scalar('accuracy/test', correct_avg, ep)

        current_lr = optimizer.param_groups[0]['lr']

        print(f"第{ep}轮测试loss_avg_test:{loss_avg_test}")
        print(f"第{ep}轮测试correct_avg:{correct_avg}%")
        print("")
        print(f"第{ep}轮current_lr:{current_lr}")

        if loss_avg_test < best_loss:
            best_loss = loss_avg_test
            torch.save(model.state_dict(), 'best_cifar10_ViT.pth')
            print(f"🌟 发现更好的模型！测试Loss降至 {best_loss:.4f}，已保存！")

        print("")

    writer.close()

if __name__ == "__main__":
    print(f"当前使用的设备是: {device}")
    # === 加入这一行做冒烟测试 ===
    test_x = torch.randn(2, 3, 32, 32).to(device)
    with torch.no_grad():
        test_out, _ = model(test_x)
    print(f"✅ 冒烟测试通过！输出 shape: {test_out.shape}")  # 必须是 [2, 10]

    epoch = 50
    train(epoch)