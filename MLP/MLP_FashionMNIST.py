import torch
import os
from torch.utils.data import DataLoader,random_split
from torchvision import datasets
from torchvision.transforms import v2
import matplotlib
from pathlib import Path
#0.基础设置
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
DATA_Root = os.path.expanduser("~/data")
OUT_DIR = Path(__file__).parent
Transform = v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True)])
BATCH_SIZE = 256
torch.manual_seed(0)
LR = 1e-3
EPOCHS = 15
#1.导入数据集
full_train_data = datasets.FashionMNIST(
    DATA_Root,
    train=True,
    download=True,
    transform=Transform
)
    #测试集和验证集
train_data,val_data=random_split(full_train_data, [55000, 5000],generator=torch.Generator().manual_seed(0))

test_data = datasets.FashionMNIST(
    DATA_Root,
    train=False,
    download=True,
    transform=Transform
)
    #shuffle打乱数据,num_workers子进程数，在训练时同步准备训练数据（按经验、实际效果选值）
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, num_workers=2)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, num_workers=2)

from torch import nn
#2.初始化神经网络
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten() #将28x28图片展平为向量（784），保留batch维（256x784）
        self.net = nn.Sequential(
            nn.Linear(28*28, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.net(x)
        return logits
model = MLP().to(device)

#3.损失函数和优化器
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

#4.训练一个epoch
def train_one_epoch(loader):
    model.train()      #模型训练模式，不同模式会对模型中特殊层产生影响，养成编写习惯
    total_loss, correct, n = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)                 # 1. 前向
        loss = loss_fn(logits, y)         # 2. 算 loss
        optimizer.zero_grad()             # 3. 清零梯度
        loss.backward()                   # 4. 反向传播
        optimizer.step()                  # 5. 更新参数

        total_loss += loss.item() * len(y)                  #计算总损失
        correct += (logits.argmax(1) == y).sum().item()     #计算准确数
        n += len(y)
    return total_loss / n, correct / n                      #计算平均loss和平均准确率

#5.评估
@torch.no_grad()
def evaluate(loader):
    model.eval()        #模型评估模式，不同模式会对模型中特殊层产生影响，养成编写习惯
    total_loss, correct, n = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        total_loss += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n

import time
#6.主循环
history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_acc = 0.0
for epoch in range(EPOCHS):
    t0 = time.time()
    tr_loss, tr_acc = train_one_epoch(train_loader)
    va_loss, va_acc = evaluate(val_loader)
    for k, v in zip(history, [tr_loss, va_loss, tr_acc, va_acc]):
        history[k].append(v)
    if va_acc > best_acc:                       # 只保存验证集上最好的模型
        best_acc = va_acc
        torch.save(model.state_dict(), OUT_DIR/ "mlp_best.pt")
    print(f"epoch {epoch + 1:2d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
          f"val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time() - t0:.1f}s")

# ---------- 7. 用最好的模型在测试集上评估一次 ----------
model.load_state_dict(torch.load(OUT_DIR/ "mlp_best.pt"))
te_loss, te_acc = evaluate(test_loader)
print(f"best val acc {best_acc:.4f} | test acc {te_acc:.4f}")

matplotlib.use("Agg")                 # 不弹窗口，直接存图
import matplotlib.pyplot as plt

ep = range(1, EPOCHS + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(ep, history["train_loss"], label="train")
ax1.plot(ep, history["val_loss"], label="val")
ax1.set_xlabel("epoch"); ax1.set_ylabel("loss"); ax1.legend()
ax2.plot(ep, history["train_acc"], label="train")
ax2.plot(ep, history["val_acc"], label="val")
ax2.set_xlabel("epoch"); ax2.set_ylabel("accuracy"); ax2.legend()
fig.tight_layout()
fig.savefig(OUT_DIR/ "loss_curve.png", dpi=120)