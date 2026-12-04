import torch

# 1. 造数据：y = X @ true_w + true_b + 噪声
torch.manual_seed(0)
true_w = torch.tensor([2.0, -3.4])
true_b = 4.2
N = 1000
X = torch.randn(N, 2)                  # (1000, 2)
y = X @ true_w + true_b                # (1000,)
y += 0.01 * torch.randn(N)
y = y.reshape(-1, 1)                   # 变成 (1000, 1)，和预测值的形状一致

# 2. 初始化参数
w = torch.normal(0, 0.01, size=(2, 1), requires_grad=True)
b = torch.zeros(1, requires_grad=True)

# 3. 模型和损失
def linreg(X, w, b):
    return X @ w + b                   # (batch, 2) @ (2, 1) -> (batch, 1)

def squared_loss(y_hat, y):
    return ((y_hat - y) ** 2 / 2).mean()

# 4. 小批量生成器
def data_iter(batch_size, X, y):
    idx = torch.randperm(len(X))       # 打乱下标
    for i in range(0, len(X), batch_size):
        j = idx[i:i + batch_size]
        yield X[j], y[j]

# 5. 训练
lr, epochs, batch_size = 0.03, 3, 10
for epoch in range(epochs):
    for Xb, yb in data_iter(batch_size, X, y):
        loss = squared_loss(linreg(Xb, w, b), yb)   # 前向 + 算 loss
        loss.backward()                             # 求梯度，结果存进 w.grad、b.grad
        with torch.no_grad():                       # 更新参数这一步不需要记录计算图
            w -= lr * w.grad
            b -= lr * b.grad
            w.grad.zero_()                          # 清零，否则梯度会累加
            b.grad.zero_()
    with torch.no_grad():
        train_l = squared_loss(linreg(X, w, b), y)
    print(f"epoch {epoch + 1}, loss {train_l:.6f}")

print("学到的 w:", w.detach().reshape(-1), " 真实 w:", true_w)
print("学到的 b:", round(b.item(), 4), " 真实 b:", true_b)