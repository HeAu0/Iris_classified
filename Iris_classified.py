#Iris_classified
import torch #导入PyTorch深度学习框架的核心板块
import torch.nn as nn #导入PyTorch的神经网络模块并简写
import torch.optim as optim #导入PyTorch的优化器模块，简写为optim
from sklearn.datasets import load_iris #从scikit-learn库中导入加载鸢尾花数据集的函数
from sklearn.model_selection import train_test_split #导入数据集划分函数
from sklearn.preprocessing import StandardScaler #导入数据标准化工具
import numpy as np #导入NumPy科学计算库并简写
import joblib

iris = load_iris()
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test=train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

class IrisClassifier(nn.Module):
    def __init__(self):
        super(IrisClassifier, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(4,16),
            nn.ReLU(),
            nn.Linear(16,8),
            nn.ReLU(),
            nn.Linear(8,3)
        )
    def forward(self, x):
        return self.net(x)
model = IrisClassifier()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(),lr=0.01)
num_epochs = 200

for epoch in range(num_epochs):
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if(epoch + 1) % 50 == 0:
        print(f'Epoch[{epoch+1}/{num_epochs}],Loss:{loss.item():.4f}')
with torch.no_grad():
    outputs = model(X_test)
    _,predicted = torch.max(outputs,1)
    accuracy = (predicted == y_test).sum().item()/len(y_test)
    print(f'\n测试集准确率：{accuracy*100:.2f}%')
torch.save(model.state_dict(),'model.pth')
joblib.dump(scaler, 'scaler.pkl')