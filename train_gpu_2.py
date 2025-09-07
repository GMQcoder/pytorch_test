import time

import torch
import torchvision
from torch import nn
from torch.utils.tensorboard import SummaryWriter

# from model_Net import *
#准备数据集
train_data = torchvision.datasets.CIFAR10(r'dataset1', train=True, download=True, transform=torchvision.transforms.ToTensor())

test_data = torchvision.datasets.CIFAR10(r'dataset2', train=False, download=True, transform=torchvision.transforms.ToTensor())


#定义训练的设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#长度
train_data.size = len(train_data)
test_data.size = len(test_data)

print(f'训练集长度为:{train_data.size}')
print(f'测试集长度为：{test_data.size}')

#利用DataLoader() 加载数据集
train_loader = torch.utils.data.DataLoader(train_data, batch_size=64)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=64)


#搭建神经网络 model_Net
class Net(torch.nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 32, 5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,32,5,1,2,),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,5,1,2),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64*4*4,64),
            nn.Linear(64,10)
        )


    def forward(self, x):
        x = self.model(x)
        return x

#创建网络模型
net = Net()
# if torch.cuda.is_available():
#     net = net.cuda()
net.to(device)

#损失函数
loss_fn = nn.CrossEntropyLoss()
# if torch.cuda.is_available():
#     loss_fn = loss_fn.cuda()
loss_fn.to(device)

#优化器
learning_rate = 1e-2
optimizer = torch.optim.SGD(net.parameters(), lr=learning_rate)

#设置网络的一些参数
#记录训练次数
total_train_step = 0
#记录测试次数
total_test_step = 0
#训练轮数
epoch = 10

#添加tensorboard
writer = SummaryWriter(r'logs_train')

start_time = time.time()

for i in range(epoch):
    print(f'第{i+1}轮训练开始')
    #训练开始
    net.train()
    for data in train_loader:
        imgs,targets = data
        # if torch.cuda.is_available():
        #     imgs = imgs.cuda()
        #     targets = targets.cuda()
        imgs = imgs.to(device)
        targets = targets.to(device)
        outputs = net(imgs)
        loss = loss_fn(outputs,targets)

        #优化器调优
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_step +=1
        if total_train_step % 100 == 0:
            end_time = time.time()
            print(f'运行时间：{end_time-start_time}')
            print(f'训练次数{total_train_step}，loss:{loss.item()}')
        writer.add_scalar('train_loss', loss.item(), total_train_step)

    #测试步骤开始
    net.eval()
    total_test_loss = 0
    total_accuracy = 0
    with torch.no_grad():
        for data in test_loader:
            imgs,targets = data
            # if torch.cuda.is_available():
            #     imgs = imgs.cuda()
            #     targets = targets.cuda()
            imgs = imgs.to(device)
            targets = targets.to(device)
            outputs = net(imgs)
            loss = loss_fn(outputs,targets)
            total_test_loss += loss.item()
            accuracy = (outputs.argmax(dim=1) == targets).sum()
            total_accuracy +=accuracy

    print(f'整体数据集上的loss:{total_test_loss}')
    print(f'整体测试集上的正确率：{total_accuracy/test_data.size}')
    writer.add_scalar('test_loss', total_test_loss, total_test_step)
    writer.add_scalar('test_accuracy',total_accuracy/test_data.size,total_test_step)

    total_test_step +=1

    #保存每轮的模型
    torch.save(net,f'net_{i}.pth')
    # torch.save(net.state_dict(),f'net_{i}.pth')
    print('模型已保存')


writer.close()
