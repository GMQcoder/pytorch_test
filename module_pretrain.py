# 利用现有的网络改变其结构
import torch
import torchvision
from torch import nn

vgg16_false = torchvision.models.vgg16(pretrained=False)

print(vgg16_false)

train_data = torchvision.datasets.CIFAR10(r'dataset2', train=True, download=True, transform=torchvision.transforms.ToTensor())
train_loader = torch.utils.data.DataLoader(train_data, batch_size=64)

#添加
vgg16_false.classifier.add_module(r'add_linear',nn.Linear(1000,10))

#修改
vgg16_false.classifier[6] = torch.nn.Linear(4096,10)
print(vgg16_false)
