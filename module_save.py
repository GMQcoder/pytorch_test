import torch
import torchvision
from torch import nn
from torchvision.models import VGG16_Weights



vgg16_false = torchvision.models.vgg16(pretrained=False)
# 不加载预训练权重（相当于原来的pretrained=False）
# vgg16_false = torchvision.models.vgg16(weights=None)
# 使用官方推荐的枚举方式
# vgg16_false = torchvision.models.vgg16(weights=VGG16_Weights.NONE)

# 要加载预训练权重
# vgg16_true = torchvision.models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)


#模型保存方式1  模型结构+模型参数
torch.save(vgg16_false, 'vgg16_method1.pth')


#模型保存方式2    模型参数（官方推荐）
torch.save(vgg16_false.state_dict(), 'vgg16_method2.pth')


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3,64,kernel_size=3)

    def forward(self, x):
        x = self.conv1(x)
        return x

net = Net()
torch.save(net, 'net_method1.pth')