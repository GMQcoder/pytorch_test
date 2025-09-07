import torch
import torchvision
from torch import nn
from torch.nn import Conv2d
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

dataset = torchvision.datasets.CIFAR10(root=r'E:\Documents\pythoncode\pythonProject1\dataset2',train=False,
                                       transform=torchvision.transforms.ToTensor(),download=True)
dataloader = DataLoader(dataset,batch_size=64)

class Net(nn.Module):
    def __init__(self):
        super(Net,self).__init__()
        self.conv1 = Conv2d(in_channels=3,out_channels=6,kernel_size=3,
                            stride=1,padding=0)

    def forward(self,x):
        x = self.conv1(x)
        return x

net = Net()
# print(net)
writer = SummaryWriter(r'logs')
step = 0

for data in dataloader:
    imgs,target = data
    output = net(imgs)
    print(output.shape)
    print(imgs.shape)
    print(target.shape)

    writer.add_images(r'input',imgs,step)
    output=torch.reshape(output,(-1,3,30,30))
    writer.add_images(r'output',output,step)
    step +=1
    print()

