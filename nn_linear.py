# import torch
import torch
import torchvision
from torch import nn
from torch.nn import Linear
from torch.utils.data import DataLoader


dataset = torchvision.datasets.CIFAR10(r'dataset2', train=False, download=True, transform=torchvision.transforms.ToTensor())

# dataloader = torch.utils.data.DataLoader(dataset, batch_size=64)
dataloader = DataLoader(dataset, batch_size=64)

class Nlinear(nn.Module):
    def __init__(self):
        super(Nlinear, self).__init__()
        self.linear1 = Linear(196608,10)

    def forward(self,x):
        x = self.linear1(x)
        return x

nlinear = Nlinear()


for data in dataloader:
    imgs,targets = data
    # print(imgs)
    # print(targets)
    print(imgs.shape)
    # print(targets.shape)
    # print()

    # output = torch.reshape(imgs,(1,1,1,-1))
    output = torch.flatten(imgs)
    print(output.shape)
    output = nlinear(output)
    print(output.shape)
    print()