import torch
import time

import torchvision
from torch import nn
from torch.nn import MaxPool2d
from torch.utils.tensorboard import SummaryWriter

start_time = time.time()

dataset = torchvision.datasets.CIFAR10(r'dataset2',train=False,download=True,
                                       transform=torchvision.transforms.ToTensor())

dataloader = torch.utils.data.DataLoader(dataset,batch_size=64)


# input = torch.tensor([[1, 2,0,3,1],
#                       [0,3,2,3,1],
#                       [1,2,1,0,0],
#                       [5,2,3,1,1],
#                       [2,1,0,1,1]],dtype=torch.float32)
#
# input = torch.reshape(input,(-1,1,5,5))
# print(input.shape)

class Mpool(nn.Module):
    def __init__(self):
        super(Mpool, self).__init__()
        # self.maxpool1 = MaxPool2d(kernel_size=3,ceil_mode=True)
        self.maxpool1 = MaxPool2d(kernel_size=3, ceil_mode=False)

    def forward(self, x):
        output = self.maxpool1(x)
        return output

mpool = Mpool()
# output = mpool(input)
# print(output)

writer = SummaryWriter('logs')
step = 0
for data in dataloader:
    imgs,targets = data
    writer.add_images(r'inuput',imgs,step)
    output = mpool(imgs)
    writer.add_images(r'output',output,step)
    step +=1

writer.close()





end_time = time.time()
print(f'代码运行时间：{end_time - start_time}秒')
