import time

import torchvision
from torch.utils.tensorboard import SummaryWriter

start_time1 = time.time()

import torch

end_time1 = time.time()
print(f'{end_time1 - start_time1}')

input = torch.tensor([[1,-0.5],
                     [-1,3]])

input = torch.reshape(input,(-1,1,2,2))

print(input)
print(input.shape)

dataset = torchvision.datasets.CIFAR10(r'dataset2',train=False,download=True,transform=torchvision.transforms.ToTensor())

dataloader = torch.utils.data.DataLoader(dataset)

class Rrelu(torch.nn.Module):
    def __init__(self):
        super(Rrelu, self).__init__()
        self.relu1 = torch.nn.ReLU()
        self.sigmoid = torch.nn.Sigmoid()


    def forward(self, input):
        output = self.sigmoid(input)
        return output

rrelu = Rrelu()

writer = SummaryWriter(r'logs')
step = 0
for data in dataloader:
    imgs,targets = data
    writer.add_images('input',imgs,step)
    output = rrelu(imgs)
    writer.add_images('output',output,step)
    step = step + 1


writer.close()

output = rrelu(input)
print(output)