import torch
import torchvision
from torch import nn
from torch.nn import Conv2d, MaxPool2d, Flatten, Linear


dataset = torchvision.datasets.CIFAR10(r"dataset2", train=False, download=True, transform=torchvision.transforms.ToTensor())

dataloader = torch.utils.data.DataLoader(dataset, batch_size=1)

class Nseq(nn.Module):
    def __init__(self):
        super(Nseq, self).__init__()
        # self.conv1 = Conv2d(3,32,5,padding=2)
        # self.maxpool1 = nn.MaxPool2d(2)
        # self.conv2 = Conv2d(32,32,5,padding=2)
        # self.maxpool2 = nn.MaxPool2d(2)
        # self.conv3 = Conv2d(32,64,5,padding=2)
        # self.maxpool3 = nn.MaxPool2d(2)
        # self.flatten = nn.Flatten()
        # self.linear1 = nn.Linear(1024,64)
        # self.linear2 = nn.Linear(64,10)
        self.model = nn.Sequential(
            Conv2d(3,32,5,padding=2),
            MaxPool2d(2),
            Conv2d(32,32,5,padding=2),
            MaxPool2d(2),
            Conv2d(32,64,5,padding=2),
            MaxPool2d(2),
            Flatten(),
            Linear(1024,64),
            Linear(64,10)
        )




    def forward(self,x):
        # x = self.conv1(x)
        # x = self.maxpool1(x)
        # x = self.conv2(x)
        # x = self.maxpool2(x)
        # x = self.conv3(x)
        # x = self.maxpool3(x)
        # x = self.flatten(x)
        # x = self.linear1(x)
        # x = self.linear2(x)
        x = self.model(x)
        return x


loss_cross = nn.CrossEntropyLoss()
nseq = Nseq()

optim = torch.optim.SGD(nseq.parameters(), lr=0.01 )
for epoch in range(20):
    run_loss = 0.0
    for data in dataloader:
        imgs,targets = data
        outputs=nseq(imgs)
        # print(outputs)
        # print(targets)
        result_loss = loss_cross(outputs,targets)
        optim.zero_grad()
        result_loss.backward()
        optim.step()
        # print(result_loss)
        run_loss +=result_loss
print(run_loss)


