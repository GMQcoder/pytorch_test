import torchvision
from torch.utils.tensorboard import SummaryWriter

dataset_transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor()
])
train_set = torchvision.datasets.CIFAR10(root=r'E:\Documents\pythoncode\pythonProject1\dataset1',train = True,transform=dataset_transform,download=True)
test_set = torchvision.datasets.CIFAR10(root=r'E:\Documents\pythoncode\pythonProject1\dataset2',train = False,transform=dataset_transform,download=True)

# print(test_set[1])
# print(test_set.classes)
#
# img,target = test_set[1]
# print(img,target,test_set.classes[target])

writer = SummaryWriter('logs')
for i in range(10):
    img,target = test_set[i]
    writer.add_image('test_set',img,i)

writer.close()