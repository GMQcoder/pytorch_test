import torch
from PIL import Image
import torchvision
from torch import nn

image_path = r'.png'
img = Image.open(image_path)
print(img)

img = img.convert('RGB')
transform = torchvision.transforms.Compose([torchvision.transforms.Compose((32,32)),
                                            torchvision.transforms.ToTensor()])

img = transform(img)
print(img.shape)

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

model = torch.load(r'model.pth',map_location=torch.device(r'cpu'))
print(model)
img = torch.reshape(img,(1,3,32,32))

model.eval()
with torch.no_grad():
    output = model(img)
print(output)

print(output.argmax(dim=1))

