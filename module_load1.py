import torch
import torchvision
from module_save import *


# 加载模型方式1
# module_1 = torch.load(r'vgg16_method1.pth')
# print(module_1)

# module_2 = torch.load(r'vgg16_method2.pth')
# print(module_2)

# #加载模型方式2
# vgg16_false = torchvision.models.vgg16(pretrained=False)
# vgg16_false.load_state_dict(torch.load(r'vgg16_method2.pth'))
# print(vgg16_false)

module3 = torch.load(r'net_method1.pth')
print(module3)