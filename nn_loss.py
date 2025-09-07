import torch
from torch import nn
from torch.nn import L1Loss, MSELoss

input = torch.tensor([1,2,3],dtype=torch.float32)
target = torch.tensor([1,2,5],dtype=torch.float32)
print(input.type)
print(input.shape)
print(input.ndim)

inputs = torch.reshape(input,(1,1,1,3))
targets = torch.reshape(target,(1,1,1,3))
print(inputs.type)
print(inputs.shape)  # 输出: torch.Size([1, 1, 1, 3])
print(inputs.ndim)   # 输出: 4（直接查看维度数量）

# nn.l1loss()
loss_l1_1 = L1Loss()     #默认reduction='mean'
result_l1_1 = loss_l1_1(inputs,targets)

loss_l1_2 = L1Loss(reduction='sum')
result_l1_2 = loss_l1_2(inputs,targets)

# nn.mseloss()
loss_mse_1 = MSELoss()
result_mse_1 = loss_mse_1(inputs,targets)

loss_mse_2 = MSELoss(reduction='sum')
result_mse_2 = loss_mse_2(inputs,targets)

print(result_l1_1)
print(result_l1_2)
print(result_mse_1)
print(result_mse_2)


# nn.CrossEntropyLoss()
x = torch.tensor([0.1,0.2,0.3])
y = torch.tensor([1])
x = torch.reshape(x,[1,3])
loss_cross = nn.CrossEntropyLoss()
result_cross = loss_cross(x,y)
print(result_cross)