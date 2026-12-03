import torch
from torch import nn
from torchsummary import summary

torch.manual_seed(42)
X = torch.randn(10,3)

model = nn.Sequential(
    nn.Linear(3,4),
    nn.Tanh(),

    nn.Linear(4,4),
    nn.ReLU(),

    nn.Linear(4,2),
    nn.Softmax(dim=-1)

)
# save model
torch.save(model.state_dict(),"model.pth")
# load model
model.load_state_dict(torch.load("model.pth"))

Y = model(X)

print(Y)

summary(model,input_size=(3,),batch_size=10)

##
"""
tensor([[0.5999, 0.4001],
        [0.5889, 0.4111],
        [0.5870, 0.4130],
        [0.6026, 0.3974],
        [0.5714, 0.4286],
        [0.5847, 0.4153],
        [0.6247, 0.3753],
        [0.6006, 0.3994],
        [0.5971, 0.4029],
        [0.6381, 0.3619]], grad_fn=<SoftmaxBackward0>)
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Linear-1                    [10, 4]              16
              Tanh-2                    [10, 4]               0
            Linear-3                    [10, 4]              20
              ReLU-4                    [10, 4]               0
            Linear-5                    [10, 2]              10
           Softmax-6                    [10, 2]               0
================================================================
Total params: 46
Trainable params: 46
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.00
Forward/backward pass size (MB): 0.00
Params size (MB): 0.00
Estimated Total Size (MB): 0.00
----------------------------------------------------------------

"""