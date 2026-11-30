import torch
from torch import nn
from torchsummary import summary

class MyModule(nn.Module):
    def __init__(self):
        super().__init__() 
        # define 3 layers
        self.linear1 = nn.Linear(3,4)
        self.linear2 = nn.Linear(4,4)
        self.out = nn.Linear(4,2)
        pass

    def forward(self,x):
        # layer 1
        x = self.linear1(x)
        x = torch.tanh(x)

        # layer 2
        x = self.linear2(x)
        x = torch.relu(x)

        # layer 3
        x = self.out(x)
        y = torch.softmax(x,dim=-1)

        return y


if __name__ == '__main__':
    torch.manual_seed(42)
    x = torch.randn(10,3)

    model = MyModule()

    y = model(x)

    print(y)

    print(model.linear1.weight)
    print(model.linear1.bias)
    print("------------------------")
    #
    for name, para in model.named_parameters():
        print(name)
        print(para)
        print("************")

    #
    dict = model.state_dict()
    print(dict)

    # check model structure
    summary(model,input_size=(10,3))



    # output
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
Parameter containing:
tensor([[ 0.3333,  0.1033,  0.2932],
        [-0.3519, -0.5715, -0.2231],
        [-0.4428,  0.4737,  0.1663],
        [ 0.2391,  0.1826, -0.0100]], requires_grad=True)
Parameter containing:
tensor([ 0.4518, -0.4102,  0.0364, -0.3941], requires_grad=True)   
------------------------
linear1.weight
Parameter containing:
tensor([[ 0.3333,  0.1033,  0.2932],
        [-0.3519, -0.5715, -0.2231],
        [-0.4428,  0.4737,  0.1663],
        [ 0.2391,  0.1826, -0.0100]], requires_grad=True)
************
linear1.bias
Parameter containing:
tensor([ 0.4518, -0.4102,  0.0364, -0.3941], requires_grad=True)
************
linear2.weight
Parameter containing:
tensor([[ 0.1542, -0.1722,  0.1532, -0.1042],
        [ 0.4147, -0.2964, -0.2982, -0.2982],
        [ 0.4497,  0.1666,  0.4811, -0.4126],
        [-0.4959, -0.3912, -0.3363,  0.2025]], requires_grad=True)
************
linear2.bias
Parameter containing:
tensor([ 0.1790,  0.4155, -0.2582, -0.3409], requires_grad=True)
************
out.weight
Parameter containing:
tensor([[ 0.2653, -0.2021,  0.3035, -0.1187],
        [ 0.2860, -0.3885, -0.2523,  0.1524]], requires_grad=True)
************
out.bias
Parameter containing:
tensor([ 0.1057, -0.1275], requires_grad=True)
************    
OrderedDict({'linear1.weight': tensor([[ 0.3333,  0.1033,  0.2932],
        [-0.3519, -0.5715, -0.2231],
        [-0.4428,  0.4737,  0.1663],
        [ 0.2391,  0.1826, -0.0100]]), 'linear1.bias': tensor([ 0.4518, -0.4102,  0.0364, -0.3941]), 'linear2.weight': tensor([[ 0.1542, -0.1722,  0.1532, -0.1042],
        [ 0.4147, -0.2964, -0.2982, -0.2982],
        [ 0.4497,  0.1666,  0.4811, -0.4126],
        [-0.4959, -0.3912, -0.3363,  0.2025]]), 'linear2.bias': tensor([ 0.1790,  0.4155, -0.2582, -0.3409]), 'out.weight': tensor([[ 0.2653, -0.2021,  0.3035, -0.1187],
        [ 0.2860, -0.3885, -0.2523,  0.1524]]), 'out.bias': tensor([ 0.1057, -0.1275])})
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Linear-1                [-1, 10, 4]              16
            Linear-2                [-1, 10, 4]              20
            Linear-3                [-1, 10, 2]              10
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