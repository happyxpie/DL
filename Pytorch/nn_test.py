import torch
from torch import nn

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
    """