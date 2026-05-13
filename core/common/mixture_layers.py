from copy import deepcopy

import torch
import torch.nn as nn


n_models_global = 5


class InputLayer(nn.Module):
    """
    Convert a regular input tensor into the parallel form consumed by
    ParallelLayer: [n_models, n_samples, dim].
    """

    def __init__(self, n_models):
        super().__init__()
        self.n_models = n_models
        global n_models_global
        n_models_global = self.n_models

    def forward(self, x):
        x_parallel = torch.unsqueeze(x, 0)
        x_parallel_next = torch.unsqueeze(x, 0)
        for _ in range(1, self.n_models):
            x_parallel = torch.cat((x_parallel, x_parallel_next), dim=0)
        return x_parallel


class ParallelLayer(nn.Module):
    """
    Clone a unit model into n parallel branches and apply each branch to the
    corresponding slice of an InputLayer output.
    """

    def __init__(self, unit_model):
        super().__init__()
        self.n_models = n_models_global
        self.model_layers = []
        for _ in range(self.n_models):
            for layer in unit_model:
                try:
                    layer.reset_parameters()
                except AttributeError:
                    pass
            self.model_layers.append(deepcopy(unit_model))
        self.model_layers = nn.ModuleList(self.model_layers)

    def forward(self, x):
        parallel_output = torch.unsqueeze(self.model_layers[0](x[0]), 0)
        for i in range(1, self.n_models):
            next_layer = torch.unsqueeze(self.model_layers[i](x[i]), 0)
            parallel_output = torch.cat((parallel_output, next_layer), dim=0)
        return parallel_output


class OrthogonalLayer1D(nn.Module):
    """
    Orthogonalize the outputs of parallel branches with Gram-Schmidt.
    Input and output shape: [n_models, n_samples, dim].
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        x1 = torch.transpose(x, 0, 1)
        basis = torch.unsqueeze(
            x1[:, 0, :] / torch.unsqueeze(torch.linalg.norm(x1[:, 0, :], dim=1), 1),
            1,
        )

        for i in range(1, x1.shape[1]):
            v = torch.unsqueeze(x1[:, i, :], 1)
            w = v - torch.matmul(torch.matmul(v, torch.transpose(basis, 2, 1)), basis)
            wnorm = w / torch.unsqueeze(torch.linalg.norm(w, dim=2), 2)
            basis = torch.cat([basis, wnorm], dim=1)

        return torch.transpose(basis, 0, 1)
