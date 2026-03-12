%%writefile gdsp_module.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy


class Hook():

    def __init__(self, module):
        self.hook = module.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        flops = 1
        for s in module.weight.size():
            flops *= s
        flops *= output.size(2) * output.size(3)

        input_size = 1
        for i in input[0].size():
            input_size *= i

        module.flops = flops
        module.input_size = input_size/(16*32*32)

    def close(self):
        self.hook.remove()


class GDSPWrapper(nn.Module):

    def __init__(self,
                 model,
                 optimizer,
                 criterion,
                 reg,
                 total_steps,
                 n_groups=4,
                 temp=0.5,
                 ortho_lambda=1e-2,
                 group_lr=1e-3):

        super(GDSPWrapper, self).__init__()

        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion

        self.layers = []
        self.centroids = []
        self.n_groups = n_groups
        self.temp = temp
        self.reg = reg
        self.ortho_lambda = ortho_lambda
        self.total_steps = total_steps
        self.steps = 0

        exclude = ['downsample']
        conv_index = 0

        for name, layer in model.named_modules():

            if isinstance(layer, nn.Conv2d) and all(e not in name for e in exclude):

                if conv_index == 0:
                    conv_index += 1
                    continue

                cout = layer.weight.size(0)
                dim = layer.weight.size(1) * layer.weight.size(2) * layer.weight.size(3)

                centroid = nn.Parameter(torch.randn(n_groups, dim, device=layer.weight.device))

                layer.register_parameter("centroids", centroid)

                self.centroids.append(centroid)
                self.layers.append(layer)

                conv_index += 1

        self.group_optimizer = torch.optim.Adam(self.centroids, lr=group_lr)

        hook = []
        for layer in self.layers:
            hook.append(Hook(layer))

        self.model.eval()
        with torch.no_grad():
            self.model(torch.randn(1,3,32,32).cuda())
        self.model.train()

        for h in hook:
            h.close()

    def normalize_filters(self, layer):

        w = layer.weight
        w = w.view(w.size(0), -1)
        return F.normalize(w, dim=1)

    def normalize_centroids(self, c):
        return F.normalize(c, dim=1)

    def compute_logits(self, layer):

        w = self.normalize_filters(layer)
        c = self.normalize_centroids(layer.centroids)

        logits = torch.matmul(w, c.t())/self.temp

        return logits

    def set_arch(self, layer):

        logits = self.compute_logits(layer)

        prob = F.gumbel_softmax(logits, dim=1)

        layer.prob = prob.t()

    def ortho_loss(self):

        loss = 0

        for centroid in self.centroids:

            c = F.normalize(centroid, dim=1)

            sim = torch.matmul(c, c.t())

            I = torch.eye(sim.size(0), device=sim.device)

            loss += ((sim-I)**2).sum()

        return loss

    def calc_penalty(self, layer):

        layer.penalty = torch.zeros_like(layer.weight)

        for p in layer.prob:

            group_weights = p.view(-1,1,1,1)*layer.weight

            lasso = (group_weights**2).sum(dim=(3,2,0),keepdim=True)**0.5

            normalized = group_weights/(1e-8+lasso)

            dlasso = p.view(-1,1,1,1)*normalized

            layer.penalty.add_(dlasso)

    def do_penalty(self, layer):

      pass
    def initialize(self):

        for layer in self.layers:
            self.set_arch(layer)

    def after_step(self, x, y):

        for layer in self.layers:
            self.calc_penalty(layer)

        ortho = self.ortho_loss()

        self.optimizer.zero_grad()
        self.group_optimizer.zero_grad()

        out = self.model(x)

        loss = self.criterion(out, y) + self.ortho_lambda*ortho

        loss.backward()

        self.optimizer.step()
        self.group_optimizer.step()

        for layer in self.layers:
            self.do_penalty(layer)

        self.steps += 1

    def stats(self):

        std = [c.std().item() for c in self.centroids]
        return sum(std)/len(std)

    def forward(self, x):
        return self.model(x)