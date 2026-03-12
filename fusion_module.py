%%writefile fusion_module.py
import torch
import torch.nn.functional as F


def cosine_similarity_matrix(w):

    w = w.view(w.size(0), -1)
    w = F.normalize(w, dim=1)

    return torch.matmul(w, w.t())


def merge_filters(model, threshold=0.95):

    conv_layers = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]

    for l in range(len(conv_layers)-1):

        W = conv_layers[l].weight.data
        W_next = conv_layers[l+1].weight.data

        sim = cosine_similarity_matrix(W)

        used = set()

        for i in range(sim.size(0)):

            if i in used:
                continue

            for j in range(i+1, sim.size(0)):

                if sim[i, j] > threshold:

                    wi = W[i].view(-1)
                    wj = W[j].view(-1)

                    beta = wj.norm() / wi.norm()

                    W_next[:, i] += beta * W_next[:, j]

                    W[j].zero_()

                    used.add(j)

    return model