import os
import torch
import torch.nn as nn


import torch
import torch.nn as nn

# class EmbeddingNet(nn.Module):
#     def __init__(self, hidden_size=32, embed_size=64):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(5, hidden_size),
#             nn.ReLU(inplace=True),
#             nn.Linear(hidden_size, embed_size),
#             nn.ReLU(inplace=True),
#         )
#
#     def forward(self, x):
#         # x: (B, n, 5)
#         B, n, _ = x.shape
#         x = x.view(B * n, 5)
#         g = self.net(x)
#         return g.view(B, n, -1)  # (B, n, embed_size)
#
#
# class PredictorNet(nn.Module):
#     def __init__(self, embed_size=64, h1=128, h2=64, h3=16):
#         super().__init__()
#         # now only embed_size*4 goes in (no +1 for Re)
#         self.net = nn.Sequential(
#             nn.Linear(embed_size * 4, h1),
#             nn.ReLU(inplace=True),
#             nn.Linear(h1, h2),
#             nn.ReLU(inplace=True),
#             nn.Linear(h2, h3),
#             nn.ReLU(inplace=True),
#         )
#         self.out = nn.Linear(h3, 2)  # outputs k and epsilon
#
#     def forward(self, D_flat):
#         # D_flat: (B, embed_size*4)
#         h = self.net(D_flat)
#         return self.out(h)  # (B,2)



# class EmbeddingNet(nn.Module):
#     def __init__(self, hidden_size=32, embed_size=64):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(5, hidden_size),
#             nn.LeakyReLU(0.01, inplace=True),
#             nn.Linear(hidden_size, embed_size),
#             nn.LeakyReLU(0.01, inplace=True),
#         )
#
#     def forward(self, x):
#         # x: (B, n, 5)
#         B, n, _ = x.shape
#         x = x.view(B * n, 5)
#         g = self.net(x)
#         return g.view(B, n, -1)  # (B, n, embed_size)
#
#
# class PredictorNet(nn.Module):
#     def __init__(self, embed_size=64, h1=128, h2=64, h3=16):
#         super().__init__()
#         # D_flat is embed_size*4, plus one scalar Re
#         self.net = nn.Sequential(
#             nn.Linear(embed_size * 4 + 1, h1),
#             nn.LeakyReLU(0.01, inplace=True),
#             nn.Linear(h1, h2),
#             nn.LeakyReLU(0.01, inplace=True),
#             nn.Linear(h2, h3),
#             nn.LeakyReLU(0.01, inplace=True), # try leaky ReLU
#         )
#         self.out = nn.Linear(h3, 2)  # k, epsilon
#
#     def forward(self, D_flat, Re):
#         # D_flat: (B, embed*4)
#         # Re: scalar or (B,)
#         B = D_flat.size(0)
#         if isinstance(Re, torch.Tensor):
#             r = Re.view(B, 1)
#         else:
#             r = torch.full((B, 1), float(Re), device=D_flat.device)
#         h = torch.cat([D_flat, r], dim=1)
#         h = self.net(h)
#         return self.out(h)  # (B,2)



import torch
import torch.nn as nn

# embedding network hidden sizes  [64, 128, 64]
# predicting network hidden sizes [265, 128, 64, 32, 16, 8]

class EmbeddingNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Hidden sizes: [64, 128, 64], input_dim=5, output embed_size=64
        self.net = nn.Sequential(
            nn.Linear(5, 64),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(64, 128),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        # x: (B, n, 5)
        B, n, _ = x.shape
        x = x.view(B * n, 5)        # flatten batch and sequence
        g = self.net(x)             # (B*n, 64)
        return g.view(B, n, 64)     # (B, n, embed_size=64)


class PredictorNet(nn.Module):
    def __init__(self, embed_size=64):
        super().__init__()
        # Input dimension: embed_size*4 + 1  (Re)
        in_dim = embed_size * 4 + 1

        # Hidden sizes: [265, 128, 64, 32, 16, 8]
        self.net = nn.Sequential(
            nn.Linear(in_dim, 265),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(265, 128),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(32, 16),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(16, 8),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.out = nn.Linear(8, 2)  # final output: (k, epsilon)

    def forward(self, D_flat, Re):
        # D_flat: (B, embed_size*4)
        # Re: either a scalar or a tensor of shape (B,)
        B = D_flat.size(0)

        # Ensure Re is a (B,1) tensor
        if isinstance(Re, torch.Tensor):
            r = Re.view(B, 1)
        else:
            r = torch.full((B, 1), float(Re), device=D_flat.device)

        # Concatenate flattened embeddings with Re
        h = torch.cat([D_flat, r], dim=1)  # (B, embed_size*4 + 1)
        h = self.net(h)                    # pass through all hidden layers
        return self.out(h)                 # (B, 2) --> (k, epsilon)
