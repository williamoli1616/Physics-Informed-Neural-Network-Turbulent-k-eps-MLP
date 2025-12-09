import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR

from create_data_loader import get_dataloaders
from model import EmbeddingNet, PredictorNet
import torch.nn.init as init



# training is being done with only eta being normalized

# initialization
# def init_weights(module):
#     if isinstance(module, nn.Linear):
#         # Glorot uniform on the weight, zero bias
#         init.xavier_uniform_(module.weight)
#         if module.bias is not None:
#             init.zeros_(module.bias)


# call loaders
# loaders = get_dataloaders(splits_dir='splits',n_min=4, n_max=11,batch_size=32)


n_min, n_max = 4, 12
epochs = 1000
lr = 1e-3
batch_size = 128 # 256
shuffle_train = True # might want to change this
test_frac, val_frac= 0.06, 0.19


#Re_global = 0.0  # if you have per-sample Re, load accordingly

# load data via data loaders
print("Creating data loaders...")
loaders = get_dataloaders(
    splits_dir='splits',
    n_min=n_min, n_max=n_max,
    batch_size=batch_size,
    shuffle_train=shuffle_train
)

print("Locating device...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# instantiate models
embed_net = EmbeddingNet().to(device)
pred_net  = PredictorNet().to(device)

# apply initialization
# embed_net.apply(init_weights)
# pred_net.apply(init_weights)

optimizer = optim.Adam(
    list(embed_net.parameters()) + list(pred_net.parameters()),
    lr=lr) # optimize over both models

# SGD
# gamma 0.7
# learning rate
# optimizer = optim.SGD(
#     list(embed_net.parameters()) + list(pred_net.parameters()),
#     lr=lr,
#     momentum=0.9,
#     weight_decay=0.,
#     nesterov=True
# )

scheduler = StepLR(optimizer, step_size=50, gamma=0.7)

# mse loss
loss_fn = nn.MSELoss()

# training loop
print("Training...")
# try and run for more epochs
for epoch in range(1, epochs+1): # iterating over epochs


    embed_net.train() # instantiate embedding network
    pred_net.train() # instantiate predictor network

    running_loss = 0.0
    total_samples = 0

    for n in range(n_min, n_max+1): # iterate over number of neighbors
        for coords, vel, static, label, Re in loaders[n]['train']: # iterate through the data sets with different n


            B = coords.size(0)   #

            coords = coords.to(device) #(B, 2n)
            vel    = vel.to(device) #(B, 2n)
            static = static.to(device) #(B, 5n)
            label  = label.to(device) #(B,2)
            # Re.to(device).view(B) # flatten to dimension (B,)

            # build Q of dimension (B, n, 9)
            dx = coords[:, :n].unsqueeze(2)   # (B, n, 1)
            dz = coords[:, n:2*n].unsqueeze(2) # (B, n, 1)
            ux = vel[:, :n].unsqueeze(2)   # (B, n, 1)
            uz = vel[:, n:2*n].unsqueeze(2) # (B, n, 1)

            # scalar input
            neigh5 = static.view(B, n, 5)     # (B, n, 5)

            Q = torch.cat([dx, dz, ux, uz, neigh5], dim=2)  # (B, n, 9)

            # check for NaN entries
            if torch.isnan(Q).any() or torch.isinf(Q).any():
                print(f"NaN or Inf in Q for n={n}")
                Q = torch.clamp(Q, -1e3, +1e3) # clamp


            G = embed_net(neigh5) # get embedding matrix (B, n, 64)
            G_star = G[:, :, :4]  # (B, n, 4)

            # form projections, Galilean Invariance
            L = (1.0 / n) * torch.bmm(G.transpose(1,2), Q) # (B, 64, 9)
            L_star_tran = (1.0 / n) * torch.bmm(Q.transpose(1,2), G_star) # (B,64,4)
            D = torch.bmm(L, L_star_tran) # new invariant data set
            D_flat = D.view(B, -1) # (B, 256)

            Re = Re.to(device, dtype=D_flat.dtype).view(B, 1)

            # get prediction
            pred = pred_net(D_flat, Re)  # (B,2)
            # pred = pred_net(D_flat)


            loss = loss_fn(pred, label) # evaluate loss
            optimizer.zero_grad()
            loss.backward() # back prop through both networks
            torch.nn.utils.clip_grad_norm_(
                list(embed_net.parameters()) + list(pred_net.parameters()),
                max_norm=1.0, norm_type=2)
            optimizer.step() # update parameters
            scheduler.step() # add learning rate scheduler

            running_loss  += loss.item() * B
            total_samples += B

    train_mse = running_loss / total_samples
    print(f"Epoch {epoch}/{epochs}  Train MSE: {train_mse:.10f}")

    if epoch % 20 == 0:
        torch.save({
        'embed_state_dict': embed_net.state_dict(),
        'pred_state_dict': pred_net.state_dict(),
        'n_min': n_min,
        'n_max': n_max,
        }, f'{epoch}net_checkpoint.pt')

    # --- Validation ---

    embed_net.eval()
    pred_net.eval()
    val_loss = 0.0
    val_count = 0

    with torch.no_grad():
        for n in range(n_min, n_max+1):
            for coords, vel, static, label, Re in loaders[n]['val']:

                B = coords.size(0)
                coords = coords.to(device)
                vel    = vel.to(device)
                static = static.to(device)
                label  = label.to(device)



                dx = coords[:, :n].unsqueeze(2)
                dz = coords[:, n:].unsqueeze(2)
                ux = vel[:, :n].unsqueeze(2)
                uz = vel[:, n:].unsqueeze(2)
                neigh5 = static.view(B, n, 5)
                Q = torch.cat([dx, dz, ux, uz, neigh5], dim=2)

                if torch.isnan(Q).any() or torch.isinf(Q).any():
                    print(f"NaN or Inf in Q for n={n}")
                    Q = torch.clamp(Q, -1e3, +1e3)  # clamp

                G = embed_net(neigh5)
                G_star = G[:, :, :4]

                L = (1.0 / n) * torch.bmm(G.transpose(1, 2), Q)  # (B, 64, 9)
                L_star_tran = (1.0 / n) * torch.bmm(Q.transpose(1, 2), G_star)  # (B,64,4)
                D = torch.bmm(L, L_star_tran)  # new invariant data set
                D_flat = D.view(B, -1)  # (B, 256)

                Re = Re.to(device, dtype=D_flat.dtype).view(B, 1)

                pred = pred_net(D_flat, Re)
                # pred = pred_net(D_flat)

                loss = loss_fn(pred, label)
                val_loss += loss.item() * B
                val_count += B

    print(f"Validation loss (MSE): {(val_loss/val_count):.8f}\n")

# save the model
torch.save({
    'embed_state_dict' : embed_net.state_dict(),
    'pred_state_dict'  : pred_net.state_dict(),
    'n_min'            : n_min,
    'n_max'            : n_max,
}, 'net_checkpoint.pt')