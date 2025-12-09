import os, glob, json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from model import EmbeddingNet, PredictorNet

# 1) configuration
CKPT_PATH     = Path('200net_checkpoint.pt')
DATA_DIR      = 'processed_data'
SCALER_JSON   = os.path.join(DATA_DIR, 'scaler.json')
NEIGH_CSV     = 'my_data/relative_neighbors_wide_Texas_a&m.csv'
VEL_DIR       = 'my_data/Corrected relative velocities Texas a&m'
STRAIN_DIR    = 'my_data/neighbor_scaled_strainRates'
UMAG_DIR      = 'my_data/neighbor_scaled_Umag'
SAM_DIR       = 'my_data/SAM-time-Steps-Correct-Strain-Rate&U_Mag'
CENTROIDS_CSV = 'my_data/cell_centroids_Texas_a&m.csv'
OUTPUT_NPY    = 'eddy_viscosity_step0.npy'
k_step        = 1   # select your time step

assert CKPT_PATH.is_file(), f"Checkpoint not found at {CKPT_PATH}"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2) load feature‐scalers (for input normalization)
scaler = json.load(open(SCALER_JSON))
dx_mu, dx_sd = scaler['dx_mu'], scaler['dx_sd']
dz_mu, dz_sd = scaler['dz_mu'], scaler['dz_sd']
ux_mu, ux_sd = scaler['ux_mu'], scaler['ux_sd']
uz_mu, uz_sd = scaler['uz_mu'], scaler['uz_sd']
s_mu,  s_sd  = scaler['s_mu'],  scaler['s_sd']
uc_mu, uc_sd = scaler['uc_mu'], scaler['uc_sd']
eta_mu,eta_sd= scaler['eta_mu'],scaler['eta_sd']

# 3) load neighbor coords & static scalars
nbr_df = pd.read_csv(NEIGH_CSV)
if 'cell_index' in nbr_df.columns:
    nbr_df = nbr_df.sort_values('cell_index').drop(columns='cell_index')
dx_all = nbr_df[[c for c in nbr_df if c.startswith('dx_')]].to_numpy()
dz_all = nbr_df[[c for c in nbr_df if c.startswith('dz_')]].to_numpy()

def load_static(fname):
    df = pd.read_csv(os.path.join('my_data', f'{fname}.csv'))
    if 'cell_index' in df.columns:
        df = df.sort_values('cell_index').drop(columns='cell_index')
    cols = [c for c in df if c.split('_')[-1].isdigit()]
    return df[cols].fillna(0.0).to_numpy()

b_neigh     = load_static('b_neigh')
theta_neigh = load_static('theta_neigh')
eta_neigh   = load_static('eta_neigh')

# 4) load time‐k data
vel_csv    = os.path.join(VEL_DIR,  f'relative_scaled_velocity_timeStep-{k_step}.csv')
strain_csv = os.path.join(STRAIN_DIR, f'neighbor_scaled_strainRate_timeStep-{k_step}.csv')
umag_csv   = os.path.join(UMAG_DIR,   f'neighbor_scaled_Umag_timeStep-{k_step}.csv')
sam_csv    = os.path.join(SAM_DIR,    f'SAM-timeStep-{k_step}.csv')

vdf   = pd.read_csv(vel_csv).sort_values('cell_index')
sdf   = pd.read_csv(strain_csv).sort_values('cell_index')
udf   = pd.read_csv(umag_csv).sort_values('cell_index')
labdf = pd.read_csv(sam_csv).sort_values('cell_index')

Ux_all = vdf[[c for c in vdf    if c.startswith('dU_x_')]].to_numpy()
Uz_all = vdf[[c for c in vdf    if c.startswith('dU_z_')]].to_numpy()
S_all  = sdf[[c for c in sdf    if c.rstrip().split('_')[-1].isdigit()]].to_numpy()
Uc_all = udf[[c for c in udf    if c.rstrip().split('_')[-1].isdigit()]].to_numpy()
k_all  = labdf['k'].to_numpy()
e_all  = labdf['epsilon'].to_numpy()

n_cells, _ = dx_all.shape

# 5) load models
ck    = torch.load(CKPT_PATH, map_location=device)
embed = EmbeddingNet().to(device).eval()
pred  = PredictorNet().to(device).eval()
embed.load_state_dict(ck['embed_state_dict'])
pred.load_state_dict(ck['pred_state_dict'])

k_pred = np.zeros(n_cells)
e_pred = np.zeros(n_cells)

# load Reynolds scaling factors
re_df = pd.read_excel('my_data/Reynolds_ScalingFactors_file.xlsx',
                      sheet_name=0).sort_values('timeStep')

# 6) forward‐pass per cell
with torch.no_grad():
    for i in range(n_cells):
        valid = ~np.isnan(dx_all[i])
        n_i   = valid.sum()
        if n_i < 1:
            continue

        # normalize inputs
        dx = (dx_all[i, valid] - dx_mu) / dx_sd
        dz = (dz_all[i, valid] - dz_mu) / dz_sd
        ux = (Ux_all[i, :n_i]   - ux_mu) / ux_sd
        uz = (Uz_all[i, :n_i]   - uz_mu) / uz_sd
        S  = (S_all[i, :n_i]    - s_mu)  / s_sd
        Um = (Uc_all[i, :n_i]   - uc_mu) / uc_sd
        et = (eta_neigh[i, :n_i] - eta_mu) / eta_sd
        b  = b_neigh[i, :n_i]
        th = theta_neigh[i, :n_i]

        neigh5 = torch.from_numpy(
            np.stack([S, b, th, Um, et], axis=1)[None]
        ).float().to(device)
        G      = embed(neigh5)       # (1,n_i,64)
        Gs     = G[:, :, :4]         # (1,n_i,4)

        dx_t = torch.from_numpy(dx).float().unsqueeze(0).unsqueeze(2).to(device)
        dz_t = torch.from_numpy(dz).float().unsqueeze(0).unsqueeze(2).to(device)
        ux_t = torch.from_numpy(ux).float().unsqueeze(0).unsqueeze(2).to(device)
        uz_t = torch.from_numpy(uz).float().unsqueeze(0).unsqueeze(2).to(device)
        Q_t   = torch.cat([dx_t, dz_t, ux_t, uz_t, neigh5], dim=2)

        L   = (1.0 / n_i) * torch.bmm(G.transpose(1,2), Q_t)
        Lt  = (1.0 / n_i) * torch.bmm(Q_t.transpose(1,2), Gs)
        D   = torch.bmm(L, Lt).view(1, -1)  # (1,256)

        re_value = float(re_df.loc[re_df['timeStep']==k_step, 'Re'].iloc[0])
        out      = pred(D, re_value).cpu().numpy().reshape(2,)
        k_pred[i], e_pred[i] = out

# 7) linearly rescale to ground‐truth ranges
#    map [min_pred, max_pred] → [min_gt, max_gt]
k_min_pred, k_max_pred = k_pred.min(), k_pred.max()
k_min_gt,   k_max_gt   = k_all.min(),   k_all.max()
k_pred = (k_pred - k_min_pred) / (k_max_pred - k_min_pred) * (k_max_gt - k_min_gt) + k_min_gt

e_min_pred, e_max_pred = e_pred.min(), e_pred.max()
e_min_gt,   e_max_gt   = e_all.min(),   e_all.max()
e_pred = (e_pred - e_min_pred) / (e_max_pred - e_min_pred) * (e_max_gt - e_min_gt) + e_min_gt

print("Rescaled ranges:")
print(" k_pred min/max:", k_pred.min(), k_pred.max())
print(" e_pred min/max:", e_pred.min(), e_pred.max())

# 8) optional: compute & save eddy viscosity
mu_pred = 0.09 * (k_pred**2) / e_pred
np.save(OUTPUT_NPY, mu_pred)

# 9) rasterize & plot 2×2
cent = pd.read_csv(CENTROIDS_CSV)
if 'cell_index' in cent.columns:
    cent = cent.sort_values('cell_index')
x = cent['Centroid_X'].to_numpy()
y = cent['Centroid_Z'].to_numpy()

xi, yi = np.unique(x), np.unique(y)
nx, ny = xi.size, yi.size
ix = {v:i for i,v in enumerate(np.round(xi,6))}
iy = {v:i for i,v in enumerate(np.round(yi,6))}

k_gt2d = np.full((ny,nx), np.nan)
k_pr2d = np.full((ny,nx), np.nan)
e_gt2d = np.full((ny,nx), np.nan)
e_pr2d = np.full((ny,nx), np.nan)

for i,(xx,yy) in enumerate(zip(x,y)):
    j  = ix[np.round(xx,6)]
    k_ = iy[np.round(yy,6)]
    k_gt2d[k_,j] = k_all[i]
    k_pr2d[k_,j] = k_pred[i]
    e_gt2d[k_,j] = e_all[i]
    e_pr2d[k_,j] = e_pred[i]

k_gt2d = np.nan_to_num(k_gt2d, 0.0)
k_pr2d = np.nan_to_num(k_pr2d, 0.0)
e_gt2d = np.nan_to_num(e_gt2d, 0.0)
e_pr2d = np.nan_to_num(e_pr2d, 0.0)

X, Y   = np.meshgrid(xi, yi)
k_vmin, k_vmax = k_gt2d.min(), k_gt2d.max()
e_vmin, e_vmax = e_gt2d.min(), e_gt2d.max()

fig, axes = plt.subplots(2,2,figsize=(12,10), sharex=True, sharey=True)

pcm = axes[0,0].pcolormesh(X, Y, k_gt2d, cmap='viridis',
                           vmin=k_vmin, vmax=k_vmax, shading='auto')
axes[0,0].set_title(f'GT $k$ @ step {k_step}')
axes[0,0].set_ylabel('y')
fig.colorbar(pcm, ax=axes[0,0], label='$k$')

pcm = axes[0,1].pcolormesh(X, Y, k_pr2d, cmap='viridis',
                           vmin=k_vmin, vmax=k_vmax, shading='auto')
axes[0,1].set_title(f'Pred $k$ @ step {k_step}')
fig.colorbar(pcm, ax=axes[0,1], label='$k$')

pcm = axes[1,0].pcolormesh(X, Y, e_gt2d, cmap='viridis',
                           vmin=e_vmin, vmax=e_vmax, shading='auto')
axes[1,0].set_title(f'GT $\epsilon$ @ step {k_step}')
axes[1,0].set_xlabel('x'); axes[1,0].set_ylabel('y')
fig.colorbar(pcm, ax=axes[1,0], label='$\epsilon$')

pcm = axes[1,1].pcolormesh(X, Y, e_pr2d, cmap='viridis',
                           vmin=e_vmin, vmax=e_vmax, shading='auto')
axes[1,1].set_title(f'Pred $\epsilon$ @ step {k_step}')
axes[1,1].set_xlabel('x')
fig.colorbar(pcm, ax=axes[1,1], label='$\epsilon$')

plt.tight_layout()
plt.show()




# import os
# import glob
# import json
# import numpy as np
# import pandas as pd
# import torch
# import matplotlib.pyplot as plt
# from pathlib import Path
# from model import EmbeddingNet, PredictorNet
#
# # 1) configuration
# CKPT_PATH     = Path('net_checkpoint.pt')
# DATA_DIR      = 'processed_data'
# SCALER_JSON   = os.path.join(DATA_DIR, 'scaler.json')
# CENTROIDS_CSV = 'my_data/cell_centroids_Texas_a&m.csv'
# OUTPUT_NPY    = 'eddy_viscosity_step0.npy'
# k_step        = 1
# n_neighbors   = 12 # change this to more
#
# assert CKPT_PATH.is_file(), f"checkpoint not found: {CKPT_PATH}"
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#
# # 2) load scalers
# scaler = json.load(open(SCALER_JSON, 'r'))
# dx_mu, dx_sd = scaler['dx_mu'], scaler['dx_sd']
# dz_mu, dz_sd = scaler['dz_mu'], scaler['dz_sd']
# ux_mu, ux_sd = scaler['ux_mu'], scaler['ux_sd']
# uz_mu, uz_sd = scaler['uz_mu'], scaler['uz_sd']
# s_mu,  s_sd  = scaler['s_mu'],  scaler['s_sd']
# uc_mu, uc_sd = scaler['uc_mu'], scaler['uc_sd']
# eta_mu, eta_sd = scaler['eta_mu'], scaler['eta_sd']
#
# # 3) load raw numpy bundles
# coords = np.load(os.path.join(DATA_DIR, f'coords_n{n_neighbors}.npy'))
# vel    = np.load(os.path.join(DATA_DIR, f'vel_n{n_neighbors}.npy'))
# static = np.load(os.path.join(DATA_DIR, f'static_n{n_neighbors}.npy'))
# Re     = np.load(os.path.join(DATA_DIR, f'Re_n{n_neighbors}.npy'))
#
# # 4) pick out one time‐step slice
# n_steps = len(glob.glob(
#     os.path.join('my_data','Corrected relative velocities Texas a&m',
#                  'relative_scaled_velocity_timeStep-*.csv')))
# n_cells = coords.shape[0] // n_steps
# start   = k_step * n_cells
# end     = (k_step + 1) * n_cells
#
# coords_slice = coords[start:end]   # shape (B, 2n)
# vel_slice    = vel[start:end]   # shape (B, 2n)
# static_slice = static[start:end]   # shape (B, 5n)
# Re_slice     = Re[start:end]   # shape (B, 1)
#
# # 5) apply **exact** same normalization as in build_datasets.py
# #    positions
# dx = (coords_slice[:, :n_neighbors] - dx_mu) / dx_sd
# dz = (coords_slice[:, n_neighbors:2*n_neighbors] - dz_mu) / dz_sd
# coords_norm = np.hstack([dx, dz])
#
# #    velocities
# ux = (vel_slice[:, :n_neighbors] - ux_mu) / ux_sd
# uz = (vel_slice[:, n_neighbors:2*n_neighbors] - uz_mu) / uz_sd
# vel_norm = np.hstack([ux, uz])
#
# #    static: reshape → (B, n, 5), normalize channels 0,3,4
# B = coords_norm.shape[0]
# stat = static_slice.reshape(B, n_neighbors, 5)
# stat[:,:,0] = (stat[:,:,0] - s_mu)  / s_sd    # strain-rate
# stat[:,:,3] = (stat[:,:,3] - uc_mu) / uc_sd   # U_mag
# stat[:,:,4] = (stat[:,:,4] - eta_mu)/ eta_sd  # eta
# static_norm = stat.reshape(B, -1)
#
# # 6) convert to torch tensors
# coords_t = torch.from_numpy(coords_norm).float().to(device)
# vel_t    = torch.from_numpy(vel_norm).float().to(device)
# static_t = torch.from_numpy(static_norm).float().to(device)
# Re_t     = torch.from_numpy(Re_slice).float().to(device)
#
#
# ck = torch.load(CKPT_PATH, map_location=device) # load model
# embed = EmbeddingNet().to(device).eval()
# pred  = PredictorNet().to(device).eval()
# embed.load_state_dict(ck['embed_state_dict'])
# pred.load_state_dict(ck['pred_state_dict'])
#
# # 8) forward‐pass
# with torch.no_grad():
#     dx_t   = coords_t[:,:n_neighbors].unsqueeze(2)
#     dz_t   = coords_t[:,n_neighbors:2*n_neighbors].unsqueeze(2)
#     ux_t   = vel_t   [:,:n_neighbors].unsqueeze(2)
#     uz_t   = vel_t   [:,n_neighbors:2*n_neighbors].unsqueeze(2)
#     neigh5 = static_t.view(B, n_neighbors, 5)
#
#     Q      = torch.cat([dx_t, dz_t, ux_t, uz_t, neigh5], dim=2)
#     G      = embed(neigh5)
#     Gs     = G[:,:, :4]
#     L      = (1.0/n_neighbors) * torch.bmm(G.transpose(1,2), Q)
#     Lt     = (1.0/n_neighbors) * torch.bmm(Q.transpose(1,2), Gs)
#     Dflat  = torch.bmm(L, Lt).view(B, -1)
#
#     ke_pred = pred(Dflat, Re_t).cpu().numpy()  # raw k, ε
#
# k_pred, eps_pred = ke_pred[:,0], ke_pred[:,1]
#
# # 9) load centroids & compute μ
# cent = pd.read_csv(CENTROIDS_CSV)
# if 'cell_index' in cent.columns:
#     cent = cent.sort_values('cell_index')
# x = cent['Centroid_X'].to_numpy()
# y = cent['Centroid_Z'].to_numpy()
#
# mu_pred = 0.09 * (k_pred**2) / eps_pred
# np.save(OUTPUT_NPY, mu_pred)
#
# # 10) build μ_gt from CFD
# label_dir = os.path.join('my_data','SAM-time-Steps-Correct-Strain-Rate&U_Mag')
# lab_files = sorted(glob.glob(os.path.join(label_dir,'SAM-timeStep-*.csv')))
# lab_df    = pd.read_csv(lab_files[k_step]).sort_values('cell_index')
# k_true    = lab_df['k'].to_numpy()
# eps_true  = lab_df['epsilon'].to_numpy()
# mu_gt     = 0.09 * (k_true**2) / eps_true
#
# # 11) rasterize & plot with Matplotlib
# xi, yi = np.unique(x), np.unique(y)
# nx, ny = xi.size, yi.size
# mu_gt2d = np.full((ny,nx), np.nan)
# mu_pr2d = np.full((ny,nx), np.nan)
# ix = {v:i for i,v in enumerate(np.round(xi,6))}
# iy = {v:i for i,v in enumerate(np.round(yi,6))}
# for i,(xx,yy) in enumerate(zip(x,y)):
#     j = ix[np.round(xx,6)]; k = iy[np.round(yy,6)]
#     mu_gt2d[k,j] = mu_gt[i]
#     mu_pr2d[k,j] = mu_pred[i]
#
# mu_gt2d = np.nan_to_num(mu_gt2d,0.0)
# mu_pr2d = np.nan_to_num(mu_pr2d,0.0)
#
# X,Y = np.meshgrid(xi,yi)
# vmin,vmax = mu_gt2d.min(), mu_gt2d.max()
#
# fig,(ax0,ax1)=plt.subplots(1,2,figsize=(12,4),sharex=True,sharey=True)
# pcm0 = ax0.pcolormesh(X,Y,mu_gt2d, cmap='viridis', vmin=vmin, vmax=vmax, shading='auto')
# ax0.set_title('Ground truth'); ax0.set_xlabel('x'); ax0.set_ylabel('y')
# fig.colorbar(pcm0, ax=ax0, label=r'$\nu_t$')
#
# pcm1 = ax1.pcolormesh(X,Y,mu_pr2d,cmap='viridis',vmin=vmin,vmax=vmax, shading='auto')
# ax1.set_title('Prediction'); ax1.set_xlabel('x')
# fig.colorbar(pcm1, ax=ax1, label=r'$\nu_t$')
#
# plt.tight_layout()
# plt.show()







# import torch, numpy as np
# import pyvista as pv
# import os, glob, numpy as np, pandas as pd
# from pathlib import Path
# import torch, matplotlib.pyplot as plt, matplotlib.tri as mtri
# import matplotlib
# # matplotlib.use('Qt5Agg')
# from model import EmbeddingNet, PredictorNet
#
# CKPT_PATH = Path('net_checkpoint.pt')
# assert CKPT_PATH.is_file(), f"✗ checkpoint not found: {CKPT_PATH.resolve()}"
#
# # check for device
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#
# k = 0   # define time step
# n = 5  # select number of neighbors
# CFD_MUT  = None           # e.g. 'my_data/mut_timeStep-0.csv'  or leave None
# data_dir = 'processed_data'
# centroid_dir = 'my_data/cell_centroids_Texas_a&m.csv'
# output_dir = f'eddy_viscosity_step{k}.npy'
#
# # get Q
# coords = np.load(os.path.join(data_dir, f'coords_n{n}.npy'))
# vel    = np.load(os.path.join(data_dir, f'vel_n{n}.npy'))
# static = np.load(os.path.join(data_dir, f'static_n{n}.npy'))
# Re     = np.load(os.path.join(data_dir, f'Re_n{n}.npy'))
#
# # each .npy contains   n_steps  ×  n_cells   rows
# n_steps = len(glob.glob(os.path.join(
#     'my_data','Corrected relative velocities Texas a&m',
#     'relative_scaled_velocity_timeStep-*.csv')))
# n_cells = coords.shape[0] // n_steps
#
# start = k * n_cells
# end   = (k + 1) * n_cells     # exclusive
#
# coords_step = torch.from_numpy(coords[start:end]).float().to(device)   # (B,2n)
# vel_step    = torch.from_numpy(vel[start:end]).float().to(device)      # (B,2n)
# static_step = torch.from_numpy(static[start:end]).float().to(device)   # (B,5n)
# Re_step     = torch.from_numpy(Re[start:end]).float().to(device)       # (B,1)
# B = coords_step.size(0) # get all of the cells essentially
#
# ckpt_dict = torch.load(CKPT_PATH, map_location=device)
# embed = EmbeddingNet().to(device).eval() # move model to device
# pred  = PredictorNet().to(device).eval() # move model to device
# embed.load_state_dict(ckpt_dict['embed_state_dict'])
# pred.load_state_dict(ckpt_dict['pred_state_dict'])
#
# # forward pass
# with torch.no_grad():
#     dx = coords_step[:, :n].unsqueeze(2);   dz = coords_step[:, n:2*n].unsqueeze(2)
#     ux = vel_step   [:, :n].unsqueeze(2);   uz = vel_step   [:, n:2*n].unsqueeze(2)
#     neigh5 = static_step.view(B, n, 5)
#     Q = torch.cat([dx, dz, ux, uz, neigh5], dim=2) # (B,n,9)
#     G = embed(neigh5)  # (B,n,64)
#     G_star  = G[:, :, :4]
#     L      = (1./n) * torch.bmm(G.transpose(1,2), Q)
#     L_starT = (1./n) * torch.bmm(Q.transpose(1,2), G_star)
#     Dflat  = torch.bmm(L, L_starT).view(B, -1)  # (B,256)
#
#     # inject Reynolds and predict
#     #ke_pred = pred(Dflat, Re_step).cpu().numpy()
#     ke_pred = pred(Dflat).cpu().numpy()
#
# # undo the log-transform to recover real k and ε
# k_log, eps_log = ke_pred[:,0], ke_pred[:,1]
# k_pred = np.exp(k_log)
# eps_pred = np.exp(eps_log)
#
# # get centroids
# centroids_csv = 'my_data/cell_centroids_Texas_a&m.csv'
# cent = pd.read_csv(centroids_csv)
# if 'cell_index' in cent.columns:
#     cent = cent.sort_values('cell_index')
#
# x = cent['Centroid_X'].to_numpy(float)
# y = cent['Centroid_Z'].to_numpy(float)
#
# # eddy viscosity
# mu_predicted = 0.09 * (k_pred**2) / eps_pred          # (15 532,)
# np.save(output_dir, mu_predicted)
#
# label_dir = os.path.join('my_data', 'SAM-time-Steps-Correct-Strain-Rate&U_Mag')
# lab_files = sorted(glob.glob(os.path.join(label_dir, 'SAM-timeStep-*.csv')))
#
# k_true = eps_true = None
# if k < len(lab_files):
#     lab_df = pd.read_csv(lab_files[k]).sort_values('cell_index')
#     k_true   = lab_df['k'].to_numpy()
#     eps_true = lab_df['epsilon'].to_numpy()
#
# # ground truth mu
# mu_gt = 0.09 * (k_true**2 / eps_true)
#
# # build 2D grid with Matplotlib
# xi = np.unique(x)      # should be length 353
# yi = np.unique(y)      # should be length  44
# nx, ny = xi.size, yi.size
#
# mu_gt2d   = np.full((ny, nx), np.nan, dtype=float)
# mu_pre2d  = np.full((ny, nx), np.nan, dtype=float)
#
# xi_round = np.round(xi, 6)
# yi_round = np.round(yi, 6)
# ix_map = {val:i for i,val in enumerate(xi_round)}
# iy_map = {val:i for i,val in enumerate(yi_round)}
#
# x_r = np.round(x,6)
# y_r = np.round(y,6)
# for i in range(x.size):
#     j = ix_map[x_r[i]]
#     k = iy_map[y_r[i]]
#     mu_gt2d[k, j]  = mu_gt[i]
#     mu_pre2d[k, j] = mu_predicted[i]
#
# mu_gt2d  = np.nan_to_num(mu_gt2d,  nan=0.0)
# mu_pre2d = np.nan_to_num(mu_pre2d, nan=0.0)
#
# X, Y = np.meshgrid(xi, yi)
# vmin, vmax = mu_gt2d.min(), mu_gt2d.max()
#
# fig, (ax0, ax1) = plt.subplots(1,2, figsize=(12,4), sharex=True, sharey=True)
# pcm0 = ax0.pcolormesh(X, Y, mu_gt2d, cmap='viridis', vmin=vmin, vmax=vmax, shading='auto')
# ax0.set_title('Ground truth')
# ax0.set_xlabel('x')
# ax0.set_ylabel('y')
# fig.colorbar(pcm0, ax=ax0, label=r'$\nu_t$')
#
# pcm1 = ax1.pcolormesh(X, Y, mu_pre2d, cmap='viridis', vmin=vmin, vmax=vmax, shading='auto')
# ax1.set_title('Prediction')
# ax1.set_xlabel('x')
# fig.colorbar(pcm1, ax=ax1, label=r'$\nu_t$')
#
# plt.tight_layout()
# plt.show()










