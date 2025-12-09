import os
import glob
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

def get_dataloaders(
    splits_dir: str = 'splits',
    n_min: int = 4,
    n_max: int = 11,
    batch_size: int = 64,
    num_workers: int = 0,
    shuffle_train: bool = True
):
    """
    Return a dict of DataLoaders for neighbor-counts n in [n_min..n_max].

    loaders[n] = {
      'train': DataLoader for train_{coords,vel,static,labels,Re}_n{n}.npy,
      'val':   DataLoader for val_...,
      'test':  DataLoader for test_...
    }

    Each batch yields (coords, vel, static, label, Re) as torch.FloatTensors.
    """
    loaders = {}
    for n in range(n_min, n_max + 1):
        loaders[n] = {}
        for split in ('train', 'val', 'test'):
            # assemble file names
            # base = os.path.join(splits_dir, f"{split}")
            base = 'splits'
            coords_f = os.path.join(base, f"{split}_coords_n{n}.npy")
            vel_f    = os.path.join(base, f"{split}_vel_n{n}.npy")
            static_f = os.path.join(base, f"{split}_static_n{n}.npy")
            label_f  = os.path.join(base, f"{split}_labels_n{n}.npy")
            Re_f     = os.path.join(base, f"{split}_Re_n{n}.npy")

            # load raw numpy arrays
            coords_np = np.load(coords_f)
            vel_np    = np.load(vel_f)
            static_np = np.load(static_f)
            label_np  = np.load(label_f)
            Re_np     = np.load(Re_f)

            # convert to torch tensors (no further normalization)
            coords_t = torch.from_numpy(coords_np).float()
            vel_t    = torch.from_numpy(vel_np).float()
            static_t = torch.from_numpy(static_np).float()
            label_t  = torch.from_numpy(label_np).float()
            Re_t     = torch.from_numpy(Re_np).float()

            ds = TensorDataset(coords_t, vel_t, static_t, label_t, Re_t)
            loader = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=(split == 'train' and shuffle_train),
                num_workers=num_workers
            )
            loaders[n][split] = loader

    return loaders



# def get_dataloaders(
#     splits_dir: str = 'splits',
#     n_min: int = 4,
#     n_max: int = 11,
#     batch_size: int = 64,
#     num_workers: int = 0,
#     shuffle_train: bool = True
# ):
#     """
#     Return a dict of DataLoaders for neighbor-counts n in [n_min..n_max].
#
#     loaders[n] = {
#       'train': DataLoader for train_{coords,vel,static,labels}_n{n}.npy,
#       'val':   DataLoader for val_...,
#       'test':  DataLoader for test_...
#     }
#
#     Each batch yields (coords, vel, static, labels) as torch.FloatTensors.
#     """
#     loaders = {}
#     for n in range(n_min, n_max + 1):
#
#         sc = np.load(f"{splits_dir}/scaler_n{n}.npz")
#         c_mu, c_sd = sc['coords_mu'], sc['coords_sd']
#         v_mu, v_sd = sc['vel_mu'], sc['vel_sd']
#         s_mu, s_sd = sc['static_mu'], sc['static_sd']
#         label_mu, label_sd = sc['labels_mu'], sc['labels_sd']
#
#
#         loaders[n] = {}
#         for split in ('train', 'val', 'test'):
#             # file patterns
#             coords_f = os.path.join(splits_dir, f"{split}_coords_n{n}.npy")
#             vel_f    = os.path.join(splits_dir, f"{split}_vel_n{n}.npy")
#             static_f = os.path.join(splits_dir, f"{split}_static_n{n}.npy")
#             label_f  = os.path.join(splits_dir, f"{split}_labels_n{n}.npy")
#             Re = os.path.join(splits_dir, f"{split}_Re_n{n}.npy")
#
#             # load numpy
#             coords_np = np.load(coords_f)
#             vel_np    = np.load(vel_f)
#             static_np = np.load(static_f)
#             label_np  = np.load(label_f)
#             Re_np = np.load(Re)
#
#             coords_np = (coords_np - c_mu) / c_sd
#             vel_np = (vel_np - v_mu) / v_sd
#             static_np = (static_np - s_mu) / s_sd
#             label_np = (label_np - label_mu) / label_sd
#
#             # convert to tensors
#             coords_t = torch.from_numpy(coords_np).float()
#             vel_t    = torch.from_numpy(vel_np).float()
#             static_t = torch.from_numpy(static_np).float()
#             label_t  = torch.from_numpy(label_np).float()
#             Re_t = torch.from_numpy(Re_np).float()
#
#             # dataset & loader
#             ds = TensorDataset(coords_t, vel_t, static_t, label_t, Re_t)
#             loader = DataLoader(
#                 ds,
#                 batch_size=batch_size,
#                 shuffle=(split == 'train' and shuffle_train),
#                 num_workers=num_workers
#             )
#             loaders[n][split] = loader
#     return loaders