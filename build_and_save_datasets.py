from data_set import build_datasets
from split_data import split_and_save
import numpy as np
import os


data_dir = os.path.join(os.path.dirname(__file__), 'my_data') # data location
processed_dir = os.path.join(os.path.dirname(__file__), 'processed_data') # output directory for processed data
split_dir = os.path.join(os.path.dirname(__file__), 'splits') # split directory
n_list = [4, 5, 6, 7, 8, 9, 10, 11, 12] # number of neighbors per row


# build data set
print("Building processed datasets...")
build_datasets(data_dir,4,12,processed_dir)

# make splits into training, validation and testing
print("\nSplitting into train/val/test splits...")
split_and_save('processed_data','splits',4,12,0.2,0.1,42)

# testing data
# print("\nVerifying saved files and shapes:")
# for n in n_list:
#     # processed files
#     coords = np.load(os.path.join(processed_dir, f'coords_n{n}.npy'))
#     vel    = np.load(os.path.join(processed_dir, f'vel_n{n}.npy'))
#     static = np.load(os.path.join(processed_dir, f'static_n{n}.npy'))
#     labels = np.load(os.path.join(processed_dir, f'labels_n{n}.npy'))
#     print(f"n={n}: processed -> "
#           f"coords: {coords.shape}, "
#           f"vel: {vel.shape}, "
#           f"static: {static.shape}, "
#           f"labels: {labels.shape}")
#
#     # splits
#     for split in ['train', 'val', 'test']:
#         c_s = np.load(os.path.join(split_dir, f'{split}_coords_n{n}.npy'))
#         v_s = np.load(os.path.join(split_dir, f'{split}_vel_n{n}.npy'))
#         s_s = np.load(os.path.join(split_dir, f'{split}_static_n{n}.npy'))
#         l_s = np.load(os.path.join(split_dir, f'{split}_labels_n{n}.npy'))
#         print(f"  {split}: coords: {c_s.shape}, vel: {v_s.shape}, static: {s_s.shape}, labels: {l_s.shape}")
#
#     # sample data (first row)
#     print(f"  sample coords[0]: {coords[0]}")
#     print(f"  sample vel[0]:    {vel[0]}")
#     print(f"  sample static[0]: {static[0]}")
#     print(f"  sample labels[0]: {labels[0]}\n")
