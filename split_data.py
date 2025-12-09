import os
import glob
import numpy as np

def split_and_save(
    processed_dir: str = 'processed_data',
    split_dir: str = 'splits',
    n_min: int = 4,
    n_max: int = 11,
    test_frac: float = 0.2,
    val_frac: float = 0.1,
    random_state: int = 42
):
    """
    Splits each coords_n{n}.npy, vel_n{n}.npy, static_n{n}.npy, labels_n{n}.npy
    into train/val/test by time-block, preserving *time order* for the test set.
    """
    os.makedirs(split_dir, exist_ok=True)

    # determine project root and raw data dir
    root = os.path.dirname(__file__)
    data_dir = os.path.join(root, 'my_data')

    # count time steps from velocity files
    vel_dir = os.path.join(data_dir, 'Corrected relative velocities Texas a&m')
    vel_files = sorted(glob.glob(os.path.join(vel_dir, 'relative_scaled_velocity_timeStep-*.csv')))
    n_steps = len(vel_files)
    print(f"Detected {n_steps} time steps.")

    # compute per-split time-step counts
    n_test  = int(np.floor(n_steps * test_frac))
    n_val   = int(np.floor(n_steps * val_frac))
    n_train = n_steps - n_val - n_test
    print(f"  -> train steps={n_train}, val steps={n_val}, test steps={n_test}")

    for n in range(n_min, n_max + 1):
        print(f"\nSplitting for n={n} neighbors:")
        coords = np.load(os.path.join(processed_dir, f'coords_n{n}.npy'))
        vel    = np.load(os.path.join(processed_dir, f'vel_n{n}.npy'))
        static = np.load(os.path.join(processed_dir, f'static_n{n}.npy'))
        labels = np.load(os.path.join(processed_dir, f'labels_n{n}.npy'))
        Re     = np.load(os.path.join(processed_dir, f'Re_n{n}.npy'))

        total_samples = coords.shape[0]
        per_step = total_samples // n_steps
        assert per_step * n_steps == total_samples, (
            f"Total {total_samples} not divisible by {n_steps} time steps (per_step={per_step})")

        # indices for contiguous time blocks  (train 0…T₁-1, val T₁…T₂-1, test T₂…)
        idx_train = np.arange(0, n_train * per_step)
        idx_val   = np.arange(n_train * per_step, (n_train + n_val) * per_step)
        idx_test  = np.arange((n_train + n_val) * per_step, total_samples)

        # shuffle only the training indices
        rng = np.random.default_rng(random_state)
        idx_train = rng.permutation(idx_train)

        # compute scalers from the (shuffled) training part
        coords_mu = coords[idx_train].mean(axis=0, keepdims=True)
        coords_sd = coords[idx_train].std(axis=0, keepdims=True) + 1e-12
        vel_mu    = vel[idx_train].mean(axis=0, keepdims=True)
        vel_sd    = vel[idx_train].std(axis=0, keepdims=True) + 1e-12
        static_mu = static[idx_train].mean(axis=0, keepdims=True)
        static_sd = static[idx_train].std(axis=0, keepdims=True) + 1e-12
        labels_mu = labels[idx_train].mean(axis=0, keepdims=True)
        labels_sd = labels[idx_train].std(axis=0, keepdims=True) + 1e-12

        np.savez(
            os.path.join(split_dir, f'scaler_n{n}.npz'),
            coords_mu=coords_mu, coords_sd=coords_sd,
            vel_mu=vel_mu, vel_sd=vel_sd,
            static_mu=static_mu, static_sd=static_sd,
            labels_mu=labels_mu, labels_sd=labels_sd,
        )

        # helper to save each split
        def save_split(name, indices):
            np.save(os.path.join(split_dir, f'{name}_coords_n{n}.npy'), coords[indices])
            np.save(os.path.join(split_dir, f'{name}_vel_n{n}.npy'),    vel[indices])
            np.save(os.path.join(split_dir, f'{name}_static_n{n}.npy'), static[indices])
            np.save(os.path.join(split_dir, f'{name}_labels_n{n}.npy'), labels[indices])
            np.save(os.path.join(split_dir, f'{name}_Re_n{n}.npy'),     Re[indices])
            print(f"  {name:5s}: {len(indices)} samples")

        save_split('train', idx_train)
        save_split('val',   idx_val)
        save_split('test',  idx_test)

if __name__ == '__main__':
    split_and_save()


