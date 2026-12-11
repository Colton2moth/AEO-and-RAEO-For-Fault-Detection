
import numpy as np
import torch


def generate_sinusoidal_data(N=500, seed=1):
    rng = np.random.RandomState(seed)

    # Generate the dataset
    X = np.zeros((N, 5))

    for j in range(N):
        X[j, :3] = 1 - 2 * rng.rand(3)

        X[j, 3] = (
            np.sin(3 * X[j, 0])
            + 0.1 * rng.randn()
        )

        X[j, 4] = (
            X[j, 1]
            + np.tan(0.5 * X[j, 2])
            + 0.1 * rng.randn()
        )

    # Training and testing split
    X_tr = X[:300]
    X_ts = X[300:]

    # Normalize training data
    E_tr = X_tr.mean(axis=0)
    V_tr = X_tr.std(axis=0, ddof=1)

    X_tr = (X_tr - E_tr) / V_tr

    # Normalize testing data independently (MATLAB)
    E_ts = X_ts.mean(axis=0)
    V_ts = X_ts.std(axis=0, ddof=1)

    X_ts = (X_ts - E_ts) / V_ts

    # Convert to PyTorch tensors
    X_tr = torch.tensor(X_tr, dtype=torch.float64)
    X_ts = torch.tensor(X_ts, dtype=torch.float64)

    return X_tr, X_ts


if __name__ == "__main__":
    X_tr, X_ts = generate_sinusoidal_data()

    print("Training shape:", X_tr.shape)
    print("Testing shape:", X_ts.shape)
    print("Training means:", X_tr.mean(dim=0))
