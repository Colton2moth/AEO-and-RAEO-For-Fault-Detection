
import numpy as np
import torch
from scipy.optimize import least_squares


def extract_relationships(model, X_tr, X_ts, p, seed=1):
    model.eval()

    rng = np.random.RandomState(seed)

    # Mean of residual latent variables
    with torch.no_grad():
        Y_tr = model.encode(X_tr)
        y_r_mean = Y_tr[:, p:].mean(dim=0).numpy()

    # Independent variables
    X_p = X_ts[:, :p].numpy()

    # Dependent variables
    X_r_actual = X_ts[:, p:].numpy()
    X_r_pred = np.zeros_like(X_r_actual)

    for i in range(len(X_ts)):

        # Extracted nonlinear equations
        def residual_function(X_r):
            x = np.concatenate([X_p[i], X_r])

            x = torch.tensor(
                x,
                dtype=X_ts.dtype,
                device=X_ts.device
            )

            with torch.no_grad():
                y = model.encode(x.unsqueeze(0))

            return y[0, p:].cpu().numpy() - y_r_mean

        # MATLAB: actual values + small random perturbation
        X_r0 = (
            X_r_actual[i]
            + 0.1 * rng.rand(X_r_actual.shape[1])
        )

        result = least_squares(
                residual_function,
                X_r0,
                method="dogbox",
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
                max_nfev=10000
            )

        if not result.success:
            print(
                f"Warning: Solver failed for sample {i}: "
                f"{result.message}"
            )

        X_r_pred[i] = result.x

    return X_r_pred
