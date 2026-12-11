
import numpy as np
import torch
import matplotlib.pyplot as plt

from models.aeo import AEO
from training.losses import aeo_loss
from experiments.sinusoidal import generate_sinusoidal_data
from experiments.model_extraction import extract_relationships


def main():
    torch.manual_seed(1)

    # Load synthetic data
    X_tr, X_ts = generate_sinusoidal_data()

    # Model parameters
    n = 5
    h = 6
    alpha = 0.001
    beta = 0.5
    c = 10
    V_threshold = 99.9

    # Initialize AEO
    model = AEO(input_dim=n, hidden_dim=h).double()

    # Match MATLAB's rand-based weight initialization
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(0.0, 1.0)

    # Quasi-Newton optimizer
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=1000,
        max_eval=20000,
        tolerance_grad=1e-5,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe"
    )

    # Training closure
    def closure():
        optimizer.zero_grad()

        y = model.encode(X_tr)
        x_hat = model.decode(y)

        J, _ = aeo_loss(
            model, X_tr, x_hat, y,
            alpha=alpha,
            beta=beta,
            c=c
        )

        J.backward()
        return J

    print("Starting AEO training...", flush=True)

    optimizer.step(closure)

    print("Training complete.")

    # Evaluate model
    model.eval()

    with torch.no_grad():
        Y_tr = model.encode(X_tr)
        X_hat_tr = model.decode(Y_tr)

        # Final loss
        J, losses = aeo_loss(
            model, X_tr, X_hat_tr, Y_tr,
            alpha=alpha,
            beta=beta,
            c=c
        )

        print(f"\nTotal loss (J): {J.item():.6f}")
        print(f"J_x: {losses['J_x']:.6f}")
        print(f"J_y: {losses['J_y']:.6f}")
        print(f"J_theta: {losses['J_theta']:.6f}")

        # Latent variances
        Vy = torch.var(
            Y_tr,
            dim=0,
            unbiased=True
        )

        print("\nLatent variances:")
        for j, variance in enumerate(Vy, start=1):
            print(f"y{j}: {variance.item():.8f}")

        # Cumulative variance selection
        cumulative_variance = (
            torch.cumsum(Vy, dim=0) / torch.sum(Vy)
        ) * 100

        p = int(
            torch.searchsorted(
                cumulative_variance,
                V_threshold
            ).item()
        ) + 1

        print(f"\nPrincipal dimensions (p): {p}")
        print(f"Residual dimensions (n-p): {n - p}")

        if p >= n:
            print("No residual dimensions identified.")
            return

        # Replace residual latent values with their mean
        Y_tr_reduced = Y_tr.clone()

        Y_tr_reduced[:, p:] = (
            Y_tr[:, p:].mean(dim=0, keepdim=True)
        )

        X_hat_tr = model.decode(Y_tr_reduced)

        # Training reconstruction MSE
        MSE_re_tr = torch.mean(
            (X_tr - X_hat_tr) ** 2
        )

        # Testing reconstruction MSE
        Y_ts = model.encode(X_ts)
        Y_ts[:, p:] = Y_tr[:, p:].mean(
            dim=0, keepdim=True
        )

        X_hat_ts = model.decode(Y_ts)

        MSE_re_ts = torch.mean(
            (X_ts - X_hat_ts) ** 2
        )

        print(
            f"Training reconstruction MSE: "
            f"{MSE_re_tr.item():.6f}"
        )

        print(
            f"Testing reconstruction MSE: "
            f"{MSE_re_ts.item():.6f}"
        )

    # Extract nonlinear relationships on training data
    X_r_pred = extract_relationships(
        model, X_tr, X_tr, p
    )

    X_r_actual = X_tr[:, p:].numpy()

    MSE_pr_tr = np.mean(
        (X_r_actual - X_r_pred) ** 2
    )

    print(f"Training prediction MSE: {MSE_pr_tr:.6f}")

    # Extract nonlinear relationships on testing data
    X_r_pred_ts = extract_relationships(
        model, X_tr, X_ts, p
    )

    X_r_actual_ts = X_ts[:, p:].numpy()

    MSE_pr_ts = np.mean(
        (X_r_actual_ts - X_r_pred_ts) ** 2
    )

    print(f"Testing prediction MSE: {MSE_pr_ts:.6f}")

    # Reproduce Figure 2(c) using training data
    if p == 3:
        plt.figure(figsize=(8, 5))

        plt.scatter(
            X_tr[:, 0].numpy(),
            X_tr[:, 3].numpy(),
            label="Actual",
            alpha=0.6
        )

        plt.scatter(
            X_tr[:, 0].numpy(),
            X_r_pred[:, 0],
            label="AEO Prediction",
            alpha=0.6
        )

        plt.xlabel("x1 (normalized)")
        plt.ylabel("x4 (normalized)")
        plt.title("Nonlinear Relationship Extraction Using AEO")
        plt.legend()
        plt.grid(True)
        plt.savefig("aeo_results.png", dpi=300, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    main()
