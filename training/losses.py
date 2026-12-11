
import torch


def aeo_loss(model, x, x_hat, y, alpha=0.001, beta=0.5, c=10):
    # Reconstruction loss (J_x)
    J_x = torch.sum((x - x_hat) ** 2)

    # Variance regularization (J_y)
    m = y.shape[1]

    q = c ** torch.arange(
        1, m + 1,
        device=y.device,
        dtype=y.dtype
    )

    # MATLAB implementation uses uncentered latent values
    J_y = torch.sum(
        q * torch.sum(y ** 2, dim=0)
    )

    # Weight regularization (J_theta)
    J_theta = sum(
        torch.sum(param ** 2)
        for param in model.parameters()
    )

    # Total loss
    J = J_x + alpha * J_y + beta * J_theta

    return J, {
        "J_x": J_x.item(),
        "J_y": J_y.item(),
        "J_theta": J_theta.item()
    }
