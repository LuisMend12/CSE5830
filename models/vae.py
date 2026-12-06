import torch
import torch.nn as nn
import torch.nn.functional as F

# Select GPU if available, otherwise use CPU
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class VariationalAutoencoder(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=256,
        latent_dim=64
    ):
        super().__init__()

        # Encoder network
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU()
        )

        # Separate layers for mean and log variance
        self.fc_mu = nn.Linear(
            hidden_dim,
            latent_dim
        )

        self.fc_logvar = nn.Linear(
            hidden_dim,
            latent_dim
        )

        # Decoder network
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def encode(self, x):

        # Extract hidden representations
        hidden = self.encoder(x)

        # Calculate mean and log variance
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)

        return mu, logvar

    def reparameterize(self, mu, logvar):

        # Calculate standard deviation
        std = torch.exp(0.5 * logvar)

        # Sample random noise
        eps = torch.randn_like(std)

        # Apply the reparameterization trick
        z = mu + eps * std

        return z

    def decode(self, z):

        return self.decoder(z)

    def forward(self, x):

        # Encode input features
        mu, logvar = self.encode(x)

        # Sample latent representations
        z = self.reparameterize(mu, logvar)

        # Reconstruct input features
        reconstructed = self.decode(z)

        return reconstructed, mu, logvar, z


def vae_loss(
    reconstructed,
    original,
    mu,
    logvar,
    beta=1.0
):

    # Calculate reconstruction loss
    reconstruction_loss = F.mse_loss(
        reconstructed,
        original,
        reduction="sum"
    ) / original.size(0)

    # Calculate KL divergence
    kl_divergence = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp(),
        dim=1
    ).mean()

    # Combine both loss components
    total_loss = (
        reconstruction_loss
        + beta * kl_divergence
    )

    return total_loss, reconstruction_loss, kl_divergence


def train_vae(
    features,
    latent_dim=64,
    hidden_dim=256,
    epochs=200,
    learning_rate=0.001,
    beta=1.0
):

    model = VariationalAutoencoder(
        input_dim=features.shape[1],
        hidden_dim=hidden_dim,
        latent_dim=latent_dim
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    for epoch in range(epochs):

        model.train()

        optimizer.zero_grad()

        reconstructed, mu, logvar, z = model(features)

        # Calculate VAE objective
        loss, reconstruction, kl = vae_loss(
            reconstructed,
            features,
            mu,
            logvar,
            beta
        )

        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:

            print(
                f"Epoch {epoch + 1}: "
                f"Loss={loss.item():.4f}, "
                f"Reconstruction={reconstruction.item():.4f}, "
                f"KL={kl.item():.4f}"
            )

    # Switch to evaluation mode
    model.eval()

    # Use the posterior mean as deterministic embedding
    with torch.no_grad():

        mu, logvar = model.encode(features)

        embeddings = mu

    return model, embeddings.detach()