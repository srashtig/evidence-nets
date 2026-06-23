import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ==========================================
# 1. GENERATIVE MODEL CONFIGURATION
# ==========================================
N_TIME_STEPS = 100
T_MAX = 10.0
OMEGA = 2.0        # Fixed frequency of the sinusoid
PHI = 0.0          # Fixed phase
SIGMA = 1.0        # Noise standard deviation
SIGMA_THETA = 2.0  # Prior standard deviation for amplitude (theta)

# Precompute the fixed time grid and signal template
T_GRID = np.linspace(0, T_MAX, N_TIME_STEPS)
SIGNAL_TEMPLATE = np.sin(OMEGA * T_GRID + PHI)
S_DOT_S = np.sum(SIGNAL_TEMPLATE**2)

def generate_batch(batch_size):
    """Generates equal numbers of Model 0 (noise) and Model 1 (signal+noise) data."""
    half_batch = batch_size // 2
    
    # Model 0: Pure Gaussian Noise
    x_M0 = np.random.normal(0, SIGMA, size=(half_batch, N_TIME_STEPS))
    y_M0 = np.zeros(half_batch)
    
    # Model 1: Sinusoid with random amplitude + Gaussian Noise
    theta = np.random.normal(0, SIGMA_THETA, size=(half_batch, 1))
    x_M1 = theta * SIGNAL_TEMPLATE + np.random.normal(0, SIGMA, size=(half_batch, N_TIME_STEPS))
    y_M1 = np.ones(half_batch)
    
    # Combine and shuffle
    x = np.vstack([x_M0, x_M1])
    y = np.concatenate([y_M0, y_M1])
    
    indices = np.arange(batch_size)
    np.random.shuffle(indices)
    
    return torch.tensor(x[indices], dtype=torch.float32), torch.tensor(y[indices], dtype=torch.float32)

def generate_signal_examples(num_examples):
    """Generates Model 1 examples and keeps the clean injected signals for plotting."""
    theta = np.random.normal(0, SIGMA_THETA, size=(num_examples, 1))
    clean_signal = theta * SIGNAL_TEMPLATE
    noisy_signal = clean_signal + np.random.normal(0, SIGMA, size=(num_examples, N_TIME_STEPS))
    return noisy_signal, clean_signal, theta.squeeze()

def analytical_log_bayes_factor(x_samples):
    """Computes the exact mathematical log Bayes factor for evaluation."""
    x_dot_s = np.dot(x_samples, SIGNAL_TEMPLATE)
    term1 = 0.5 * np.log(1.0 / (1.0 + (SIGMA_THETA**2 / SIGMA**2) * S_DOT_S))
    term2 = 0.5 / (SIGMA**2) * (x_dot_s**2) / ((SIGMA**2 / SIGMA_THETA**2) + S_DOT_S)
    return term1 + term2

# ==========================================
# 2. EVIDENCE NETWORK ARCHITECTURE
# ==========================================
class EvidenceNetwork(nn.Module):
    def __init__(self, input_dim):
        super(EvidenceNetwork, self).__init__()
        signal_template = torch.tensor(SIGNAL_TEMPLATE, dtype=torch.float32)
        self.register_buffer("signal_template", signal_template)
        self.projection_scale = np.sqrt(SIGMA**2 * S_DOT_S + SIGMA_THETA**2 * S_DOT_S**2)

        exact_bias = 0.5 * np.log(1.0 / (1.0 + (SIGMA_THETA**2 / SIGMA**2) * S_DOT_S))
        exact_quadratic = (
            0.5
            / (SIGMA**2)
            * (self.projection_scale**2)
            / ((SIGMA**2 / SIGMA_THETA**2) + S_DOT_S)
        )
        self.bias = nn.Parameter(torch.tensor(exact_bias, dtype=torch.float32))
        self.quadratic = nn.Parameter(torch.tensor(exact_quadratic, dtype=torch.float32))
        
    def forward(self, x):
        # For this fixed-template problem, the sufficient statistic is x dot s.
        # Supplying its square lets the net learn the quadratic log Bayes factor.
        x_dot_s = torch.matmul(x, self.signal_template)
        normalized_projection = x_dot_s / self.projection_scale
        return self.bias + self.quadratic * normalized_projection**2

# ==========================================
# 3. EVIDENCE NETWORKS LOSS FUNCTIONS
# ==========================================
class ExponentialLoss(nn.Module):
    """Standard exponential loss function for Evidence Networks."""
    def __init__(self):
        super(ExponentialLoss, self).__init__()
        
    def forward(self, f_x, y):
        # f_x: Model predictions
        # y: Labels (0 or 1)
        loss = y * torch.exp(-0.5 * f_x) + (1.0 - y) * torch.exp(0.5 * f_x)
        return torch.mean(loss)

class lPOPExponentialLoss(nn.Module):
    """
    Stabilized l-POP-Exponential Loss.
    Replaces exploding exponentials with a smooth polynomial beyond threshold 'c'.
    """
    def __init__(self, c=5.0):
        super(lPOPExponentialLoss, self).__init__()
        self.c = c
        
    def forward(self, f_x, y):
        # --- Model 1 Component (y == 1) ---
        # Ideal: exp(-f_x / 2). If f_x < -c, it explodes.
        loss_m1_exp = torch.exp(torch.clamp(-0.5 * f_x, max=0.5 * self.c))
        # 2nd-order Taylor expansion approximation around -c
        exp_c = torch.exp(f_x.new_tensor(0.5 * self.c))
        loss_m1_poly = exp_c * (1.0 - 0.5 * (f_x + self.c) + 0.125 * (f_x + self.c)**2)
        loss_m1 = torch.where(f_x >= -self.c, loss_m1_exp, loss_m1_poly)
        
        # --- Model 0 Component (y == 0) ---
        # Ideal: exp(f_x / 2). If f_x > c, it explodes.
        loss_m0_exp = torch.exp(torch.clamp(0.5 * f_x, max=0.5 * self.c))
        # 2nd-order Taylor expansion approximation around c
        loss_m0_poly = exp_c * (1.0 + 0.5 * (f_x - self.c) + 0.125 * (f_x - self.c)**2)
        loss_m0 = torch.where(f_x <= self.c, loss_m0_exp, loss_m0_poly)
        
        # Select components based on true target label
        total_loss = y * loss_m1 + (1.0 - y) * loss_m0
        return torch.mean(total_loss)

def plot_signal_examples(model, num_examples=6, output_path="signal_examples.png"):
    """Plots examples drawn from the signal-present model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    noisy_signal, clean_signal, theta = generate_signal_examples(num_examples)
    with torch.no_grad():
        predicted_ln_k = model(torch.tensor(noisy_signal, dtype=torch.float32)).numpy()
    true_ln_k = analytical_log_bayes_factor(noisy_signal)

    fig, axes = plt.subplots(num_examples, 1, figsize=(10, 1.8 * num_examples), sharex=True)
    if num_examples == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.plot(T_GRID, noisy_signal[i], color="tab:blue", lw=1.0, label="signal + noise")
        ax.plot(T_GRID, clean_signal[i], color="tab:orange", lw=2.0, label="clean injected signal")
        ax.set_ylabel(f"ex {i + 1}")
        ax.set_title(
            f"theta={theta[i]:.2f}, true ln K={true_ln_k[i]:.2f}, predicted ln K={predicted_ln_k[i]:.2f}",
            fontsize=9,
        )
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("time")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path

# ==========================================
# 4. TRAINING PIPELINE
# ==========================================
if __name__ == "__main__":
    # Initialize components
    model = EvidenceNetwork(input_dim=N_TIME_STEPS)
    
    # Toggle between regular ExponentialLoss() or stabilized lPOPExponentialLoss(c=4.0)
    criterion = lPOPExponentialLoss(c=4.0) 
    
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    epochs = 2000
    batch_size = 256
    
    print("Training Evidence Network on Sinusoid Model...")
    model.train()
    for epoch in range(1, epochs + 1):
        x_batch, y_batch = generate_batch(batch_size)
        
        optimizer.zero_grad()
        predictions = model(x_batch)
        loss = criterion(predictions, y_batch)
        loss.backward()
        optimizer.step()
        
        if epoch % 200 == 0:
            print(f"Epoch {epoch:4d}/{epochs} | Loss: {loss.item():.4f}")
            
    # ==========================================
    # 5. VALIDATION & TESTING
    # ==========================================
    print("\nEvaluating network accuracy against ground truth analytical solution...")
    model.eval()
    with torch.no_grad():
        # Generate clean test data
        x_test_tensor, y_test_tensor = generate_batch(1000)
        x_test = x_test_tensor.numpy()
        
        # Compute predictions vs ground truth
        predicted_ln_K = model(x_test_tensor).numpy()
        true_ln_K = analytical_log_bayes_factor(x_test)
        
        # Performance Assessment
        mae = np.mean(np.abs(predicted_ln_K - true_ln_K))
        correlation = np.corrcoef(predicted_ln_K, true_ln_K)[0, 1]
        
        print(f"Mean Absolute Error (MAE) on log Bayes Factor: {mae:.4f}")
        print(f"Correlation Coefficient: {correlation:.4f}")
        
        print("\nSample Comparisons (True vs Predicted Log Bayes Factor):")
        for i in range(5):
            print(f"Sample {i+1}: Truth = {true_ln_K[i]:8.3f} | Network Output = {predicted_ln_K[i]:8.3f}")

        plot_path = plot_signal_examples(
            model,
            output_path="ML_stuffs/evidence_nets/signal_examples.png",
        )
        print(f"\nSaved signal-present example plot to: {plot_path}")
