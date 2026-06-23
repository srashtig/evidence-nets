import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# ==========================================
# 1. GENERATIVE MODEL CONFIGURATION
# ==========================================
N_FREQ_BINS = 64
SIGMA = 1.0         # Noise standard deviation per frequency bin
SIGMA_C = 4.0       # Prior standard deviation for amplitudes

# Define fixed indices for our two modes in the frequency array
IDX_W1 = 15
IDX_W2 = 30  # Harmonic (Overtone)

def generate_frequency_batch(batch_size):
    """Generates equal numbers of Model 0 (1-mode) and Model 1 (2-modes) frequency data."""
    half_batch = batch_size // 2
    
    # 2 channels: Index 0 = Real part, Index 1 = Imaginary part
    x_M0 = np.random.normal(0, SIGMA / np.sqrt(2), size=(half_batch, 2, N_FREQ_BINS))
    y_M0 = np.zeros(half_batch)
    
    x_M1 = np.random.normal(0, SIGMA / np.sqrt(2), size=(half_batch, 2, N_FREQ_BINS))
    y_M1 = np.ones(half_batch)
    
    # --- Inject Signal Compositions ---
    # Model 0: Primary mode always present
    c1_M0 = np.random.normal(0, SIGMA_C, size=(half_batch, 2))
    x_M0[:, 0, IDX_W1] += c1_M0[:, 0]
    x_M0[:, 1, IDX_W1] += c1_M0[:, 1]
    
    # Model 1: Primary mode + Secondary sub-dominant mode
    c1_M1 = np.random.normal(0, SIGMA_C, size=(half_batch, 2))
    c2_M1 = np.random.normal(0, SIGMA_C, size=(half_batch, 2))
    
    x_M1[:, 0, IDX_W1] += c1_M1[:, 0]
    x_M1[:, 1, IDX_W1] += c1_M1[:, 1]
    x_M1[:, 0, IDX_W2] += c2_M1[:, 0]
    x_M1[:, 1, IDX_W2] += c2_M1[:, 1]
    
    # Combine and shuffle
    x = np.vstack([x_M0, x_M1])
    y = np.concatenate([y_M0, y_M1])
    
    indices = np.arange(batch_size)
    np.random.shuffle(indices)
    
    return tf.convert_to_tensor(x[indices], dtype=tf.float32), tf.convert_to_tensor(y[indices], dtype=tf.float32)

def analytical_log_bayes_factor(x_samples):
    """Computes exact mathematical log Bayes factor comparing 2-modes vs 1-mode."""
    # Matched-filter score over the second mode's frequency bin (real^2 + imag^2)
    d_w2_sq = x_samples[:, 0, IDX_W2]**2 + x_samples[:, 1, IDX_W2]**2
    
    # Analytical integration constants (Occam's razor penalty for adding Mode 2)
    inner_e2_e2 = 1.0
    occam_penalty = 0.5 * np.log(SIGMA**2 / (SIGMA**2 + (SIGMA_C**2) * inner_e2_e2))
    
    # Excess energy statistic
    signal_score = (1.0 / (2.0 * SIGMA**2)) * (d_w2_sq / ((SIGMA**2 / SIGMA_C**2) + inner_e2_e2))
    return occam_penalty + signal_score

# ==========================================
# 2. EVIDENCE NETWORK ARCHITECTURE
# ==========================================
class FrequencyEvidenceNetwork(tf.keras.Model):
    def __init__(self, **kwargs):
        super(FrequencyEvidenceNetwork, self).__init__(**kwargs)
        self.flatten = tf.keras.layers.Flatten()
        self.net = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation='swish'),
            tf.keras.layers.Dense(64, activation='swish'),
            tf.keras.layers.Dense(32, activation='swish'),
            tf.keras.layers.Dense(1)
        ])
        
    def call(self, x):
        flat_x = self.flatten(x)
        return tf.squeeze(self.net(flat_x), axis=-1)

# ==========================================
# 3. STABILIZED LOSS FUNCTION
# ==========================================
class lPOPExponentialLoss(tf.keras.losses.Loss):
    def __init__(self, c=5.0, **kwargs):
        super(lPOPExponentialLoss, self).__init__(**kwargs)
        self.c = tf.constant(c, dtype=tf.float32)
        
    def call(self, y_true, y_pred):
        loss_m1_exp = tf.exp(-0.5 * y_pred)
        loss_m1_poly = tf.exp(0.5 * self.c) * (1.0 - 0.5 * (y_pred + self.c) + 0.125 * (y_pred + self.c)**2)
        loss_m1 = tf.where(y_pred >= -self.c, loss_m1_exp, loss_m1_poly)
        
        loss_m0_exp = tf.exp(0.5 * y_pred)
        loss_m0_poly = tf.exp(0.5 * self.c) * (1.0 + 0.5 * (y_pred - self.c) + 0.125 * (y_pred - self.c)**2)
        loss_m0 = tf.where(y_pred <= self.c, loss_m0_exp, loss_m0_poly)
        
        total_loss = y_true * loss_m1 + (1.0 - y_true) * loss_m0
        return tf.reduce_mean(total_loss)

# ==========================================
# 4. TRAINING EXECUTION
# ==========================================
if __name__ == "__main__":
    model = FrequencyEvidenceNetwork()
    criterion = lPOPExponentialLoss(c=4.0) 
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    
    epochs = 2500
    batch_size = 256
    
    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            predictions = model(x, training=True)
            loss_value = criterion(y, predictions)
        gradients = tape.gradient(loss_value, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss_value

    print("Training Evidence Network on 2-Mode vs 1-Mode Fourier Model...")
    for epoch in range(1, epochs + 1):
        x_batch, y_batch = generate_frequency_batch(batch_size)
        loss = train_step(x_batch, y_batch)
        if epoch % 500 == 0:
            print(f"Epoch {epoch:4d}/{epochs} | Loss: {loss.numpy():.4f}")
    
    # ==========================================
    # 5. DIAGNOSTICS & PLOTTING PIPELINE
    # ==========================================
    print("\nGenerating evaluation batch for visualization diagnostics...")
    x_test_tensor, y_test_tensor = generate_frequency_batch(1200)
    x_test = x_test_tensor.numpy()
    
    # Extract inference predictions and map mathematical truth arrays
    predicted_ln_K = model(x_test_tensor, training=False).numpy()
    true_ln_K = analytical_log_bayes_factor(x_test)
    y_test = y_test_tensor.numpy()
    
    # Calculate key validation statistics
    mae = np.mean(np.abs(predicted_ln_K - true_ln_K))
    correlation = np.corrcoef(predicted_ln_K, true_ln_K)[0, 1]
    print(f"Validation MAE: {mae:.4f} | Correlation: {correlation:.4f}")
    
    # --- SETUP DIAGNOSTIC FIGURE MATPLOTLIB GRID ---
    fig = plt.figure(figsize=(15, 10))
    grid = plt.GridSpec(2, 3, wspace=0.3, hspace=0.3)
    
    # Panel 1: Parity Plot (Occupies left column)
    ax_parity = fig.add_subplot(grid[:, 0])
    colors = ['#1f77b4' if label == 1 else '#ff7f0e' for label in y_test]
    ax_parity.scatter(true_ln_K, predicted_ln_K, c=colors, alpha=0.4, edgecolors='none', s=15)
    
    # Plot an ideal y = x reference diagonal line
    lims = [min(ax_parity.get_xlim()[0], ax_parity.get_ylim()[0]), 
            max(ax_parity.get_xlim()[1], ax_parity.get_ylim()[1])]
    ax_parity.plot(lims, lims, 'k--', alpha=0.75, zorder=0, label='Ideal Parity (y=x)')
    ax_parity.set_xlabel('Analytical Ground-Truth $\ln(K)$', fontsize=11)
    ax_parity.set_ylabel('Network Predicted $\ln(K)$', fontsize=11)
    ax_parity.set_title('Bayes Factor Parity Comparison', fontsize=12, fontweight='bold')
    ax_parity.grid(True, linestyle=':', alpha=0.6)
    ax_parity.legend()
    
    # Panel 2: Interactive Individual Sample Waveform Inspector
    # Select 4 distinct indices to visualize structural configurations
    sample_indices = [np.where(y_test == 0)[0][0], np.where(y_test == 0)[0][1], 
                      np.where(y_test == 1)[0][0], np.where(y_test == 1)[0][1]]
    plot_positions = [grid[0, 1], grid[0, 2], grid[1, 1], grid[1, 2]]
    
    freq_axis = np.arange(N_FREQ_BINS)
    
    for idx, pos in zip(sample_indices, plot_positions):
        ax_sample = fig.add_subplot(pos)
        
        # Calculate raw power spectral power metrics: real^2 + imag^2
        power_spectrum = x_test[idx, 0, :]**2 + x_test[idx, 1, :]**2
        
        # Plot data configuration
        ax_sample.plot(freq_axis, power_spectrum, color='#2ca02c', alpha=0.8, label='Observed Data Power')
        
        # Draw explicit vertical structural identifiers mapping where signals sit
        ax_sample.axvline(IDX_W1, color='blue', linestyle=':', alpha=0.5, label='Mode 1 Bin')
        ax_sample.axvline(IDX_W2, color='red', linestyle=':', alpha=0.5, label='Mode 2 Bin')
        
        # Label sample info
        true_m = "2-Modes ($\mathcal{M}_1$)" if y_test[idx] == 1 else "1-Mode ($\mathcal{M}_0$)"
        ax_sample.set_title(f"True Model: {true_m}", fontsize=10, fontweight='bold')
        ax_sample.set_xlabel("Frequency Bin Index", fontsize=9)
        ax_sample.set_ylabel("Power ($|d(f)|^2$)", fontsize=9)
        
        # Print textual overlay mapping outputs
        text_str = f"True $\ln K$: {true_ln_K[idx]:.2f}\nPred $\ln K$: {predicted_ln_K[idx]:.2f}"
        ax_sample.text(0.05, 0.75, text_str, transform=ax_sample.transAxes, 
                       bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.3'), fontsize=9)
        if idx == sample_indices[0]:
            ax_sample.legend(fontsize=8)
            
    plt.suptitle("Evidence Network Evaluation Summary: 2-Mode vs 1-Mode Model Selection", fontsize=14, fontweight='bold')
    plt.savefig("2sinosoids.png")