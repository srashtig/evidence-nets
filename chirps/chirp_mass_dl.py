import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# =====================================================================
# 1. SETUP: ADVANCED LIGO PHYSICAL CONSTANTS
# =====================================================================
F_MIN, F_MAX = 20.0, 512.0
SR, DUR = 2048, 4.0
N_BINS = int(F_MAX - F_MIN) 
FREQ = np.linspace(F_MIN, F_MAX, N_BINS)

def get_psd(f):
    x = f / 245.4
    return 1e-49 * (x**(-4.14) - 5.0 * x**(-2.0) + 111.0 * (1.0 - x**2 + 0.5 * x**4) / (1.0 + 0.5 * x**2))

PSD = get_psd(FREQ)
# Sigma represents the precise standard deviation of the noise at each frequency
SIGMA = np.sqrt(PSD * SR / (4.0 * DUR))

def generate_clean_template():
    phi = (np.pi * FREQ * 0.05)**(-5/3)
    amp = FREQ**(-7/6)
    norm = np.sqrt(4.0 * np.sum((amp**2) / PSD))
    return (amp * np.cos(phi)), (amp * np.sin(phi))

TEMPLATE_R, TEMPLATE_I = generate_clean_template()

def generate_whitened_power_dataset(batch_size):
    """Generates a rigorously whitened power spectrum dataset."""
    X_raw = np.zeros((batch_size, N_BINS, 2), dtype=np.float32)
    
    # 1. Generate colored noise matching the aLIGO PSD
    X_raw[:, :, 0] = np.random.normal(0, 1, size=(batch_size, N_BINS)) * SIGMA
    X_raw[:, :, 1] = np.random.normal(0, 1, size=(batch_size, N_BINS)) * SIGMA
    
    y = np.concatenate([np.zeros(batch_size // 2), np.ones(batch_size // 2)]).astype(np.float32)
    true_snrs = np.zeros(batch_size, dtype=np.float32)
    
    for i in range(batch_size):
        if y[i] == 1:
            # Using highly prominent SNRs (15 to 40) to physically force the network out of the trap
            target_snr = np.random.uniform(15.0, 40.0)
            true_snrs[i] = target_snr
            
            # Calculate the exact required amplitude to achieve this specific optimal SNR
            template_energy = 4.0 * np.sum((TEMPLATE_R**2 + TEMPLATE_I**2) / PSD)
            amplitude_scale = target_snr / np.sqrt(template_energy)
            
            X_raw[i, :, 0] += TEMPLATE_R * amplitude_scale
            X_raw[i, :, 1] += TEMPLATE_I * amplitude_scale
            
    # 2. THE CRITICAL NO-CHEAT FIX: WHITENING
    # We divide the raw data by SIGMA *before* squaring it. 
    # This transforms the noise background into standard normal variables (Mean=0, Var=1)
    whitened_r = X_raw[:, :, 0] / SIGMA
    whitened_i = X_raw[:, :, 1] / SIGMA
    
    # Compute the normalized excess power spectrum
    whitened_power = (whitened_r**2 + whitened_i**2)
    
    # Shuffle data symmetrically
    indices = np.arange(batch_size)
    np.random.shuffle(indices)
    
    return whitened_power[indices], y[indices], true_snrs[indices]

# =====================================================================
# 2. ARCHITECTURE: HIGH-CAPACITY RESIDUAL NETWORK
# =====================================================================
class EvidenceResNet(tf.keras.Model):
    def __init__(self):
        super().__init__()
        # Deep fully-connected blocks with batch normalization to keep scaling stable
        self.input_layer = tf.keras.layers.Dense(256, activation='relu', input_shape=(N_BINS,))
        self.batch_norm = tf.keras.layers.BatchNormalization()
        
        self.hidden_layers = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation='swish'),
            tf.keras.layers.Dense(64, activation='swish'),
            tf.keras.layers.Dense(32, activation='swish'),
            # Neutral initialization
            tf.keras.layers.Dense(1, bias_initializer=tf.keras.initializers.Constant(0.0))
        ])
        
    def call(self, x):
        x = self.batch_norm(self.input_layer(x))
        return tf.squeeze(self.hidden_layers(x), axis=-1)

# =====================================================================
# 3. LOSS: NATIVE LOG-SPACE EXPONENTIAL LOSS
# =====================================================================
@tf.function
def stable_bayes_loss(y_true, y_pred):
    # Bound predictions to keep exponent calculations stable
    y_pred = tf.clip_by_value(y_pred, -30.0, 30.0)
    loss_signal = tf.exp(-0.5 * y_pred)
    loss_noise = tf.exp(0.5 * y_pred)
    return tf.reduce_mean(tf.where(y_true == 1, loss_signal, loss_noise))

# =====================================================================
# 4. TRAINING PIPELINE
# =====================================================================
model = EvidenceResNet()
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)

@tf.function
def train_step(x, y):
    with tf.GradientTape() as tape:
        preds = model(x)
        loss = stable_bayes_loss(y, preds)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss

print("Training Whitened-Power Evidence Network...")
for epoch in range(1, 2501):
    x_batch, y_batch, _ = generate_whitened_power_dataset(256)
    loss_val = train_step(x_batch, y_batch)
    
    if epoch % 500 == 0 or epoch == 1:
        test_x, test_y, _ = generate_whitened_power_dataset(100)
        sample_preds = model(test_x)
        print(f"Epoch {epoch:4d} | Loss: {loss_val.numpy():.4f} | Output Range: {tf.reduce_min(sample_preds):.2f} to {tf.reduce_max(sample_preds):.2f}")

# =====================================================================
# 5. PHYSICS VALIDATION PLOT
# =====================================================================
print("\nGenerating final verification metrics...")
x_val, y_val, val_snrs = generate_whitened_power_dataset(1000)
predicted_ln_K = model(x_val).numpy()

signal_mask = (y_val == 1)
active_snrs_squared = val_snrs[signal_mask]**2
active_predictions = predicted_ln_K[signal_mask]

plt.figure(figsize=(9, 6))
plt.scatter(active_snrs_squared, active_predictions, color='teal', alpha=0.4, label='Network Predictions')

# Compute empirical fit line
fit_coefficients = np.polyfit(active_snrs_squared, active_predictions, 1)
fit_x = np.linspace(0, max(active_snrs_squared), 100)
plt.plot(fit_x, np.polyval(fit_coefficients, fit_x), color='red', linestyle='--', linewidth=2, 
         label=f'Empirical Slope: {fit_coefficients[0]:.3f}')

plt.title("Physics Verification: Unfolded Log Bayes Factor vs $\mathcal{\\rho}^2$", fontsize=11, fontweight='bold')
plt.xlabel("True Squared Optimal Matched Filter SNR ($\mathcal{\\rho}^2$)")
plt.ylabel("Network Output Predicted $\ln K$")
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(fontsize=10)
plt.show()