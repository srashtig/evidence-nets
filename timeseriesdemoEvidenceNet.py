import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Set seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# =====================================================================
# 1. TIME SERIES DATA GENERATION
# =====================================================================
def generate_evidence_data(num_samples=5000, seq_len=64):
    """
    Generates time-series data for hypothesis testing:
    H0 (y=0): Pure standard Gaussian noise.
    H1 (y=1): Sinusoidal signal embedded in Gaussian noise.
    """
    X = np.zeros((num_samples, seq_len, 1), dtype=np.float32)
    y = np.random.randint(0, 2, num_samples).astype(np.float32)
    true_ln_K = np.zeros(num_samples, dtype=np.float32)
    
    t = np.linspace(0, 10, seq_len)
    
    for i in range(num_samples):
        noise = np.random.normal(0, 1.0, seq_len)
        
        # Randomize signal parameters for variety
        A = np.random.uniform(0.5, 1.5)
        omega = np.random.uniform(1.0, 3.0)
        phi = np.random.uniform(0, 2 * np.pi)
        signal = A * np.sin(omega * t + phi)
        
        if y[i] == 1:
            X[i, :, 0] = signal + noise
        else:
            X[i, :, 0] = noise
            
        # -------------------------------------------------------------
        # EXACT ANALYTICAL LOG BAYES FACTOR
        # -------------------------------------------------------------
        # For a known signal s in unit-variance Gaussian white noise, 
        # the log likelihood ratio (ln K) evaluates to: d^T s - 0.5 * s^T s
        # where d is the observed data.
        true_ln_K[i] = np.dot(X[i, :, 0], signal) - 0.5 * np.dot(signal, signal)
        
    return X, y, true_ln_K

print("Generating dataset...")
X_train, y_train, lnK_train = generate_evidence_data(10000, 64)
X_test, y_test, lnK_test = generate_evidence_data(2000, 64)

# =====================================================================
# 2. EVIDENCE NETWORK ARCHITECTURE
# =====================================================================
def build_evidence_network(input_shape=(64, 1)):
    """A simple 1D CNN to extract features from the time series."""
    model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(16, kernel_size=4, activation='relu', input_shape=input_shape),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Conv1D(32, kernel_size=4, activation='relu'),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1, activation='linear') # Outputs raw ln(K)
    ])
    return model

# =====================================================================
# 3. NATIVE EXPONENTIAL LOSS (L-POP)
# =====================================================================
def evidence_loss(y_true, y_pred):
    """
    The Likelihood-to-Evidence Posterior Parameter (L-POP) loss.
    This forces the network to natively output the log Bayes Factor.
    """
    # Safe clipping to prevent float32 overflow from massive exponentials
    y_pred = tf.clip_by_value(y_pred, -50.0, 50.0)
    
    loss_h1 = tf.exp(-0.5 * y_pred)
    loss_h0 = tf.exp(0.5 * y_pred)
    
    # Return the expected value based on the true class labels
    return tf.reduce_mean(tf.where(y_true == 1.0, loss_h1, loss_h0))

# =====================================================================
# 4. COMPILATION AND TRAINING
# =====================================================================
model = build_evidence_network()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=evidence_loss
)

print("Training Evidence Network...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=15,
    batch_size=128,
    verbose=1
)

# =====================================================================
# 5. DIAGNOSTIC PARITY PLOT
# =====================================================================
print("\nGenerating evaluation plots...")
predicted_ln_K = model.predict(X_test, verbose=0).flatten()

plt.figure(figsize=(9, 6))

# Scatter plot distinguishing the true underlying hypotheses
scatter = plt.scatter(lnK_test, predicted_ln_K, c=y_test, cmap='coolwarm', alpha=0.5, edgecolor='none')
cbar = plt.colorbar(scatter)
cbar.set_label('True Hypothesis (0 = Noise, 1 = Signal + Noise)')

# Theoretical perfect identity line
min_val, max_val = np.min(lnK_test), np.max(lnK_test)
plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Perfect 1:1 Identity')

# Empirical fit to show network calibration
fit_coefs = np.polyfit(lnK_test, predicted_ln_K, 1)
fit_line = np.polyval(fit_coefs, [min_val, max_val])
plt.plot([min_val, max_val], fit_line, 'r-', lw=2, label=f'Network Fit (Slope: {fit_coefs[0]:.2f})')

plt.title('Evidence Network: Predicted vs. True Log Bayes Factor', fontweight='bold')
plt.xlabel(r'Analytical True $\ln K$')
plt.ylabel(r'Network Predicted $\ln K$')
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()