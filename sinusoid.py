import numpy as np
import tensorflow as tf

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
    
    return tf.convert_to_tensor(x[indices], dtype=tf.float32), tf.convert_to_tensor(y[indices], dtype=tf.float32)

def analytical_log_bayes_factor(x_samples):
    """Computes the exact mathematical log Bayes factor for evaluation."""
    x_dot_s = np.dot(x_samples, SIGNAL_TEMPLATE)
    term1 = 0.5 * np.log(1.0 / (1.0 + (SIGMA_THETA**2 / SIGMA**2) * S_DOT_S))
    term2 = 0.5 / (SIGMA**2) * (x_dot_s**2) / ((SIGMA**2 / SIGMA_THETA**2) + S_DOT_S)
    return term1 + term2

# ==========================================
# 2. EVIDENCE NETWORK ARCHITECTURE
# ==========================================
class EvidenceNetwork(tf.keras.Model):
    def __init__(self, **kwargs):
        super(EvidenceNetwork, self).__init__(**kwargs)
        # Using Sequential block syntax analogous to PyTorch's nn.Sequential
        self.net = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation='swish'), # Swish is TF's built-in SiLU equivalent
            tf.keras.layers.Dense(64, activation='swish'),
            tf.keras.layers.Dense(32, activation='swish'),
            tf.keras.layers.Dense(1) # Direct output f(x) representing ln(K)
        ])
        
    def call(self, x):
        # Equivalent to .squeeze(-1) to output flat batch vector
        return tf.squeeze(self.net(x), axis=-1)

# ==========================================
# 3. EVIDENCE NETWORKS LOSS FUNCTIONS
# ==========================================
class ExponentialLoss(tf.keras.losses.Loss):
    """Standard exponential loss function for Evidence Networks."""
    def __init__(self, **kwargs):
        super(ExponentialLoss, self).__init__(**kwargs)
        
    def call(self, y_true, y_pred):
        # y_pred: Model predictions f_x
        # y_true: Labels (0 or 1)
        loss = y_true * tf.exp(-0.5 * y_pred) + (1.0 - y_true) * tf.exp(0.5 * y_pred)
        return tf.reduce_mean(loss)

class lPOPExponentialLoss(tf.keras.losses.Loss):
    """
    Stabilized l-POP-Exponential Loss.
    Replaces exploding exponentials with a smooth polynomial beyond threshold 'c'.
    """
    def __init__(self, c=5.0, **kwargs):
        super(lPOPExponentialLoss, self).__init__(**kwargs)
        self.c = tf.constant(c, dtype=tf.float32)
        
    def call(self, y_true, y_pred):
        # --- Model 1 Component (y == 1) ---
        # Ideal: exp(-f_x / 2). If f_x < -c, it explodes.
        loss_m1_exp = tf.exp(-0.5 * y_pred)
        # 2nd-order Taylor expansion approximation around -c
        loss_m1_poly = tf.exp(0.5 * self.c) * (1.0 - 0.5 * (y_pred + self.c) + 0.125 * (y_pred + self.c)**2)
        loss_m1 = tf.where(y_pred >= -self.c, loss_m1_exp, loss_m1_poly)
        
        # --- Model 0 Component (y == 0) ---
        # Ideal: exp(f_x / 2). If f_x > c, it explodes.
        loss_m0_exp = tf.exp(0.5 * y_pred)
        # 2nd-order Taylor expansion approximation around c
        loss_m0_poly = tf.exp(0.5 * self.c) * (1.0 + 0.5 * (y_pred - self.c) + 0.125 * (y_pred - self.c)**2)
        loss_m0 = tf.where(y_pred <= self.c, loss_m0_exp, loss_m0_poly)
        
        # Select components based on true target label
        total_loss = y_true * loss_m1 + (1.0 - y_true) * loss_m0
        return tf.reduce_mean(total_loss)

# ==========================================
# 4. TRAINING PIPELINE
# ==========================================
if __name__ == "__main__":
    # Initialize components
    model = EvidenceNetwork()
    
    # Toggle between regular ExponentialLoss() or stabilized lPOPExponentialLoss(c=4.0)
    criterion = lPOPExponentialLoss(c=4.0) 
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    
    epochs = 2000
    batch_size = 256
    
    # Explicit compilation to specify optimizer/loss pairing
    model.compile(optimizer=optimizer, loss=criterion)
    
    # Custom training step compiled into static graph processing for speed
    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            predictions = model(x, training=True)
            loss_value = criterion(y, predictions)
        gradients = tape.gradient(loss_value, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss_value

    print("Training Evidence Network on Sinusoid Model...")
    for epoch in range(1, epochs + 1):
        x_batch, y_batch = generate_batch(batch_size)
        loss = train_step(x_batch, y_batch)
        
        if epoch % 200 == 0:
            print(f"Epoch {epoch:4d}/{epochs} | Loss: {loss.numpy():.4f}")
            
    # ==========================================
    # 5. VALIDATION & TESTING
    # ==========================================
    print("\nEvaluating network accuracy against ground truth analytical solution...")
    # Generate clean test data
    x_test_tensor, y_test_tensor = generate_batch(1000)
    x_test = x_test_tensor.numpy()
    
    # Compute predictions vs ground truth
    predicted_ln_K = model(x_test_tensor, training=False).numpy()
    true_ln_K = analytical_log_bayes_factor(x_test)
    
    # Performance Assessment
    mae = np.mean(np.abs(predicted_ln_K - true_ln_K))
    correlation = np.corrcoef(predicted_ln_K, true_ln_K)[0, 1]
    
    print(f"Mean Absolute Error (MAE) on log Bayes Factor: {mae:.4f}")
    print(f"Correlation Coefficient: {correlation:.4f}")
    
    print("\nSample Comparisons (True vs Predicted Log Bayes Factor):")
    for i in range(5):
        print(f"Sample {i+1}: Truth = {true_ln_K[i]:8.3f} | Network Output = {predicted_ln_K[i]:8.3f}")