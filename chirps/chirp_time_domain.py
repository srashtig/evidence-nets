import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# --- 1. SIMULATOR: WAVEFORM & NOISE ---
def generate_chirp(N, snr):
    t = np.linspace(0, 1, N)
    phi = 2 * np.pi * 50 * t + 100 * t**2
    s = np.sin(phi)
    return (s / np.std(s)) * snr

def get_data_batch(batch_size=128):
    N = 2048
    X = np.random.normal(0, 1, (batch_size, N, 1)).astype(np.float32)
    y = np.random.randint(0, 2, batch_size).astype(np.float32)
    snrs = np.zeros(batch_size)
    
    for i in range(batch_size):
        if y[i] == 1:
            snrs[i] = np.random.uniform(5, 25)
            X[i, :, 0] += generate_chirp(N, snrs[i])
    return X, y, snrs

# --- 2. ARCHITECTURE: EVIDENCE NETWORK ---
model = tf.keras.Sequential([
    tf.keras.layers.Conv1D(64, 16, activation='swish', input_shape=(2048, 1)),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(64, activation='swish'),
    # Linear output: this is our ln K
    tf.keras.layers.Dense(1, activation='linear') 
])

# --- 3. LOSS: L-POP (Likelihood-to-Evidence) ---
@tf.function
def evidence_loss(y_true, y_pred):
    # Clip to prevent exponential overflow
    y_pred = tf.clip_by_value(y_pred, -50.0, 50.0)
    # Objective: Minimize E[exp(-0.5 * lnK)] for Signal, E[exp(0.5 * lnK)] for Noise
    loss_signal = tf.exp(-0.5 * y_pred)
    loss_noise = tf.exp(0.5 * y_pred)
    return tf.reduce_mean(tf.where(y_true == 1, loss_signal, loss_noise))

optimizer = tf.keras.optimizers.Adam(1e-3)

# --- 4. TRAINING LOOP ---
for epoch in range(1000):
    X, y, _ = get_data_batch(128)
    with tf.GradientTape() as tape:
        preds = model(X)
        loss = evidence_loss(y, preds)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    if epoch % 200 == 0: print(f"Epoch {epoch}, Loss: {loss.numpy():.4f}")

# --- 5. VALIDATION ---
X_test, y_test, snrs = get_data_batch(512)
lnK = model.predict(X_test).flatten()

# Plotting
sig = (y_test == 1)
plt.figure(figsize=(10, 4))
plt.hist(lnK[y_test==0], bins=30, alpha=0.5, label='Noise ($H_0$)')
plt.hist(lnK[sig], bins=30, alpha=0.5, label='Signals ($H_1$)')
plt.title(r'Distribution of $\ln K$'); plt.legend(); plt.show()

plt.figure(figsize=(8, 5))
plt.scatter(snrs[sig]**2, lnK[sig], alpha=0.5)
plt.plot([0, 600], [0, 300], 'r--', label='Theoretical ln K = 0.5 rho2')
plt.xlabel(r'SNR$^2$'); plt.ylabel(r'$\ln K$')
plt.title('Physics Verification'); plt.legend(); plt.show()