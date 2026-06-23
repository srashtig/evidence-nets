import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import gc

# Import both architecture and coverage tools directly from your file
from network_architecture import EvidenceNetworkSimple, CustomCallback, coverage_test

# Set aesthetic style properties for publication-quality rendering
plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "cm"

# Enforce reproducible training conditions
tf.random.set_seed(42)
np.random.seed(42)

# =====================================================================
# 1. LOAD AND PREPROCESS DATA (RESCALING & SYMMETRY AUGMENTATION)
# =====================================================================
dataset_path = "sine_gaussian_sampled_dataset_train_val.npz"
print(f"--- Loading data components from archive: '{dataset_path}' ---")
data_archive = np.load(dataset_path)
N=10000
X_train_raw, y_train_raw = data_archive['X_train'][:N], data_archive['y_train'][:N]
N=2000
X_val_raw, y_val_raw = data_archive['X_val'][:N], data_archive['y_val'][:N]

# Uniform approach to extract feature input dimensions
input_shape_dim = X_train_raw.shape[1]
print(f"Detected Input Feature Dimensions: {input_shape_dim}")

print("\n--- Applying script_demo normalization techniques ---")
# Feature scaling configuration based on standard deviation
scale_rescale = 40.0 * np.std(X_train_raw, axis=0)

# Apply 0.5 center shifting and scaling to training, validation, and test sets
def scale_data(X):
    return 0.5 + (X / scale_rescale)

# Implement Parity Augmentation (stacking positive and sign-flipped data streams)
X_train_augmented = np.vstack([X_train_raw, -X_train_raw])
y_train_augmented = np.vstack([y_train_raw, y_train_raw])

X_val_augmented = np.vstack([X_val_raw, -X_val_raw])
y_val_augmented = np.vstack([y_val_raw, y_val_raw])

# Convert processed arrays to final network input matrices
X_train_ready = scale_data(X_train_augmented)
X_val_ready = scale_data(X_val_augmented)


# =====================================================================
# 2. ENSEMBLE TRAINING DEPLOYMENT LOOP
# =====================================================================
epochs = 40

n_models = 4
ensemble_models = []
history_list = []  # Array container to hold loss trajectory over epochs

print(f"\n--- Initializing Ensemble Optimization Loop ({n_models} Parallel Networks) ---")
# Isolate training execution environment 
with tf.device('/device:GPU:0'):
    for i in range(n_models):
        print(f"\n>> Provisioning and Training Network Instance {i+1}/{n_models}...")
        
        network_wrapper = EvidenceNetworkSimple(
            input_size=input_shape_dim,
            weight_init='he_normal',
            layer_width=64,       # Balanced width configuration
            added_layers=3,
            learning_rate=5e-5,
            decay_rate=0.95,      # Exponential learning rate decay schedule
            alpha=2,            # POP Exponent dynamic range compression
            batch_norm_flag=1
        )
        
        compiled_model = network_wrapper.model()
        
        # Capture training tracking profile object
        history = compiled_model.fit(
            X_train_ready, y_train_augmented,
            validation_data=(X_val_ready, y_val_augmented),
            epochs=epochs,
            batch_size=128,
            shuffle=True,
            callbacks=[CustomCallback()],
            verbose=0
        )
        
        
        ensemble_models.append(compiled_model)
        history_list.append(history.history)
        gc.collect()

# =====================================================================
# NEW STEP: PLOT LOSS VS EPOCHS JUST AFTER TRAINING
# =====================================================================
print("\nRendering Ensemble Training Curve Performance Profiles...")
plt.figure(figsize=(8, 5))

# Plot performance tracks for all network instances within the ensemble
for i, h in enumerate(history_list):
    plt.plot(range(1, epochs + 1), h['loss'], color='dodgerblue', alpha=0.4, linestyle='--', label='Train Loss' if i == 0 else "")
    plt.plot(range(1, epochs + 1), h['val_loss'], color='crimson', alpha=0.4, linestyle='-', label='Val Loss' if i == 0 else "")

# Calculate and trace the solid mean baseline line across models
mean_train_loss = np.mean([h['loss'] for h in history_list], axis=0)
mean_val_loss = np.mean([h['val_loss'] for h in history_list], axis=0)


plt.plot(range(1, epochs + 1), mean_train_loss, color='blue', lw=2.5, label='Ensemble Mean Train Loss')
plt.plot(range(1, epochs + 1), mean_val_loss, color='darkred', lw=2.5, label='Ensemble Mean Val Loss')

plt.title('Evidence Network Loss Profile Tracking over Optimization Epochs', fontweight='bold', fontsize=12)
plt.xlabel('Epoch Count', fontsize=11)
plt.ylabel('Custom ExpLoss value', fontsize=11)
plt.grid(True, linestyle=':', alpha=0.6)
plt.xticks(range(1, epochs + 1))
plt.yscale('log') # Log scale is recommended for tracking Exponential loss bounds
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()

# =====================================================================
# 3. AMORTIZED INFERENCE AND ENSEMBLE AVERAGING
# =====================================================================
print("\n--- Running Inference and Aggregating Amortized Predictions ---")

test_dataset_path = "sine_gaussian_sampled_dataset_test_30.npz"
print(f"--- Loading data components from archive: '{test_dataset_path}' ---")
test_archive = np.load(test_dataset_path)
X_test_raw, y_test_raw = test_archive['X_test'], test_archive['y_test']
true_ln_K = test_archive['true_ln_K']

X_test_ready = scale_data(X_test_raw)

# Predict log Bayes values from each model across the test stream
predictions_list = [model.predict(X_test_ready).flatten() for model in ensemble_models]

# Perform ensemble averaging in log space to obtain the final ln K
predicted_ln_K = np.mean(predictions_list, axis=0)

# =====================================================================
# 4. STATISTICAL CALIBRATION & COVERAGE VERIFICATION
# =====================================================================
print("\n--- Executing Blind Coverage Verification Protocol ---")
# Convert Log Bayes Factors back to target hypothesis probability space: P(H1|x) = K / (1 + K)
predicted_posteriors = np.exp(predicted_ln_K) / (1.0 + np.exp(predicted_ln_K))

# Call the diagnostic coverage matrix computation function
prob_bins, empirical_fractions, bin_counts = coverage_test(
    model_prob_input=predicted_posteriors, 
    model_labels=y_test_raw.flatten(), 
    nbins=10
)

# Compute standard error bars using binomial distribution limits
binomial_errors = np.sqrt((prob_bins * (1.0 - prob_bins)) / bin_counts)

# =====================================================================
# 5. GENERATE DIAGNOSTIC DASHBOARDS & PLOTS
# =====================================================================
print("\nRendering Production Evaluation Plot Matrix...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

# --- Subplot 1: True ln K vs Network Log Bayes Estimate ---
scatter = ax1.scatter(true_ln_K, predicted_ln_K, c=y_test_raw.flatten(), cmap='coolwarm', s=85, edgecolor='k', zorder=3)
min_b = min(true_ln_K.min(), predicted_ln_K.min()) - 2
max_b = max(true_ln_K.max(), predicted_ln_K.max()) + 2
ax1.plot([min_b, max_b], [min_b, max_b], color='black', linestyle='--', alpha=0.7, label='Perfect Calibration Target Line')
ax1.set_xlabel('Ground Truth $\ln K$ (Nautilus Sampler)', fontsize=11)
ax1.set_ylabel('Amortized Ensemble $\ln K$ (Evidence Net)', fontsize=11)
ax1.set_title('Bayes Factor Verification Scatter', fontweight='bold', fontsize=12)
ax1.grid(True, linestyle=':', alpha=0.5)
ax1.legend(loc='upper left')
cbar = fig.colorbar(scatter, ax=ax1, ticks=[0, 1])
cbar.set_ticklabels(['Standard (H0)', 'Exotic (H1)'])

# --- Subplot 2: Blind Coverage Test ---
ax2.plot([0, 1], [0, 1], color='gray', linestyle=':', alpha=0.7, label='Ideal Calibration')
ax2.errorbar(prob_bins, empirical_fractions, yerr=binomial_errors, fmt='o', color='darkblue', ecolor='crimson', elinewidth=2, capsize=4, label='Evidence Network')
ax2.set_xlabel('Predicted Posterior Probability $P(H_1|x)$ Bins', fontsize=11)
ax2.set_ylabel('Empirical Class Fraction in Validation Bin', fontsize=11)
ax2.set_title('Model Posterior Blind Coverage Test', fontweight='bold', fontsize=12)
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.grid(True, linestyle=':', alpha=0.5)
ax2.legend(loc='upper left')

plt.tight_layout()
plt.show()

# --- Reconstruct Waveform Metadata variables ---
h0_indices = np.where(y_test_raw.flatten() == 0)[0]
h1_indices = np.where(y_test_raw.flatten() == 1)[0]

# Secure fallbacks if arrays don't contain enough matching elements
idx_h0_1 = h0_indices[0] if len(h0_indices) > 0 else 0
idx_h0_2 = h0_indices[1] if len(h0_indices) > 1 else idx_h0_1
idx_h1_1 = h1_indices[0] if len(h1_indices) > 0 else 0
idx_h1_2 = h1_indices[1] if len(h1_indices) > 1 else idx_h1_1

selected_indices = [idx_h0_1, idx_h0_2, idx_h1_1, idx_h1_2]

# Explicit reconstruction of the physical time vectors (1024 Hz baseline rate)
fs = 1024.0
duration = (input_shape_dim - 1) / fs
t = np.linspace(-duration / 2.0, duration / 2.0, input_shape_dim)

print("\nGenerating Multi-Panel Time Series Waveform Analysis Layout...")
fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
axes = axes.flatten()

for i, idx in enumerate(selected_indices):
    ax = axes[i]
    label = int(y_test_raw[idx][0])
    label_text = "Standard ($H_0$)" if label == 0 else "Exotic ($H_1$)"
    color = "royalblue" if label == 0 else "crimson"
    
    # Plot raw continuous time stream sequence arrays
    ax.plot(t, X_test_raw[idx], color=color, alpha=0.8, lw=1.5, label='Observed Data Array')
    
    # Clean visual markers
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.set_title(f"Test Event Example {i+1} — Inject Framework: {label_text}", fontweight='bold', fontsize=11)
    
    # Overlay performance calibration metrics box
    inf_box = (
        f"Nautilus True $\ln K$: {true_ln_K[idx]:.3f}\n"
        f"EvidenceNet $\ln K$: {predicted_ln_K[idx]:.3f}"
    )
    ax.text(0.03, 0.05, inf_box, transform=ax.transAxes, fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="gray", alpha=0.9))
    
    if i in [0, 2]:
        ax.set_ylabel("Strain Amplitude / Data Vector Value", fontsize=11)
    if i in [2, 3]:
        ax.set_xlabel("Time Bounds [s]", fontsize=11)

plt.suptitle("Waveform Inspection: Ground Truth vs. Amortized Evidence Network Estimates", fontsize=14, fontweight='bold', y=0.96)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()