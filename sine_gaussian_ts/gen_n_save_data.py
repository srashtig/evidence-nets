import numpy as np
import nautilus
from sine_gaussian_utils import (
    prior_standard, prior_exotic, 
    waveform_standard, waveform_exotic,
    generate_signal, inner_product, SNR_threshold
)

# Configuration parameters to ensure static dimensions for the Neural Network
FIXED_DURATION = 0.5  # seconds
SAMPLE_RATE = 1024.0  # Hz
NUM_TRAIN = 20000
NUM_VAL = 5000
NUM_TEST = 300         # Kept small due to the Nested Sampling computational cost

np.random.seed(888888)

def generate_base_data(num_samples):
    """Generates time-series arrays and binary labels inside a fixed time window."""
    t_dummy = np.arange(0, FIXED_DURATION + 1. / SAMPLE_RATE, 1. / SAMPLE_RATE) - FIXED_DURATION * 0.5
    input_dim = len(t_dummy)
    
    X = np.zeros((num_samples, input_dim))
    y = np.zeros((num_samples, 1))
    
    for i in range(num_samples):
        hypothesis = np.random.randint(0, 2)
        y[i] = hypothesis
        
        if hypothesis == 0:  # Standard Universe (H0)
            params = prior_standard.sample()[0]
            _, data_vector, _, _ = generate_signal(params, waveform_standard, duration=FIXED_DURATION, fs=SAMPLE_RATE)
        else:                # Exotic Universe (H1)
            params = prior_exotic.sample()[0]
            _, data_vector, _, _ = generate_signal(params, waveform_exotic, duration=FIXED_DURATION, fs=SAMPLE_RATE)
            
        X[i, :] = data_vector
    return X, y

def compute_nautilus_ln_K(params, is_exotic):
    """Runs parallel standard vs exotic nested samplers on an event to find exact ln K."""
    t, d, _, _ = generate_signal(
        params, 
        waveform_exotic if is_exotic else waveform_standard, 
        duration=FIXED_DURATION, 
        fs=SAMPLE_RATE
    )
    
    # Target likelihood calculator matched exactly to the fixed window slice
    def make_fixed_loglike(wf):
        def loglike(theta):
            p = [theta[f'p{i}'] for i in range(len(theta.keys()))]
            h = wf(t, *p)
            hh = inner_product(h, h)
            if hh < SNR_threshold**2.0: 
                return -np.inf
            dh = inner_product(d, h)
            return dh - 0.5 * hh
        return loglike

    # Evaluate Standard (H0) Evidence
    sampler_st = nautilus.Sampler(prior_standard.to_nautilus_prior(), make_fixed_loglike(waveform_standard), n_live=400)
    sampler_st.run(verbose=False)
    
    # Evaluate Exotic (H1) Evidence
    sampler_ex = nautilus.Sampler(prior_exotic.to_nautilus_prior(), make_fixed_loglike(waveform_exotic), n_live=400)
    sampler_ex.run(verbose=False)
    
    # ln K = ln Z_exotic - ln Z_standard
    return d, (sampler_ex.log_z - sampler_st.log_z)

print(f"--- Step 1: Generating {NUM_TRAIN} Training & {NUM_VAL} Validation Samples ---")
X_train, y_train = generate_base_data(NUM_TRAIN)
X_val, y_val = generate_base_data(NUM_VAL)

print(f"\n--- Step 2: Generating {NUM_TEST} Test Signals + Computing Ground Truth via Nautilus ---")
test_signals = []
test_labels = []
true_ln_K = []

output_filename = "sine_gaussian_sampled_dataset_train_val.npz"
np.savez_compressed(
    output_filename,
    X_train=X_train, y_train=y_train,
    X_val=X_val, y_val=y_val
)

print(f"\n[SUCCESS] Train and Validation Dataset generated and successfully packed into '{output_filename}'")

for idx in range(NUM_TEST):
    label = np.random.randint(0, 2)
    test_labels.append(label)
    params = prior_exotic.sample()[0] if label == 1 else prior_standard.sample()[0]
    
    data_vec, ln_K_val = compute_nautilus_ln_K(params, is_exotic=(label == 1))
    test_signals.append(data_vec)
    true_ln_K.append(ln_K_val)
    print(f" Saved Test Event {idx+1:02d}/{NUM_TEST} | True Class: {label} | Nautilus ln K: {ln_K_val:.3f}")

# Save all generated matrices cleanly to a single compressed archive
output_filename = "sine_gaussian_sampled_dataset_test.npz"
np.savez_compressed(
    output_filename,
    X_test=np.array(test_signals), y_test=np.array(test_labels).reshape(-1, 1),
    true_ln_K=np.array(true_ln_K)
)

print(f"\n[SUCCESS] Test Dataset generated and successfully packed into '{output_filename}'")