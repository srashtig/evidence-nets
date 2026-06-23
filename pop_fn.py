import numpy as np
import matplotlib.pyplot as plt

def parity_odd_power(x, alpha):
    return x * (np.abs(x) ** (alpha - 1.0))

# Generate a continuous range of raw network outputs (z)
z = np.linspace(-4, 4, 1000)

# Define the alpha values to compare
alphas = [1.0, 1.5, 2.0, 3.0]
styles = ['--', '-.', '-', ':']
colors = ['#7f8c8d', '#e67e22', '#2980b9', '#27ae60']

plt.figure(figsize=(6, 4))

# Plot each alpha curve
for alpha, style, color in zip(alphas, styles, colors):
    ln_K = parity_odd_power(z, alpha)
    label = f'alpha = {alpha:.1f} ' + ('(Linear Identity)' if alpha == 1.0 else '(Signed Curvature)')
    plt.plot(z, ln_K, label=label, linestyle=style, color=color, linewidth=2.5)

# Add formatting to make it clear and presentation-ready
plt.title(r'POP Function: $f(z) = z|z|^{\alpha-1}$', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Raw Network Output ($z$)', fontsize=12)
plt.ylabel(r'Physical Target Value ($\ln K$)', fontsize=12)

# Highlight the axis lines crossing at zero
plt.axhline(0, color='black', linewidth=0.8, alpha=0.5)
plt.axvline(0, color='black', linewidth=0.8, alpha=0.5)

# Focus the view on a clear range
plt.xlim(-4, 4)
plt.ylim(-10, 10)

plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='upper left', fontsize=11, framealpha=0.9)
plt.tight_layout()
plt.savefig('pop_funtion.png')
# Display the plot
plt.show()