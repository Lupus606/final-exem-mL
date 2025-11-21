import numpy as np
import matplotlib.pyplot as plt
import os

# Always save files next to the script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

att_path = os.path.join(BASE_DIR, "attention.png")
pe_path = os.path.join(BASE_DIR, "positional_encoding.png")

# --- Attention Matrix ---
att = np.random.rand(8, 8)

plt.figure(figsize=(5, 5))
plt.imshow(att, cmap="viridis")
plt.title("Attention Mechanism Visualization")
plt.xlabel("Key")
plt.ylabel("Query")
plt.colorbar()
plt.tight_layout()
plt.savefig(att_path)
plt.close()

# --- Positional Encoding ---
PE = np.zeros((50, 20))
for p in range(50):
    for i in range(10):
        PE[p, 2*i] = np.sin(p / (10000**(2*i / 20)))
        PE[p, 2*i + 1] = np.cos(p / (10000**(2*i / 20)))

plt.figure(figsize=(6, 4))
plt.imshow(PE, cmap="viridis", aspect='auto')
plt.title("Positional Encoding Visualization")
plt.xlabel("Dimensions")
plt.ylabel("Position")
plt.colorbar()
plt.tight_layout()
plt.savefig(pe_path)
plt.close()

print("Created:")
print(att_path)
print(pe_path)
