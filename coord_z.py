import pandas as pd
import numpy as np

file_path = "clean_neuron_xy.csv"
df = pd.read_csv(file_path)

# Method 1: Z=0
df_zero = df.copy()
df_zero["Z"] = 0
df_zero.to_csv("clean_neuron_xyz_zero.csv", index=False)

# Method 2: Z as -1 to 1 random numbers
df_random = df.copy()
df_random["Z"] = np.random.uniform(-1, 1, size=len(df))
df_random.to_csv("clean_neuron_xyz_random.csv", index=False)

print("Generated 2 CSV files：")
print(" - clean_neuron_xyz_zero.csv (Z=0)")
print(" - clean_neuron_xyz_random.csv (Z为-1到1随机数)")
