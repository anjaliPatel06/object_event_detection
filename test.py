import numpy as np

y = np.load("data/y.npy")

print("Normal:", (y==0).sum())
print("Risk:", (y==1).sum())
print("Accident:", (y==2).sum())