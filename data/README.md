# Data Directory

Monte Carlo Pi generates uniform random samples $(x, y) \in [-1, 1]^2$ on the fly in memory using batched `NumPy` RNG rather than loading static external datasets.
