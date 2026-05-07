"""arr = "7   7   7   7   7   7   7"

ar1 = "90"
ar2 = "7   7   7   7   7   7   7"
ar3 = "90"
ar4 = "1"

print(f"{ar2:^40}")
print(f"{ar1:<20}{ar3:>20}")
print(f"{arr:^40}")
print()
print(f"{ar4:^40}")"""

"""import torch 

print(torch.cuda.is_available())"""

import numpy as np

a = np.array([1])
a = np.append(a, 0)
print(a.astype(np.float32))