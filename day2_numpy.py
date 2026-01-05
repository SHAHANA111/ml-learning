#instal  numpy
import numpy as np

# 1D array
arr1 = np.array([1, 2, 3, 4, 5])
arr12 = np.array([1, 2, 3, 4, 5])

print("1D array:", arr1)

# 2D array
arr2 = np.array([
    [1, 2, 3],
    [4, 5, 6]
])
print("2D array:")
print(arr2)

arr3 = arr1*arr12
print("Multiplication result:" , arr3)
# shape of array
print("Shape of arr2:", arr2.shape)
