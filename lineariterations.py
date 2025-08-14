import numpy as np
import matplotlib.pyplot as plt

# ===== Dataset =====
x = np.array([
    0.000000, 0.344828, 0.689655, 1.034483, 1.379310, 1.724138, 2.068966,
    2.413793, 2.758621, 3.103448, 3.448276, 3.793103, 4.137931, 4.482759,
    4.827586, 5.172414, 5.517241, 5.862069, 6.206897, 6.551724, 6.896552,
    7.241379, 7.586207, 7.931034, 8.275862, 8.620690, 8.965517, 9.310345,
    9.655172, 10.000000
])

y = np.array([
    4.141243, 3.930843, 5.453196, 6.899772, 5.222667, 8.034050, 6.794981,
    7.592356, 8.398316, 8.570435, 9.670812, 11.047173, 9.245022, 11.650743,
    14.275071, 12.108768, 12.165998, 11.318334, 10.633884, 12.233799, 9.573894,
    17.493036, 18.170905, 18.202496, 19.585109, 20.184890, 20.472056, 21.218435,
    21.857771, 23.582295
])

x_train=x[:20]
y_train=y[:20]

def compute_cost_function(m,c,alpha):
    total_cost = np.shape(x_train)[0]
    y_pred = m * x_train + c
    m = m - alpha * (1 / total_cost) * np.sum((y_pred - y_train) * x_train)
    c = c - alpha * (1 / total_cost) * np.sum(y_pred - y_train)
    return m, c

m=2
c=2
alpha=0.01
iterations =1000

plt.scatter(x_train, y_train, color='blue', label='Training Data')

for i in range(iterations):
    m,c = compute_cost_function(m, c, alpha)



x_test=x[10:]
y_test=y[10:]

plt.plot(x_train, m * x_train + c, color='red', label=f'Iteration {i+1}')
plt.plot(x_test, m * x_test + c, color='purple', label=f'Iteration {i+1}')
plt.pause(0.01)
plt.legend()
plt.show()
