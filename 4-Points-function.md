Here we will create a code which will generata points near 4 main points then we will ask Neural Network to draw the best line which approximates these points.

`# Import libraries`
`import numpy as np`
`import tensorflow as tf`
`import matplotlib.pyplot as plt`

`# Define the original points`
`original_points = np.array([[1, 2], [20, 30], [10, 40], [10, 20]], dtype=np.float32)`

`# Generate 100 noisy points around each original point`
`std_dev = 0.5  # Small standard deviation for tight clustering`
`n_points = 100`
`all_points = []`
`t_values = []`

`for i, point in enumerate(original_points):`
    `# Generate noisy points using normal distribution`
    `noisy_points = np.random.normal(loc=point, scale=std_dev, size=(n_points, 2)).astype(np.float32)`
    `all_points.append(noisy_points)`
    `# Assign t values for each cluster (spaced between 0 and 1)`
    `t_cluster = np.linspace(i / 4, (i + 1) / 4, n_points, endpoint=False if i < 3 else True)`
    `t_values.append(t_cluster)`

`# Combine all points and t values`
`points = np.vstack(all_points)`
`t = np.hstack(t_values).reshape(-1, 1).astype(np.float32)`

`# Build a larger MLP model for the increased data`
`model = tf.keras.Sequential([`
    `tf.keras.layers.Input(shape=(1,)),`
    `tf.keras.layers.Dense(128, activation='relu'),`
    `tf.keras.layers.Dense(128, activation='relu'),`
    `tf.keras.layers.Dense(64, activation='relu'),`
    `tf.keras.layers.Dense(2)  # Output x and y coordinates`
`])`

`# Compile the model`
`model.compile(optimizer='adam', loss='mse')`

`# Train the model`
`history = model.fit(t, points, epochs=2000, verbose=0)`

`# Generate smooth trajectory`
`t_fine = np.linspace(0, 1, 200, dtype=np.float32).reshape(-1, 1)`
`trajectory = model.predict(t_fine, verbose=0)`

`# Extract x and y from the trajectory`
`x_fine = trajectory[:, 0]`
`y_fine = trajectory[:, 1]`

`# Plot the result`
`plt.figure(figsize=(8, 8))`
`plt.scatter(points[:, 0], points[:, 1], c='gray', alpha=0.1, label='Noisy Points')`
`plt.plot(x_fine, y_fine, 'b-', label='Neural Network Trajectory')`
`plt.plot(original_points[:, 0], original_points[:, 1], 'ro', label='Original Points')`
`plt.legend()`
`plt.title('Trajectory Through Noisy Points (Neural Network)')`
`plt.xlabel('x')`
`plt.ylabel('y')`
`plt.grid(True)`
`plt.axis('equal')`
`plt.show()`````


