import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Original smiley face coordinates 
face_radius = 10.0
eye_radius = 1.5
smile_width = 6.0
smile_depth = 3.0
center = (0, 0)

theta = np.linspace(0, 2 * np.pi, 50, endpoint=False)
face_x = center[0] + face_radius * np.cos(theta)
face_y = center[1] + face_radius * np.sin(theta)

eye_left_center = (-face_radius * 0.4, face_radius * 0.4)
theta_eye = np.linspace(0, 2 * np.pi, 20, endpoint=False)
eye_left_x = eye_left_center[0] + eye_radius * np.cos(theta_eye)
eye_left_y = eye_left_center[1] + eye_radius * np.sin(theta_eye)

eye_right_center = (face_radius * 0.4, face_radius * 0.4)
eye_right_x = eye_right_center[0] + eye_radius * np.cos(theta_eye)
eye_right_y = eye_right_center[1] + eye_radius * np.sin(theta_eye)

smile_t = np.linspace(-smile_width / 2, smile_width / 2, 30)
smile_x = smile_t
smile_y = -smile_depth * (1 - (smile_x / (smile_width / 2)) ** 2) - face_radius * 0.3

# Combine original points into one array
original_points = np.vstack([
    np.column_stack((face_x, face_y)),
    np.column_stack((eye_left_x, eye_left_y)),
    np.column_stack((eye_right_x, eye_right_y)),
    np.column_stack((smile_x, smile_y))
]).astype(np.float32)

# Generate 100 noisy points around each original point
std_dev = 0.5
n_points = 100
all_points = []
t_values = []

for i, point in enumerate(original_points):
    noisy_points = np.random.normal(loc=point, scale=std_dev, size=(n_points, 2)).astype(np.float32)
    all_points.append(noisy_points)
    t_cluster = np.linspace(i / len(original_points), (i + 1) / len(original_points), n_points, endpoint=False if i < len(original_points) - 1 else True)
    t_values.append(t_cluster)

# Combine all noisy points and t values
points = np.vstack(all_points)
t = np.hstack(t_values).reshape(-1, 1).astype(np.float32)

# Build MLP model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(2)
])

# Compile and train
model.compile(optimizer='adam', loss='mse')
history = model.fit(t, points, epochs=2000, verbose=0)

# Generate smooth trajectory
t_fine = np.linspace(0, 1, 400, dtype=np.float32).reshape(-1, 1)
trajectory = model.predict(t_fine, verbose=0)
x_fine = trajectory[:, 0]
y_fine = trajectory[:, 1]

# Plot
plt.figure(figsize=(8, 8))
plt.scatter(points[:, 0], points[:, 1], c='gray', alpha=0.05, label='Noisy Points')
plt.plot(x_fine, y_fine, 'b-', label='Neural Network Trajectory')
plt.plot(original_points[:, 0], original_points[:, 1], 'ro', label='Original Points')
plt.legend()
plt.title('Neural Network Approximation of Noisy Smiley Face')
plt.xlabel('x')
plt.ylabel('y')
plt.grid(True)
plt.axis('equal')
plt.show()