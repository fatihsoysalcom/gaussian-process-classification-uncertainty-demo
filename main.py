import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_moons # A simple non-linear dataset

# 1. Generate synthetic data for a binary classification problem
X, y = make_moons(n_samples=100, noise=0.3, random_state=42)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 2. Define the Gaussian Process Classifier with a kernel
# The RBF (Radial Basis Function) kernel is a common choice for its flexibility.
# The '1.0 * RBF(1.0)' defines the initial length-scale and amplitude of the kernel.
kernel = 1.0 * RBF(1.0)
# Initialize the GPC model. GPC inherently provides probabilistic predictions,
# which are used to quantify uncertainty.
gpc = GaussianProcessClassifier(kernel=kernel,
                                random_state=42,
                                n_jobs=-1) # Use all available CPU cores for faster training

print("Training Gaussian Process Classifier...")
# 3. Train the Gaussian Process Classifier on the training data
gpc.fit(X_train, y_train)
print("Training complete.")

# 4. Create a meshgrid to visualize the decision boundary and uncertainty
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 50),
                     np.linspace(y_min, y_max, 50))

# Predict probabilities for each point on the meshgrid
# GPC's predict_proba method returns the probability of each class.
# A probability close to 0.5 for both classes indicates high uncertainty.
Z = gpc.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1]
Z = Z.reshape(xx.shape)

# 5. Plot the results
plt.figure(figsize=(10, 7))

# Plot the decision boundary and probability contours
# The contours show regions of varying probability for class 1.
# Areas where the probability is close to 0.5 (e.g., between the classes)
# represent higher uncertainty in the classification, a key aspect of GPC.
contour = plt.contourf(xx, yy, Z, levels=np.linspace(0, 1, 11), cmap='RdBu', alpha=0.8)
plt.colorbar(contour, ticks=[0, 0.5, 1], label='Predicted Probability for Class 1')

# Plot the training data points
plt.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1], c='blue', s=50, edgecolors='k', label='Class 0 (Train)')
plt.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1], c='red', s=50, edgecolors='k', label='Class 1 (Train)')

# Plot the test data points
plt.scatter(X_test[y_test == 0, 0], X_test[y_test == 0, 1], c='lightblue', s=50, edgecolors='k', alpha=0.6, label='Class 0 (Test)')
plt.scatter(X_test[y_test == 1, 0], X_test[y_test == 1, 1], c='salmon', s=50, edgecolors='k', alpha=0.6, label='Class 1 (Test)')

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Gaussian Process Classification: Decision Boundary and Uncertainty")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# Demonstrate a single prediction with probability to show uncertainty numerically
sample_point = np.array([[0.5, 0.5]]) # A point likely in an uncertain region
predicted_class = gpc.predict(sample_point)[0]
predicted_proba = gpc.predict_proba(sample_point)[0]

print(f"\nSample point {sample_point[0]}:")
print(f"  Predicted Class: {predicted_class}")
# The probabilities for each class sum to 1. The closer these are to 0.5,
# the higher the model's uncertainty about the classification.
print(f"  Predicted Probabilities (Class 0, Class 1): {predicted_proba}")
if abs(predicted_proba[0] - 0.5) < 0.1: # Arbitrary threshold for "high uncertainty"
    print("  (This prediction shows relatively high uncertainty)")
else:
    print("  (This prediction shows relatively low uncertainty)")
