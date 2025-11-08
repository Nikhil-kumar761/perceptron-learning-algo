import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class Perceptron:
    def __init__(self, lr=0.01, epochs=100):
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = None
    
    def fit(self, X, y):
        self.w = np.zeros(X.shape[1])
        self.b = 0
        
        for epoch in range(self.epochs):
            errors = 0
            for x, y_true in zip(X, y):
                z = np.dot(self.w, x) + self.b
                y_pred = 1 if z > 0 else 0
                err = y_true - y_pred
                if err != 0:
                    self.w += self.lr * err * x
                    self.b += self.lr * err
                    errors += 1
            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch + 1} | Errors: {errors}")
        return self
    
    def predict(self, X):
        return np.where(np.dot(X, self.w) + self.b > 0, 1, 0)

# Data
np.random.seed(42)
hours = np.array([2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
gpa = np.array([2.0, 2.1, 2.5, 2.8, 3.0, 3.2, 3.5, 3.7, 1.8, 2.0, 2.3, 2.6, 2.9, 3.1, 3.3, 3.6, 3.8, 3.9, 4.0, 4.0])
y = np.array([1 if h > 3 and g > 2.5 else 0 for h, g in zip(hours, gpa)])
X = np.column_stack([hours, gpa])

# Split & Scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train
print("Training...")
model = Perceptron(lr=0.01, epochs=100)
model.fit(X_train, y_train)

# Results
y_pred = model.predict(X_test)
acc = np.mean(y_pred == y_test)
print(f"\nAccuracy: {acc*100:.2f}%")
print(f"Weights: {model.w}")
print(f"Bias: {model.b}")

# Plot
fig, ax = plt.subplots(figsize=(10, 6))
X_train_orig = scaler.inverse_transform(X_train)
pass_idx = y_train == 1
fail_idx = y_train == 0
ax.scatter(X_train_orig[fail_idx, 0], X_train_orig[fail_idx, 1], c='red', marker='x', s=100, label='FAIL')
ax.scatter(X_train_orig[pass_idx, 0], X_train_orig[pass_idx, 1], c='green', marker='o', s=100, label='PASS')
ax.set_xlabel('Study Hours')
ax.set_ylabel('Previous GPA')
ax.set_title('Perceptron - Student Success Prediction')
ax.legend()
ax.grid(True, alpha=0.3)
plt.savefig('perceptron.png', dpi=300, bbox_inches='tight')
plt.show()
print("\nDone! Saved: perceptron.png")
