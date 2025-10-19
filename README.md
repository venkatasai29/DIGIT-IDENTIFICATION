# DIGIT-IDENTIFICATION
# Import necessary libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import numpy as np

# Load and preprocess the MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Reshape data to add a single color channel (grayscale) and normalize
x_train = x_train.reshape(-1, 28, 28, 1) / 255.0
x_test = x_test.reshape(-1, 28, 28, 1) / 255.0

# Convert labels to one-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Build the CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),  # 1st Convolutional layer
    MaxPooling2D((2, 2)),                                           # 1st Pooling layer
    Conv2D(64, (3, 3), activation='relu'),                          # 2nd Convolutional layer
    MaxPooling2D((2, 2)),                                           # 2nd Pooling layer
    Flatten(),
    Dense(128, activation='relu'),                                  # Fully connected layer
    Dense(10, activation='softmax')                                 # Output layer with 10 classes
])

# Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train the model
model.fit(x_train, y_train, epochs=10, batch_size=32, validation_split=0.2)

# --- Evaluation and Prediction ---

# Evaluate the model on the test set
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"\nTest Accuracy: {test_acc:.2f}")

# Predict a random sample from the test set
index = np.random.randint(0, x_test.shape[0])
sample = x_test[index]

# Predict the digit
prediction = model.predict(sample.reshape(1, 28, 28, 1))
predicted_class = np.argmax(prediction)

# Plot the image with its prediction
plt.imshow(sample.reshape(28, 28), cmap='gray')
plt.title(f"Predicted Digit: {predicted_class}")
plt.axis('off')
plt.show() 
