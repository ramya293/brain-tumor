import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from xai.grad_cam import generate_grad_cam
import matplotlib.pyplot as plt

# Settings
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS = 15
DATA_DIR = 'dataset'

# Data generators
datagen = ImageDataGenerator(rescale=1./255)

train = datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'train'),
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode='categorical'
)

val = datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'val'),
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode='categorical'
)

test = datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'test'),
    target_size=IMG_SIZE,
    batch_size=1,
    class_mode='categorical',
    shuffle=False
)

# Model architecture
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=IMG_SIZE + (3,), name='conv1'),
    MaxPooling2D(),
    Conv2D(64, (3, 3), activation='relu', name='conv2'),
    MaxPooling2D(),
    Conv2D(128, (3, 3), activation='relu', name='conv3'),
    MaxPooling2D(),
    Flatten(),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dense(train.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(train, validation_data=val, epochs=EPOCHS)

# Create model directory and save the model
os.makedirs('model', exist_ok=True)
model.save('model/brain_tumor_model.h5')
print("Model saved at model/brain_tumor_model.h5")

# Evaluate on test data
loss, acc = model.evaluate(test)
print(f'Test Accuracy: {acc*100:.2f}%')

# Grad-CAM visualization on a sample test image
imgs, labels = next(test)
heatmap = generate_grad_cam(model, imgs[0], layer_name='conv3')

plt.imshow(imgs[0])
plt.imshow(heatmap, cmap='jet', alpha=0.5)
plt.title('Grad-CAM')
plt.axis('off')
plt.show()
