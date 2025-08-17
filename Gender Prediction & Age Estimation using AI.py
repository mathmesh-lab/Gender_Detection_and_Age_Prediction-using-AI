import os
import cv2
import yaml
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

# Load YAML config
with open("config.yml", "r") as f:
    config = yaml.safe_load(f)

DATASET_PATH = config["dataset"]["path"]
IMG_SIZE = config["dataset"]["img_size"]
BATCH_SIZE = config["training"]["batch_size"]
EPOCHS = config["training"]["epochs"]
LR = config["training"]["learning_rate"]
VAL_SPLIT = config["training"]["validation_split"]
MODEL_PATH = config["output"]["model_path"]

# Example Dataset Structure:
# dataset/
#   male/
#      25_1.jpg
#   female/
#      30_2.jpg

def load_dataset(path):
    X, gender_labels, age_labels = [], [], []
    for gender, gender_id in zip(["male", "female"], [0, 1]):
        folder = os.path.join(path, gender)
        for file in os.listdir(folder):
            img_path = os.path.join(folder, file)
            try:
                img = cv2.imread(img_path)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                X.append(img)
                
                # Gender: 0 = male, 1 = female
                gender_labels.append(gender_id)
                
                # Age: filename format "age_x.jpg"
                age = int(file.split("_")[0])
                age_labels.append(age)
            except:
                continue
    return np.array(X), np.array(gender_labels), np.array(age_labels)

print("📂 Loading dataset...")
X, y_gender, y_age = load_dataset(DATASET_PATH)
X = X / 255.0  # normalize

# One-hot encode gender
y_gender = to_categorical(y_gender, 2)

# Train-test split
X_train, X_test, y_gender_train, y_gender_test, y_age_train, y_age_test = train_test_split(
    X, y_gender, y_age, test_size=VAL_SPLIT, random_state=42
)

# Build CNN Model
inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))

x = Conv2D(32, (3,3), activation="relu")(inputs)
x = MaxPooling2D((2,2))(x)
x = Conv2D(64, (3,3), activation="relu")(x)
x = MaxPooling2D((2,2))(x)
x = Conv2D(128, (3,3), activation="relu")(x)
x = MaxPooling2D((2,2))(x)
x = Flatten()(x)
x = Dropout(0.5)(x)

# Gender branch
gender_out = Dense(2, activation="softmax", name="gender_output")(x)

# Age branch
age_out = Dense(1, activation="linear", name="age_output")(x)

model = Model(inputs=inputs, outputs=[gender_out, age_out])

model.compile(
    optimizer=Adam(learning_rate=LR),
    loss={
        "gender_output": "categorical_crossentropy",
        "age_output": "mse"
    },
    metrics={
        "gender_output": "accuracy",
        "age_output": "mae"
    }
)

model.summary()

# Train
history = model.fit(
    X_train,
    {"gender_output": y_gender_train, "age_output": y_age_train},
    validation_data=(X_test, {"gender_output": y_gender_test, "age_output": y_age_test}),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# Save model
model.save(MODEL_PATH)
print(f"✅ Model saved to {MODEL_PATH}")

# Plot training
plt.plot(history.history["gender_output_accuracy"], label="gender_acc")
plt.plot(history.history["val_gender_output_accuracy"], label="val_gender_acc")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()
