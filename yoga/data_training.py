import os
import numpy as np
from tensorflow.keras.utils import to_categorical
from keras.layers import Input, Dense
from keras.models import Model

# Initialize variables
X_list = []
y_list = []
labels = []
label_dict = {}

# Collect only pose .npy files
pose_files = [f for f in os.listdir() if f.endswith(".npy") and f != "labels.npy"]

# Assign numeric label for each pose
for idx, filename in enumerate(pose_files):
    data = np.load(filename)
    pose_name = filename.split('.')[0]
    labels.append(pose_name)
    label_dict[pose_name] = idx

    X_list.append(data)
    y_list.append(np.full((data.shape[0], 1), idx))

# Concatenate all pose data and labels
X = np.vstack(X_list)
y = np.vstack(y_list)

# One-hot encode labels (now safe ✅)
y_cat = to_categorical(y.flatten(), num_classes=len(labels))

# Shuffle dataset
idx = np.arange(X.shape[0])
np.random.shuffle(idx)
X_shuffled = X[idx]
y_shuffled = y_cat[idx]

# Build the model
input_layer = Input(shape=(X.shape[1],))
x = Dense(128, activation="tanh")(input_layer)
x = Dense(64, activation="tanh")(x)
output_layer = Dense(len(labels), activation="softmax")(x)

model = Model(inputs=input_layer, outputs=output_layer)

model.compile(optimizer='rmsprop', loss="categorical_crossentropy", metrics=['acc'])
model.fit(X_shuffled, y_shuffled, epochs=80)

# Save model and labels
model.save("model.h5")
np.save("labels.npy", np.array(labels))
