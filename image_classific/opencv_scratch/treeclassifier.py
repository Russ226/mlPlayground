import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
img_height = 180
img_width = 180
batch_size = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    "C:/Users/russ2/Desktop/PdfTokenizer/image_classific/assets/train_trees",
    subset="training",
    seed=123, 
    validation_split=0.2,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    label_mode="binary",
    class_names=['notrees', 'trees']
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "C:/Users/russ2/Desktop/PdfTokenizer/image_classific/val/val_trees",
    subset="validation",
    seed=123, 
    validation_split=0.2,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    label_mode="binary",
    class_names=['notrees', 'trees']
)

class_names = train_ds.class_names
print("Classes:", class_names)   # should show ['not_tree', 'tree'] or similar

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

model = keras.Sequential([
    layers.Rescaling(1./255, input_shape=(img_height, img_width, 3)),
    layers.Conv2D(16, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid") # binary output: tree or not_tree
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=50
)

model.save("tree_classifier.keras")

img = keras.utils.load_img("C:/Users/russ2/Pictures/The-French-Revolution3.jpg", target_size=(180, 180))
img_array = keras.utils.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

pred = model.predict(img_array)[0][0]

if pred >= 0.5:
    print(f"tree ({pred:.3f})")
else:
    print(f"not_tree ({1 - pred:.3f})")
    
    
img = keras.utils.load_img("C:/Users/russ2/Desktop/tandys photo project/DSC_8898.JPG", target_size=(180, 180))
img_array = keras.utils.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

pred = model.predict(img_array)[0][0]

if pred >= 0.5:
    print(f"tree ({pred:.3f})")
else:
    print(f"not_tree ({1 - pred:.3f})")

#save weights only
# model.save_weights("tree_classifier.weights.h5")
#load model
#loaded_model = keras.models.load_model("tree_classifier.keras")