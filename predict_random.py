import random
import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
model = load_model("pneumonia_model.h5")

# Test data path
test_dir = "chest_xray/test"
classes = ["NORMAL", "PNEUMONIA"]

# Random unseen image
actual_class = random.choice(classes)
img_folder = os.path.join(test_dir, actual_class)
img_name = random.choice(os.listdir(img_folder))
img_path = os.path.join(img_folder, img_name)

# Load image
img = image.load_img(img_path, target_size=(224,224))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prob = model.predict(img_array)[0][0]

# Improved threshold for demo
threshold = 0.7
predicted_class = "PNEUMONIA" if prob >= threshold else "NORMAL"
confidence = prob if predicted_class == "PNEUMONIA" else 1 - prob

# Show image
plt.imshow(img)
plt.axis('off')
plt.title(f"Actual: {actual_class} | Predicted: {predicted_class}")
plt.show()

print("Actual Label   :", actual_class)
print("Predicted Label:", predicted_class)
print("Confidence     :", round(confidence, 2))
