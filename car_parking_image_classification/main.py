
import joblib
import numpy as np
from skimage.io import imread
from skimage.transform import resize
from skimage.color import gray2rgb

model = joblib.load("models/svm_image_classifier.pkl")


def prepare_and_predict(image_path):

    img = imread(image_path)

    # Handle grayscale images
    if img.ndim == 2:
        img = gray2rgb(img)

    # Handle RGBA images
    if img.shape[-1] == 4:
        img = img[:, :, :3]

    # Resize image
    img_resized = resize(
        img, (15, 15, 3),
        anti_aliasing=True
    )

    # Flatten image
    flattened_img = img_resized.flatten().reshape(1, -1)

    # Predict
    prediction = model.predict(flattened_img)

    return prediction[0]


image_path = input("Enter image path: ")

result = prepare_and_predict(image_path)

if result == 1:
    print("Image contains a parked car.")
else:
    print("Image contains no parked car.")
