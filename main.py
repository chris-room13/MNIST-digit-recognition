import numpy as np
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
import os

# mnist = tf.keras.datasets.mnist
# (x_train, y_train), (x_test, y_test) = mnist.load_data()

# x_train = tf.keras.utils.normalize(x_train, axis = 1)
# x_test = tf.keras.utils.normalize(x_test, axis = 1)

# model = tf.keras.models.Sequential()  
# model.add(tf.keras.layers.Flatten(input_shape = (28, 28)))
# model.add(tf.keras.layers.Dense(128, activation = "relu"))
# model.add(tf.keras.layers.Dense(128, activation = "relu"))
# model.add(tf.keras.layers.Dense(10, activation = "softmax"))

# model.compile(optimizer = "adam", loss = "sparse_categorical_crossentropy", metrics = ["accuracy"])

# model.fit(x_train, y_train, epochs = 10)
# model.save("mnist_model.h5")

model = tf.keras.models.load_model("mnist_model.h5")

# loss, accuracy = model.evaluate(x_test, y_test)

# print("Loss: ", loss)
# print("Accuracy: ", accuracy)


def draw_and_predict(model):
    window_name = "Draw a 28x28 digit (P=predict, C=clear, Q=quit)"
    canvas_size = 28
    brush = 1
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    drawing = False
    last_pt = None

    def on_mouse(event, x, y, flags, param):
        nonlocal drawing, last_pt, canvas
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            last_pt = (x, y)
            cv2.circle(canvas, last_pt, brush, 255, -1)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            cv2.line(canvas, last_pt, (x, y), 255, thickness=brush)
            last_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)

    print("Draw your digit (P=predict, C=clear, Q=quit)")
    while True:
        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('c'):
            canvas[:] = 0
        elif key == ord('p'):
            # Normalize and predict
            digit = tf.keras.utils.normalize(canvas.astype("float32"), axis=1)
            digit = np.expand_dims(digit, axis=0)  # shape (1, 28, 28)
            preds = model.predict(digit, vcserbose=0)[0]
            pred_class = int(np.argmax(preds))
            conf = float(np.max(preds))
            print(f"Prediction: {pred_class}  (confidence: {conf:.2f})")
        elif key in (ord('q'), 27):  # q or ESC
            break

    cv2.destroyAllWindows()

draw_and_predict(model)