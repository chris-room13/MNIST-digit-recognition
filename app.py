import numpy as np
import cv2
import tensorflow as tf

# Load the trained model
model = tf.keras.models.load_model("mnist_model.h5")

def draw_and_predict(model):
    window_name = "Draw a digit (P=predict, C=clear, Q=quit)"
    canvas_size = 280       # large drawing area
    brush = 18              # nice visible brush
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    drawing = False
    last_pt = None

    def on_mouse(event, x, y, flags, param):
        nonlocal drawing, last_pt, canvas
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            last_pt = (x, y)
            cv2.circle(canvas, last_pt, brush // 2, 255, -1, lineType=cv2.LINE_AA)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            cv2.line(canvas, last_pt, (x, y), 255, thickness=brush, lineType=cv2.LINE_AA)
            last_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)

    print("Draw a digit. Press P to predict, C to clear, Q to quit.")
    while True:
        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('c'):
            canvas[:] = 0
        elif key == ord('p'):
            # Resize drawing to 28x28 and normalize
            small = cv2.resize(canvas, (28, 28), interpolation=cv2.INTER_AREA)
            digit = tf.keras.utils.normalize(small.astype("float32"), axis=1)
            digit = np.expand_dims(digit, axis=0)  # shape (1, 28, 28)

            preds = model.predict(digit, verbose=0)[0]
            pred_class = int(np.argmax(preds))
            conf = float(np.max(preds))
            print(f"Prediction: {pred_class}  (confidence: {conf:.2f})")

            # Optional: show prediction overlay
            display = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
            cv2.putText(display, f"{pred_class} ({conf:.2f})", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window_name, display)
            cv2.waitKey(500)

        elif key in (ord('q'), 27):  # q or ESC
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    draw_and_predict(model)

date = 4