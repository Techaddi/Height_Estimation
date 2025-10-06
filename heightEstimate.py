import cv2
import mediapipe as mp
import pandas as pd
from sklearn.linear_model import LinearRegression

# -------------------- Initialize Mediapipe --------------------

def predict_Height(pixel):
    df = pd.read_csv("pixel_height_dataset.csv")

    X = df["pixel_height"].values.reshape(-1,1)  # features
    y = df["real_height_m"].values               # target

    # Train linear regression
    reg = LinearRegression()
    reg.fit(X, y)

    # Predict height for new pixel measurement
    new_px = pixel
    predicted_height = reg.predict([[new_px]])
    print(f"Estimated height: {predicted_height[0]:.2f} m")
    return predicted_height[0]

def main():

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=True)
    mp_drawing = mp.solutions.drawing_utils

    # -------------------- Load Image --------------------
    img_path = "akshay.jpg"  # replace with your image path
    image = cv2.imread(img_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # -------------------- Pose Detection --------------------
    results = pose.process(image_rgb)

    if results.pose_landmarks:
        # Draw landmarks on the image
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
        )

        # Get head and foot coordinates
        landmarks = results.pose_landmarks.landmark
        # Head = landmark 0 (nose) or 1 (left eye inner)
        # Feet = landmark 27 (left ankle), 28 (right ankle)
        head_y = min(landmarks[0].y, landmarks[1].y)  # top-most point
        left_ankle_y = landmarks[27].y
        right_ankle_y = landmarks[28].y
        foot_y = max(left_ankle_y, right_ankle_y)  # bottom-most point

        # Image height in pixels
        img_height = image.shape[0]

        # Convert normalized y to pixels
        head_pixel = head_y * img_height
        foot_pixel = foot_y * img_height

        # Height in pixels
        height_px = foot_pixel - head_pixel
        height_m=predict_Height(height_px)
        print(f"Estimated height in image (pixels): {height_m:.2f}")

        # Optional: display
        cv2.putText(image, f"Height (meter): {height_m:.2f}", (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    else:
        print("No pose detected!")

    # Show result
    cv2.imshow("Pose Height Estimation", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__=="__main__":
    main()
