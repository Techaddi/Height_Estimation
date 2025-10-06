import cv2
import mediapipe as mp
import pandas as pd
from sklearn.linear_model import LinearRegression

# -------------------- Initialize Mediapipe --------------------

def predict_Height(norm_height):
    df = pd.read_csv("normalized_height_dataset.csv")
    
    X = df["normalized_height"].values.reshape(-1,1)  # features
    y = df["real_height_m"].values                   # target
    
    reg = LinearRegression()
    reg.fit(X, y)
    
    predicted_height = reg.predict([[norm_height]])
    print(f"Estimated height: {predicted_height[0]:.2f} m")
    return predicted_height[0]

def main():
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=True)
    mp_drawing = mp.solutions.drawing_utils

    # Load image
    img_path = "shushant.jpg"
    image = cv2.imread(img_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = pose.process(image_rgb)

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
        )

        landmarks = results.pose_landmarks.landmark
        head_y = min(landmarks[0].y, landmarks[1].y)
        left_ankle_y = landmarks[27].y
        right_ankle_y = landmarks[28].y
        foot_y = max(left_ankle_y, right_ankle_y)

        norm_height = foot_y - head_y

        height_m = predict_Height(norm_height)
        print(f"Estimated height in image: {height_m:.2f} m")

        cv2.putText(image, f"Height (m): {height_m:.2f}", (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    else:
        print("No pose detected!")

    cv2.imshow("Pose Height Estimation", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__=="__main__":
    main()
