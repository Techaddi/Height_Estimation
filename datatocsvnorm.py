import cv2
import mediapipe as mp
import csv

# Initialize Mediapipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True)

# List of images and known heights (in meters)
images = ["imageh.jpg", "akshay.jpg", "sunil.jpg"]
real_heights = [1.55, 1.80, 1.75]  # meters

data = []

for img_path, real_h in zip(images, real_heights):
    image = cv2.imread(img_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        head_y = min(landmarks[0].y, landmarks[1].y)
        left_ankle_y = landmarks[27].y
        right_ankle_y = landmarks[28].y
        foot_y = max(left_ankle_y, right_ankle_y)

        norm_height = foot_y - head_y
        data.append([norm_height, real_h])
    else:
        print(f"No pose detected in {img_path}")

# Write CSV
with open("normalized_height_dataset.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["normalized_height","real_height_m"])
    writer.writerows(data)

print("✅ CSV created: normalized_height_dataset.csv")
