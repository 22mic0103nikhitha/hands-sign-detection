import os
import pickle
import cv2
import mediapipe as mp

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.5)

# Define data directory
DATA_DIR = './asl_dataset'

# Initialize lists to store data and labels
data = []
labels = []

# Iterate over each letter's folder in sorted order
for letter in sorted(os.listdir(DATA_DIR)):
    letter_dir = os.path.join(DATA_DIR, letter)
    if os.path.isdir(letter_dir):
        print(f"Processing letter: {letter}")
        for img_name in os.listdir(letter_dir):
            img_path = os.path.join(letter_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: Unable to read image {img_path}")
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Extract x and y coordinates
                    x_ = [landmark.x for landmark in hand_landmarks.landmark]
                    y_ = [landmark.y for landmark in hand_landmarks.landmark]
                    # Normalize coordinates by subtracting the minimum values
                    x_min = min(x_)
                    y_min = min(y_)
                    data_aux = []
                    for x, y in zip(x_, y_):
                        data_aux.append(x - x_min)
                        data_aux.append(y - y_min)
                    # Append normalized data and corresponding label
                    data.append(data_aux)
                    labels.append(letter)
            else:
                print(f"No hands detected in {img_path}")

# Save the processed data to a pickle file
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

# Clean up MediaPipe resources
hands.close()

print("Data processing complete. Saved to data.pickle")