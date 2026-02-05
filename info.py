import pickle
import cv2
import mediapipe as mp
import numpy as np
import skfuzzy as fuzz

# Load the trained fuzzy model from the pickle file
with open('model.p', 'rb') as f:
    fuzzy_rules = pickle.load(f)

# Initialize video capture from webcam
cap = cv2.VideoCapture(0)

# Set up MediaPipe hand detection
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

# Define fuzzy sets for x and y coordinates of hand landmarks
distances = np.arange(0, 1.1, 0.1)
close = fuzz.trimf(distances, [0, 0, 0.5])  # Close range
medium = fuzz.trimf(distances, [0, 0.5, 1])  # Medium range
far = fuzz.trimf(distances, [0.5, 1, 1])  # Far range

# Function to normalize the hand landmarks
def normalize_landmarks(landmarks, W, H):
    x_vals = []
    y_vals = []
    for i in range(len(landmarks)):
        x_vals.append(landmarks[i].x * W)
        y_vals.append(landmarks[i].y * H)
    return x_vals, y_vals

# Function to calculate fuzzy membership degrees for the hand landmarks
def fuzzy_membership(x_vals, y_vals):
    fuzzy_degrees = []
    for i in range(len(x_vals)):
        x_norm = x_vals[i] / max(x_vals) if max(x_vals) != 0 else 0
        y_norm = y_vals[i] / max(y_vals) if max(y_vals) != 0 else 0

        # Calculate fuzzy membership for both x and y coordinates
        x_degree = fuzz.interp_membership(distances, close, x_norm) + fuzz.interp_membership(distances, medium, x_norm) + fuzz.interp_membership(distances, far, x_norm)
        y_degree = fuzz.interp_membership(distances, close, y_norm) + fuzz.interp_membership(distances, medium, y_norm) + fuzz.interp_membership(distances, far, y_norm)

        fuzzy_degrees.append(x_degree)
        fuzzy_degrees.append(y_degree)
    
    return fuzzy_degrees

# Function to predict gesture based on fuzzy logic
def predict_gesture(fuzzy_degrees):
    max_degree = 0
    predicted_label = -1

    # Compare fuzzy degrees with the rules in the model to find the closest match
    for label, rules in fuzzy_rules.items():
        for rule in rules:
            # Calculate the similarity between the fuzzy degrees and the rule
            similarity = np.dot(fuzzy_degrees, rule)  # Simple dot product for similarity
            if similarity > max_degree:
                max_degree = similarity
                predicted_label = label

    return predicted_label

# Start capturing video
while True:
    # Capture a frame from the webcam
    ret, frame = cap.read()
    H, W, _ = frame.shape

    # Convert the frame to RGB for MediaPipe processing
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame to detect hands and landmarks
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the landmarks and connections on the frame
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

            # Normalize the landmarks and calculate fuzzy degrees
            x_vals, y_vals = normalize_landmarks(hand_landmarks.landmark, W, H)
            fuzzy_degrees = fuzzy_membership(x_vals, y_vals)

            # Predict the gesture based on the fuzzy degrees
            predicted_label = predict_gesture(fuzzy_degrees)

            # Map the predicted label to a letter (A to I)
            if predicted_label != -1:
                predicted_gesture = chr(predicted_label + ord('A'))
            else:
                predicted_gesture = "Unknown"

            # Display the predicted gesture on the frame
            cv2.putText(frame, predicted_gesture, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_AA)

    # Show the frame with the predicted gesture
    cv2.imshow('Hand Gesture Recognition', frame)

    # Break the loop when the 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close the OpenCV windows
cap.release()
cv2.destroyAllWindows()
