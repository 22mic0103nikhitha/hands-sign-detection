# hands-sign-detection

# Hand Sign Detection Using Fuzzy Logic for American Sign Language (ASL)

## 📌 Project Overview
This project implements **American Sign Language (ASL) hand sign detection** using **computer vision** and **fuzzy logic–based classification**.  
The system captures hand gestures through a webcam, processes the images, extracts features, and classifies the corresponding ASL hand signs.

---

## 📁 Project Folder Structure

```

├── data2/                  # Dataset folder (hand sign images – class-wise)
├── data3/                  # Additional / extended dataset
├── collect_imgs.py         # Script to collect hand sign images using webcam
├── create_dataset.py       # Script to preprocess and organize dataset
├── new_dataset.py          # Script for generating updated dataset
├── train_classifier.py     # Script to train the classifier model
├── inference_classifier.py # Script to perform real-time prediction
├── inf.py                  # Supporting inference logic
├── newinf.py               # Updated inference implementation
├── info.py                 # Project / dataset configuration details
├── model.p                 # Trained model file
├── tempCodeRunnerFile.py   # Temporary file (can be ignored)

```

---

## ⚙️ Technologies Used
- **Programming Language:** Python  
- **Libraries:**
  - OpenCV – Image capture and preprocessing  
  - NumPy – Numerical computations  
  - Scikit-learn / Fuzzy Logic – Classification  
  - MediaPipe (optional) – Hand landmark detection  

---

## 🧠 Methodology
1. Capture hand images using webcam  
2. Preprocess images (resize, grayscale, normalization)  
3. Extract hand features  
4. Apply fuzzy logic rules / classifier  
5. Predict the corresponding ASL hand sign  

---

## ▶️ How to Run the Project

### Step 1: Collect Hand Images
```

python collect_imgs.py

```

### Step 2: Create Dataset
```

python create_dataset.py

```

### Step 3: Train the Classifier
```

python train_classifier.py

```

### Step 4: Run Real-Time Inference
```

python inference_classifier.py

```

---

## 🔍 Fuzzy Logic Approach
- Converts numerical hand features into linguistic variables  
- Uses fuzzy rules (IF–THEN) for classification  
- Handles uncertainty and variation in hand gestures effectively  

### Example Rule
```

IF finger_angle is High AND palm_distance is Low
THEN detected_sign is 'A'

```

---

## 📈 Applications
- Assistive technology for deaf and mute individuals  
- Human–computer interaction systems  
- Gesture-based input and control systems  

---

## 🚀 Future Enhancements
- Support for more ASL gestures  
- Improved accuracy using hybrid ML + fuzzy systems  
- Conversion of detected signs into speech output  

---

## 👩‍💻 Author
**Your Name**  
Department / College Name  

---

## 📄 License
This project is developed for **academic and educational purposes only**.
```
