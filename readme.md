# 🧠 Digit Recognition using Machine Learning & Deep Learning

## 📌 Project Overview

This project implements a handwritten digit recognition system using both:

* Machine Learning (Logistic Regression)
* Deep Learning (Neural Network)

The objective is to compare the performance of traditional machine learning and deep learning approaches on the same dataset.

---

## 🛠️ Technologies Used

* Python
* scikit-learn
* PyTorch
* NumPy
* Matplotlib

---

## 📊 Dataset

* Digits dataset from sklearn
* 8×8 grayscale images representing digits (0–9)

---

## ⚙️ Features

* Data preprocessing and train-test splitting
* ML model training (Logistic Regression)
* DL model training (Neural Network)
* Model evaluation using accuracy
* Training loss visualization
* Prediction visualization

---

## 📈 Results

| Model                    | Accuracy |
| ------------------------ | -------- |
| Logistic Regression (ML) | 97.5%    |
| Neural Network (DL)      | 94.4%    |

---

## 🧠 Key Insight

Traditional Machine Learning outperformed Deep Learning in this case because:

* The dataset is relatively small
* Input features are simple (8×8 images)
* Deep learning models perform better on large-scale and complex datasets

---

## ▶️ How to Run

### 1. Clone the repository

```bash
git clone https://github.com/sureshashtan/digit-recognition.git
cd digit-recognition
```

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Machine Learning model

```bash
python train_ml.py
```

### 5. Run Deep Learning model

```bash
python train_dl.py
```

---

## 📸 Output Examples

* Training loss curve
* Sample predictions with actual vs predicted labels

---

## 🚀 Future Improvements

* Use CNN for better deep learning performance
* Add web interface (Flask/FastAPI)
* Use larger dataset (MNIST full)

---

## 👨‍💻 Author

Suresh Kumar M R
