# 🚗 Car vs Bike Classifier

A modern, clean, and professional **Streamlit** project using a pre-trained **Teachable Machine** TensorFlow Keras model. It classifies images into two categories: **Cars 🚗** and **Bikes 🚲**.

---

## 🌟 Features

* **Dual Input Modes:** Upload an image file or capture a direct photo using your webcam.
* **Modern SaaS UI:** Minimalist and professional design with soft shadows and rounded corners (no ugly default UI).
* **AI Powered:** Inference via TensorFlow Keras (HDF5 model).
* **Caching:** Efficient model loading using `st.cache_resource`.
* **Fully Responsive:** Tested for both mobile and desktop views.

---

## 🛠️ Tech Stack

* **Frontend:** [Streamlit](https://streamlit.io/)
* **Deep Learning:** [TensorFlow](https://www.tensorflow.org/) / [Keras](https://keras.io/)
* **Data Processing:** NumPy, OpenCV
* **Image Handling:** Pillow (PIL)
* **Configuration:** python-dotenv

---

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd vehicle-classifier
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify model files:**
   Ensure your model files are in the `model/` directory:
   * `model/keras_model.h5`
   * `model/labels.txt`

4. **Run the application:**
   ```bash
   streamlit run app.py
   ```

---

## 📁 Project Structure

```text
vehicle-classifier/
│
├── app.py              # Main Streamlit application
├── .env                # Environment configuration
├── requirements.txt    # Project dependencies
├── README.md           # Documentation
├── model/
│   ├── keras_model.h5  # Trained TM Model
│   └── labels.txt      # Class labels
│
├── utils/
│   └── predict.py      # Backend inference logic
│
└── assets/
    └── styles.css      # Custom UI styling
```

---

## 👨‍💻 Authors

* **Aymen Belghith**
* **Landry Djomo Lowe**
* **Kouamé Koffi**

---

## ⚖️ License

This project is part of the "Science des données" course - Winter 2026.
