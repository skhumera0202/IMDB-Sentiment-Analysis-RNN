
# 🎬 CineSense – IMDB Movie Review Sentiment Analysis using Simple RNN

CineSense is a deep learning project that predicts whether a movie review expresses positive or negative sentiment.

The application uses a **Simple Recurrent Neural Network (Simple RNN)** trained on the IMDB movie review dataset and provides an interactive interface built with Streamlit.

## 🌟 Project Overview

Understanding customer opinions is important in the entertainment industry. CineSense explores how deep learning can be used to classify movie reviews based on their sentiment.

Users can enter a movie review and receive a prediction indicating whether the review is positive or negative.

## ✨ Features

- Positive and negative movie review classification.
- Simple RNN architecture with an Embedding layer.
- Text preprocessing and sequence padding.
- Model training with Early Stopping.
- Prediction using a saved trained model.
- Interactive Streamlit web application.
- Model score displayed with each prediction.

## 🧠 Model Architecture

The project uses a Simple Recurrent Neural Network.

**Architecture:**

1. Input Layer
2. Embedding Layer
3. Simple RNN Layer
4. Dense Output Layer with Sigmoid Activation

### Model Configuration

| Parameter | Value |
|---|---|
| Vocabulary Size | 10,000 |
| Maximum Sequence Length | 500 |
| Embedding Dimension | 128 |
| RNN Units | 128 |
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Batch Size | 32 |
| Maximum Epochs | 10 |

Early Stopping is used to monitor validation loss and restore the best model weights.

## 📊 Dataset

The project uses the IMDB Movie Reviews dataset available through TensorFlow Keras.

- Training reviews: 25,000
- Testing reviews: 25,000
- Classification: Binary sentiment
- Positive label: 1
- Negative label: 0

## 📈 Model Performance

The trained Simple RNN achieved the following test results:

| Metric | Result |
|---|---:|
| Test Loss | 0.3965 |
| Test Accuracy | 83.17% |

These results represent the model's performance on the test dataset.

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Scikit-learn
- Streamlit
- Git and GitHub

## 📂 Project Structure

```text
IMDB-Sentiment-Analysis-RNN/
│
├── data/
│   └── README.md
│
├── models/
│   ├── .gitkeep
│   └── imdb_sentiment_rnn.keras
│
├── src/
│   ├── __init__.py
│   ├── model.py
│   └── prediction.py
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/skhumera0202/IMDB-Sentiment-Analysis-RNN.git
```

### 2. Navigate to the Project

```bash
cd IMDB-Sentiment-Analysis-RNN
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🚀 Run the Project

### Train the Model

```bash
python train.py
```

The trained model will be saved in:

```text
models/imdb_sentiment_rnn.keras
```

### Launch the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to use CineSense.

## 🖥️ Application Preview

Screenshots of the CineSense application will be added here.

<!-- Add screenshots here after capturing your application -->

## 📚 Key Learnings

Through this project, I explored:

- Working with the IMDB movie review dataset.
- Text preprocessing and sequence padding.
- Word Embedding in deep learning.
- Building and training a Simple RNN.
- Understanding validation loss and Early Stopping.
- Saving and loading trained TensorFlow models.
- Integrating a deep learning model with Streamlit.

## 🔮 Future Improvements

- Experiment with LSTM and GRU architectures.
- Improve model performance.
- Add more detailed prediction visualizations.
- Deploy the application online.

## 👩‍💻 Author

**Humera Shaikh**

- GitHub: [skhumera0202](https://github.com/skhumera0202)

---

⭐ If you find this project interesting, feel free to explore the repository!
