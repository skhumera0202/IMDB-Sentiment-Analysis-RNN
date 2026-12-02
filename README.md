# 🎬 CineSense – IMDB Movie Review Sentiment Analysis using Simple RNN

**AI POWERED · MOVIE INTELLIGENCE**

CineSense is a movie review sentiment analysis application that uses a Simple Recurrent Neural Network (Simple RNN) to classify movie reviews as **Positive** or **Negative**.

The project uses the IMDB movie review dataset and provides an interactive web interface built with Streamlit, allowing users to enter their own reviews and explore the model's predictions.

---

## 🌟 Project Overview

Understanding audience opinions is important in the movie industry. CineSense demonstrates how Natural Language Processing (NLP) and Deep Learning can be used to analyze movie reviews and identify their overall sentiment.

The application takes a written movie review, preprocesses the text, and passes it to a trained Simple RNN model to predict whether the sentiment is positive or negative.

## ✨ Features

- **Sentiment Classification:** Predicts positive or negative movie review sentiment.
- **Simple RNN Model:** Uses a Recurrent Neural Network for text classification.
- **IMDB Dataset:** Trained using 25,000 movie reviews.
- **Text Preprocessing:** Converts text into sequences and applies padding.
- **Interactive Web Application:** Built using Streamlit.
- **Prediction Score:** Displays the model's score for the predicted sentiment.
- **Sample Reviews:** Allows users to try example positive and negative reviews.

## 🧠 Model Architecture

CineSense uses a Simple Recurrent Neural Network (Simple RNN).

The model architecture consists of:

1. **Input Layer:** Accepts padded review sequences.
2. **Embedding Layer:** Converts word indices into dense vector representations.
3. **Simple RNN Layer:** Learns sequential patterns in the review text.
4. **Dense Layer:** Uses sigmoid activation to produce a binary classification output.

### Model Configuration

| Parameter | Value |
|---|---|
| Vocabulary Size | 10,000 |
| Maximum Sequence Length | 500 |
| Embedding Dimension | 128 |
| RNN Units | 128 |
| Output Activation | Sigmoid |
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Batch Size | 32 |
| Maximum Epochs | 10 |
| Early Stopping | Enabled |

## 📊 Dataset

The project uses the IMDB Movie Reviews dataset available through TensorFlow Keras.

| Dataset | Number of Reviews |
|---|---:|
| Training Data | 25,000 |
| Testing Data | 25,000 |
| Total | 50,000 |

The dataset contains movie reviews labeled as positive or negative.

## 📈 Model Performance

The trained Simple RNN model was evaluated on the test dataset.

| Metric | Result |
|---|---:|
| Test Loss | 0.3965 |
| Test Accuracy | **83.17%** |

The model achieved **83.17% test accuracy** on the held-out test dataset.

## 🖥️ Application Screenshots

### 1. CineSense Home Page

The main interface where users can enter a movie review and request sentiment analysis.

![CineSense Home](screenshots/cinesense-home.png)

### 2. Positive Sentiment Prediction

Example of a movie review classified as positive.

![Positive Sentiment Prediction](screenshots/cinesense-positive.png)

### 3. Negative Sentiment Prediction

Example of a movie review classified as negative.

![Negative Sentiment Prediction](screenshots/cinesense-negative.png)

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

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
├── screenshots/
│   ├── cinesense-home.png
│   ├── cinesense-positive.png
│   └── cinesense-negative.png
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── model.py
│   └── prediction.py
│
├── .gitignore
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

Follow these steps to run CineSense locally.

### 1. Clone the Repository

```bash
git clone https://github.com/skhumera0202/IMDB-Sentiment-Analysis-RNN.git
```

### 2. Navigate to the Project Directory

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

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔍 How to Use

1. Open the CineSense application.
2. Enter a movie review in the text area or select a sample review.
3. Click the **Analyze** button.
4. View the predicted sentiment.
5. Explore the prediction score.

## 📚 Key Learnings

Through this project, I gained practical experience with:

- Understanding Simple RNN architecture.
- Working with text data for sentiment classification.
- Preprocessing text using word indexing and sequence padding.
- Building and training a deep learning model using TensorFlow and Keras.
- Evaluating a model using test data.
- Implementing early stopping during model training.
- Saving and loading trained models.
- Building an interactive application using Streamlit.
- Organizing and publishing a machine learning project using Git and GitHub.

## 🚀 Future Improvements

- Experiment with LSTM and GRU architectures.
- Compare different recurrent neural network models.
- Improve model performance through hyperparameter tuning.
- Add more detailed sentiment analysis insights.
- Explore deployment and application improvements.

## 👩‍💻 Author

**Humera Shaikh**

- GitHub: https://github.com/skhumera0202
- LinkedIn: https://www.linkedin.com/in/humerashaikh0202/

---

⭐ If you find this project interesting, feel free to explore the repository!

**CineSense – Discover the sentiment behind every movie review.**