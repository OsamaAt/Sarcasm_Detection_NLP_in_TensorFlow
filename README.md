🧠 Sarcasm Detection using TensorFlow

This project is a Natural Language Processing (NLP) model that detects sarcasm in news headlines. It uses a neural network built with TensorFlow and trained on a labeled sarcasm dataset.

📂 Dataset

The dataset used is a JSON file containing news headlines labeled as sarcastic or not.
Each record has the following format:

{
  "headline": "thirtysomething scientists unveil doomsday clock of hair loss",
  "is_sarcastic": 1,
  "article_link": "https://www.huffpost.com/..."
}

⚙️ Workflow

Data Loading & Preprocessing

Loaded sarcasm data from a JSON file.

Extracted headlines and labels into separate lists.

Split data into training (20,000 samples) and test sets.

Text Vectorization

Used TextVectorization to tokenize and pad sequences.

Vocabulary size = 10,000

Maximum sequence length = 32

Model Architecture

model = tf.keras.Sequential([
    tf.keras.Input(shape=(MAX_LENGTH,)),
    tf.keras.layers.Embedding(VOCAB_SIZE, EMBEDDING_DIM),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(24, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])


Embedding Layer: Learns word representations.

GlobalAveragePooling1D: Compresses sequence dimension.

Dense Layers: Perform classification using learned features.

Training Details

Loss function: binary_crossentropy

Optimizer: adam

Epochs: 30

Batch size: 32

Evaluation & Visualization

Trained and validated the model using TensorFlow Datasets.

Plotted accuracy and loss graphs using Matplotlib.

Word Embedding Visualization

Extracted word embeddings and saved them in vecs.tsv and meta.tsv files.

These files can be visualized using TensorFlow Embedding Projector.

📊 Results

The model achieved high accuracy in detecting sarcastic headlines.

The performance can be improved by experimenting with RNNs or LSTMs.

🚀 Requirements

Python 3.8+

TensorFlow

NumPy

Matplotlib

Install dependencies:

pip install tensorflow numpy matplotlib

🧩 Future Work

Use Bidirectional LSTMs or GRU layers for better context understanding.

Apply pretrained embeddings (like GloVe or Word2Vec).

Build a small web demo to classify new text inputs.

📁 Files
File	Description
sarcasm.json	Dataset file
main.py	Main training script
vecs.tsv	Word embeddings
meta.tsv	Vocabulary metadata
🧠 Author

Osama Al Attar
