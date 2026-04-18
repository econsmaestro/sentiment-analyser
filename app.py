import torch
import torch.nn as nn
import spacy
from flask import Flask, request, jsonify, render_template

class SentimentLSTM(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim, output_dim, n_layers, dropout):
        super(SentimentLSTM, self).__init__()
        self.embedding = nn.Embedding(input_dim, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim,
                            num_layers=n_layers, dropout=dropout,
                            batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text, text_lengths):
        embedded = self.embedding(text)
        packed_embedded = nn.utils.rnn.pack_padded_sequence(
            embedded, text_lengths, batch_first=True, enforce_sorted=False
        )
        packed_output, (hidden, cell) = self.lstm(packed_embedded)
        hidden = self.dropout(hidden[-1])
        return self.fc(hidden)

app = Flask(__name__)

MODEL_PATH = 'sentiment_model.pt'
VOCAB_PATH = 'text_vocab.pt'
LABEL_VOCAB_PATH = 'label_vocab.pt'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

TEXT_VOCAB = torch.load(VOCAB_PATH, map_location=device, weights_only=False)
LABEL_VOCAB = torch.load(LABEL_VOCAB_PATH, map_location=device, weights_only=False)

INPUT_DIM = len(TEXT_VOCAB)
EMBEDDING_DIM = 100
HIDDEN_DIM = 256
OUTPUT_DIM = 1
N_LAYERS = 2
DROPOUT = 0.5

MODEL = SentimentLSTM(INPUT_DIM, EMBEDDING_DIM, HIDDEN_DIM, OUTPUT_DIM, N_LAYERS, DROPOUT)
MODEL.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
MODEL = MODEL.to(device)
MODEL.eval()

nlp = spacy.load("en_core_web_sm")
def spacy_tokenizer(text):
    return [token.text for token in nlp.tokenizer(text)]

def predict_sentiment_flask(sentence):
    tokenized = spacy_tokenizer(sentence)
    indexed = [TEXT_VOCAB.stoi[t] for t in tokenized]
    length = [len(indexed)]
    tensor = torch.LongTensor(indexed).to(device)
    tensor = tensor.unsqueeze(0)
    length_tensor = torch.LongTensor(length)

    with torch.no_grad():
        prediction = MODEL(tensor, length_tensor.cpu()).squeeze(0)
        probability = torch.sigmoid(prediction).item()

    label = 1 if probability > 0.5 else 0
    return label, probability

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    text = data['text']
    predicted_label, probability = predict_sentiment_flask(text)
    sentiment = 'Positive' if predicted_label == 1 else 'Negative'
    return jsonify({
        'sentence': text,
        'sentiment_label': sentiment,
        'prediction_probability': probability
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
