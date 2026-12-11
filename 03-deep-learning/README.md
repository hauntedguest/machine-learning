# 03 · Deep Learning

Neural networks with PyTorch, from a single neuron to CNNs, sequence models and Transformers, plus serving models with Streamlit and FastAPI.

📓 = has a notebook in this repo

## 1. Foundations

- [ ] Introduction to deep learning and its applications
- [ ] Deep learning vs statistical ML
- [ ] Neural network architectures
- [ ] Neuron, perceptron and multi-layer perceptron (MLP)
- [ ] Activation functions: sigmoid, ReLU, tanh, softmax
- [ ] PyTorch vs TensorFlow · GPUs and TPUs

## 2. PyTorch

- [ ] Installation and tensor basics
- [ ] Autograd
- [ ] Training with backpropagation
- [ ] Gradient descent: theory and PyTorch implementation
- [ ] Batch vs mini-batch vs stochastic gradient descent
- [ ] Handwritten digit classification

## 3. Training better models

- [ ] Model optimization
- [ ] Gradient descent with momentum
- [ ] Adam optimizer
- [ ] Regularization and dropout
- [ ] Batch normalization
- [ ] Hyperparameter tuning with Optuna

## 4. Computer vision

- [ ] Convolutional neural networks (CNN)
- [ ] CIFAR-10 image classification with a CNN
- [ ] Data augmentation
- [ ] Transfer learning
- [ ] Pre-trained models: ResNet, EfficientNet, MobileNet

## 5. Sequence models and Transformers

- [ ] Recurrent neural networks (RNN)
- [ ] Vanishing gradient problem
- [ ] LSTM
- [ ] Word embeddings
- [ ] Attention mechanism
- [ ] Transformer architecture
- [x] Hugging Face and BERT basics · 📓 [transformers](transformers/transformers.ipynb)
- [x] Spam classification with BERT embeddings · 📓 [Spam-Classification](Spam-Classification/bert_spam_classification.ipynb)
- [x] Next-word prediction with GPT-2 · 📓 [Next-Word-Prediction](Next-Word-Prediction/gpt2_next_word_prediction.ipynb)

### Key takeaways

- `BertModel` returns one 768-dimensional vector per token (`last_hidden_state`, shape `[1, 12, 768]` for a 12-token sentence) plus one `pooler_output` vector for the whole sentence (`[1, 768]`).
- A frozen pre-trained BERT is a strong feature extractor: feeding the `[CLS]` embedding into a small classifier head (Linear 768 → 256, ReLU, dropout, Linear → 1, sigmoid) reached **0.97** validation accuracy on spam SMS after 2 epochs, training only the head.
- GPT-2 predicts the next token from the logits of the last position (shape `[1, 8, 50257]`, one score per vocabulary token). `argmax` on "Apollo 11 was the first crewed" gives " mission".
- GPT-2's tokenizer splits words into sub-word pieces (`Ap`, `ollo`, `Ġ11`, …), where `Ġ` marks a leading space.

## 6. Serving models

- [ ] Streamlit app
- [ ] FastAPI server

## Project for this module

- [ ] Car damage detection using a CNN

See [projects](../projects).
