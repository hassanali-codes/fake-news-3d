Fake News Detection: three approaches

Hassan Ali (24108161), Machine Learning Theory, SZABIST University Karachi

Links
Models: https://huggingface.co/Hassanali-codes/fake-news-3models
API (Hugging Face Space): https://huggingface.co/spaces/Hasan-13/fake-news-api
Live website: [https://hassanali-codes.github.io/fake-news-3d/](https://hassanali-codes.github.io/fake-news-3d/)
Files
index.html: Three.js frontend
fake_news_training.ipynb: training and evaluation
space/: Gradio API (app.py, requirements.txt, README.md)
How to run
Training: open the notebook in Google Colab, select a T4 GPU and Run all. The final Google Drive cell is optional.
API: cd space, pip install -r requirements.txt gradio==5.49.1, python app.py
Website: python -m http.server 8000, open http://localhost:8000. For a local API, set "API address" on the page to http://127.0.0.1:7860
Results (2,000 WELFake test articles)
Model	Accuracy	F1	CPU ms	Size MB
BERT + BiLSTM	98.85%	98.73%	514.5	441.7
FastText + CNN-LSTM	90.40%	89.60%	3.9	13.0
Enhanced BERT	98.90%	98.79%	505.2	438.8

The models are adaptations of the methods below, not the authors' code.

Credits
Al-Quayed et al., IEEE Access 2024, doi:10.1109/ACCESS.2024.3476432
Hashmi et al., IEEE Access 2024, doi:10.1109/ACCESS.2024.3381038
Oad et al., IEEE Access 2024, doi:10.1109/ACCESS.2024.3491376
Data: WELFake (Verma et al., 2021). Base model: bert-base-uncased (Devlin et al.)
Libraries: PyTorch, Transformers, Hugging Face Hub, Gensim, scikit-learn, pandas, NumPy, KaggleHub, Gradio, Three.js
