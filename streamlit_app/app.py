import os
import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel

st.title('Urdu Podcast Emotion Detector')
st.write('Upload the CSV of a transcribed podcast episode. It needs the columns **start_s** and **transcript**.')


# load the models only once (streamlit keeps them in the cache)
@st.cache_resource
def load_models():
    # the model file is in the same folder as app.py
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'emotion_model.pt')
    ckpt = torch.load(model_path, map_location='cpu')
    tokenizer = AutoTokenizer.from_pretrained(ckpt['encoder_name'])
    encoder = AutoModel.from_pretrained(ckpt['encoder_name'])
    encoder.eval()
    d = ckpt['mean'].shape[0]
    n_classes = len(ckpt['classes'])
    if ckpt['model_type'] == 'linear':
        model = nn.Linear(d, n_classes)
    else:
        model = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n_classes))
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return ckpt, tokenizer, encoder, model


# same embedding as in the notebook (mean pooling or first token)
def embed(texts, bar):
    out_list = []
    for i in range(0, len(texts), 16):
        enc = tokenizer(texts[i:i + 16], padding=True, truncation=True, max_length=256, return_tensors='pt')
        with torch.no_grad():
            out = encoder(**enc).last_hidden_state
        if ckpt['pooling'] == 'cls':
            emb = out[:, 0]
        else:
            mask = enc['attention_mask'].unsqueeze(-1).float()
            emb = (out * mask).sum(1) / mask.sum(1)
        out_list.append(emb.numpy())
        bar.progress(min((i + 16) / len(texts), 1.0), text='Predicting clip ' + str(min(i + 16, len(texts))) + ' of ' + str(len(texts)))
    return np.concatenate(out_list)


with st.spinner('Loading the model (only the first time)...'):
    ckpt, tokenizer, encoder, model = load_models()
classes = ckpt['classes']

file = st.file_uploader('Podcast CSV', type='csv')

if file is not None:
    df = pd.read_csv(file)

    # check the columns
    missing = [c for c in ['start_s', 'transcript'] if c not in df.columns]
    if len(missing) > 0:
        st.error('The CSV is missing the column(s): ' + ', '.join(missing) + '. It needs both start_s and transcript.')
        st.stop()

    df['start_s'] = pd.to_numeric(df['start_s'], errors='coerce')
    df = df.dropna(subset=['start_s']).sort_values('start_s').reset_index(drop=True)
    if len(df) == 0:
        st.error('The CSV has no clips with a valid start_s.')
        st.stop()

    texts = df['transcript'].fillna('').astype(str).tolist()
    st.write('Number of clips:', len(df))

    bar = st.progress(0.0, text='Starting...')
    X = embed(texts, bar)
    X = (X - ckpt['mean'].numpy()) / ckpt['std'].numpy()
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor(X, dtype=torch.float32)), dim=1).numpy()
    bar.progress(1.0, text='Done')

    df['predicted_emotion'] = [classes[i] for i in prob.argmax(1)]
    df['confidence'] = prob.max(1).round(3)
    df['minute'] = (df['start_s'] / 60).round(2)

    # 1. table
    st.subheader('Predicted emotion for every clip')
    result = df[['minute', 'start_s', 'transcript', 'predicted_emotion', 'confidence']]
    st.dataframe(result)
    st.download_button('Download predictions as CSV', result.to_csv(index=False).encode('utf-8-sig'),
                       'predictions.csv', 'text/csv')

    # 2. trend graph: share of each emotion in each 5 minute bin
    st.subheader('Emotion trends (share of each emotion in each 5-minute bin)')
    df['bin'] = (df['start_s'] // 300).astype(int) * 5
    share = pd.crosstab(df['bin'], df['predicted_emotion'], normalize='index')
    fig, ax = plt.subplots(figsize=(10, 4))
    for emo in share.columns:
        ax.plot(share.index, share[emo], marker='o', label=emo)
    ax.set_xlabel('minute of the episode (start of the 5-minute bin)')
    ax.set_ylabel('share of clips')
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc='upper left')
    plt.tight_layout()
    st.pyplot(fig)

    # 3. timeline: one dot per clip
    st.subheader('Emotion timeline (one dot per clip)')
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    y = [classes.index(e) for e in df['predicted_emotion']]
    ax2.scatter(df['minute'], y, c=y, cmap='tab20', s=20)
    ax2.set_yticks(range(len(classes)))
    ax2.set_yticklabels(classes)
    ax2.set_xlabel('minute of the episode')
    plt.tight_layout()
    st.pyplot(fig2)
