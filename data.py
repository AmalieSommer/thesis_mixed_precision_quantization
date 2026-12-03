import librosa
import torch
from torch.nn.utils.rnn import pad_sequence
import os
import pandas as pd
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, dataset_dir, target_sr=16000):
        self.dataset_dir = dataset_dir
        self.target_sr = target_sr

    def load_annotations(self, annotations_path):
        self.annotations = pd.read_json(annotations_path, lines=True)


    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        audio_path = os.path.join(self.dataset_dir, self.annotations.loc[idx, 'audio'])
        annotations = self.annotations.iloc[idx,:].to_dict()
        audio, sr = librosa.load(path=audio_path, sr=self.target_sr)
        return audio, sr, annotations


def read_data(path: str):
    df = pd.read_json(path_or_buf=path, lines=True)
    return df


def custom_collate_fn(data):
    inputs = [torch.tensor(d[0]) for d in data]
    inputs = pad_sequence(inputs, batch_first=True)
    ids = [d[2]['uid'] for d in data]
    texts = [d[2]['text'] for d in data]
    print(f'Shape of padded data: {inputs.shape}')
    return {
        'inputs': inputs,
        'ids': ids,
        'texts': texts
     }