"""Datasets of the paper. Every item is a dict {'image': input, 'label': class index}.

Datasets without official splits are split at random with seed = trial index (config.split), so
each of the five trials uses a different train/validation/test split.
"""
import csv
import glob
import math
import os
import random
from abc import ABC, abstractmethod
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


def print_sizes(x_train, x_val, x_test):
    print(f'size(X_train)={len(x_train)}, size(X_val)={len(x_val)}, size(X_test)={len(x_test)}')


class OrdinalDataset(Dataset, ABC):
    def __init__(self, config, transform, task, data_splits):
        self.config = config
        self.transform = transform
        self.task = task
        self.data_splits = data_splits

    @abstractmethod
    def get_labels(self):
        pass


class ImageListDataset(OrdinalDataset):
    """Images given as a list of paths with one label each."""

    def __init__(self, config, transform, task, data_splits):
        super().__init__(config, transform, task, data_splits)
        self.X, self.Y = data_splits[task]

    def get_labels(self):
        return np.array(self.Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        image = Image.open(self.X[idx]).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return {'image': image, 'label': self.Y[idx]}


class AdienceDataset(OrdinalDataset):
    """Adience age groups (8 classes) with the five official cross-validation folds."""

    def __init__(self, config, transform, task, data_splits):
        super().__init__(config, transform, task, data_splits)
        self.folds_dir = config.folds_dir
        self.images_dir = config.data_root
        self.fold = config.fold
        self.XY = self.read_from_txt_file()

    def get_labels(self):
        return np.array([t[1] for t in self.XY])

    def __len__(self):
        return len(self.XY)

    def read_from_txt_file(self):
        txt_file = os.path.abspath(f'{self.folds_dir}/test_fold_is_{self.fold}/age_{self.task}.txt')
        data = []
        with open(txt_file) as f:
            for line in f.readlines():
                image_file, label = line.split()
                data.append((image_file, int(label)))
        return data

    def __getitem__(self, idx):
        img_name, label = self.XY[idx]
        image = Image.open(os.path.abspath(self.images_dir + '/' + img_name))
        if self.transform:
            image = self.transform(image)
        return {'image': image, 'label': label}


class FGNETDataset(ImageListDataset):
    """FG-NET age by decade (age // 10), 100 validation and 100 test images."""

    @staticmethod
    def split_dataset(root_dir, seed=0):
        imgs = sorted(glob.glob(f"{root_dir}/images/*.JPG"))
        Y = []
        for f in imgs:
            # file names look like 001A02.JPG (subject 001, age 2), some with a suffix letter (001A43a.JPG)
            age = os.path.basename(f).split('A')[1].split('.')[0]
            try:
                age = int(age)
            except ValueError:
                age = int(''.join(age[:-1]))
            Y.append(math.floor(age / 10))
        X_train, X_test, Y_train, Y_test = train_test_split(imgs, Y, test_size=100, random_state=seed)
        X_train, X_val, Y_train, Y_val = train_test_split(X_train, Y_train, test_size=100, random_state=seed)
        print_sizes(X_train, X_val, X_test)
        return {'train': (X_train, Y_train), 'val': (X_val, Y_val), 'test': (X_test, Y_test)}


class AAFDataset(ImageListDataset):
    """All-Age-Faces, ages 2-80 in 6 groups of 13 years."""

    @staticmethod
    def split_dataset(root_dir, seed=0):
        np.random.seed(seed)
        random.seed(seed)
        x = sorted(glob.glob(f'{root_dir}/*.jpg'))
        y = [AAFDataset.img_path_to_class(f) for f in x]
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=2665, random_state=seed)
        x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=1599, random_state=seed)
        print_sizes(x_train, x_val, x_test)
        return {'train': (x_train, y_train), 'val': (x_val, y_val), 'test': (x_test, y_test)}

    @staticmethod
    def img_path_to_class(img_path):
        age = int(os.path.basename(img_path)[-6:-4])  # file names end with the age, e.g. 00001A02.jpg
        for label, max_age in enumerate([15, 28, 41, 54, 67, 80]):
            if age <= max_age:
                return label


class SCUTFBPDataset(ImageListDataset):
    """SCUT-FBP5500 facial beauty, mean scores 1-5 in 8 bins of width 0.5."""

    @staticmethod
    def split_dataset(root_dir, seed=0):
        np.random.seed(seed)
        random.seed(seed)
        img_to_class = SCUTFBPDataset.labels_file_to_dict(f'{root_dir}/train_test_files/All_labels.txt')
        x = sorted(glob.glob(f'{root_dir}/Images/*.jpg'))
        y = [img_to_class[os.path.basename(f)] for f in x]
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=900, random_state=seed)
        x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=350, random_state=seed)
        print_sizes(x_train, x_val, x_test)
        return {'train': (x_train, y_train), 'val': (x_val, y_val), 'test': (x_test, y_test)}

    @staticmethod
    def labels_file_to_dict(labels_file_path):
        img_to_class = {}
        with open(labels_file_path, 'r') as file:
            for line in file:
                parts = line.strip().split()
                img_to_class[parts[0]] = int((float(parts[1]) - 1) // 0.5)
        return img_to_class


class EVADataset(ImageListDataset):
    """EVA image aesthetics, mean vote score in 5 classes."""

    @staticmethod
    def split_dataset(root_dir, seed=0):
        np.random.seed(seed)
        random.seed(seed)
        img_to_class = EVADataset.csv_to_dict(f'{root_dir}/data/votes.csv')
        x = sorted(glob.glob(f'{root_dir}/images/EVA_together/*.jpg'))
        y = [img_to_class[os.path.basename(f).replace(".jpg", "")] for f in x]
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.15, random_state=seed)
        x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.15, random_state=seed)
        print_sizes(x_train, x_val, x_test)
        return {'train': (x_train, y_train), 'val': (x_val, y_val), 'test': (x_test, y_test)}

    @staticmethod
    def csv_to_dict(csv_file):
        scores_dict = defaultdict(list)
        with open(csv_file, mode='r') as file:
            csv_reader = csv.reader(file, delimiter='=')
            next(csv_reader)  # header
            for row in csv_reader:
                scores_dict[row[0]].append(float(row[2]))

        def get_class(avg_score):
            for label, max_score in enumerate([4.5, 5.5, 6.5, 7.5]):
                if avg_score <= max_score:
                    return label
            return 4

        return {image_id: get_class(sum(scores) / len(scores)) for image_id, scores in scores_dict.items()}


class MedMNISTOrdinal(OrdinalDataset):
    """Wraps a MedMNIST split (e.g. RetinaMNIST, 5 classes), loaded with its own transforms."""

    def __init__(self, config, transform, task, data_splits):
        super().__init__(config, transform, task, data_splits)
        self.dataset = data_splits[task]

    def get_labels(self):
        return self.dataset.labels

    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        return {'image': x, 'label': y.squeeze()}

    def __len__(self):
        return len(self.dataset)


class FiremanTabularDataset(Dataset):
    """Fireman-UDE tabular data (10 features, 16 classes), the balanced splits of the CORN repository."""

    def __init__(self, config, transforms, task, data_splits):
        super().__init__()
        self.X, self.Y = data_splits[task]

    def get_labels(self):
        return self.Y.numpy()

    def __len__(self):
        return len(self.X)

    @staticmethod
    def split_dataset(data_root):
        feature_list = [f'V{i}' for i in range(1, 11)]
        splits = {}
        for task, name in [('train', 'train'), ('val', 'valid'), ('test', 'test')]:
            df = pd.read_csv(f"{data_root}/fireman_example_balanced_{name}.csv")
            splits[task] = (torch.from_numpy(df[feature_list].values).float(),
                            torch.from_numpy(df['response'].values).long())
        print_sizes(splits['train'][0], splits['val'][0], splits['test'][0])
        return splits

    def __getitem__(self, idx):
        return {'image': self.X[idx], 'label': self.Y[idx]}
