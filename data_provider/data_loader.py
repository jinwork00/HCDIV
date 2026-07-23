import os
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import torch
import glob
import warnings
from utils.tools import from_sequence_to_single_features
import sys

warnings.filterwarnings('ignore')


"""
featuresTo : 'S' or 'M'
        'S' : binary class : 2
        'M' : multiclass : greater than 3
                
flag : 'train' or ' test' or 'val'

target : 'bi' or 'micro'
        bi : proper, improper
        micro : proper, gore, ...
"""
class Dataset_SC(Dataset):
    def __init__(self, root_path, flag='train',
                 featuresTo='M', data_path='Sensitive Content Dataset',
                 target='bi', scale=True, csv_path='dataset/dataset_index.csv'):
                
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.label_to_index = None # 레이블을 숫자로 매핑한 딕셔너리
        self.num_classes = None # 클래스 수

        self.featuresTo = featuresTo
        self.target = target
        self.scale = scale

        self.root_path = root_path
        self.data_path = data_path
        
        self.train_ratio = 0.8
        self.val_ratio = 0.1
        self.test_ratio = 0.1
        
        self.csv_path = csv_path

        # 레이블 매핑 및 클래스 수 초기화
        self.__init_labels__()

        self.__read_data__()

    def __init_labels__(self):
        if self.featuresTo == 'M':
            # 연령별 레이블 매핑
            # ALL, 

            self.age_to_index = {
                'ALL': 0,
                '12+': 1,
                '15+': 2,
                'porn': 3,
                'gore': 4,
            }

            self.label_to_index = {
                'porn_videos': 'porn', 'hard_porn': 'porn', 'gore_videos': 'gore',
                'ecchi_videos': '15+', 'MMA_videos': '15+', 'boxing_videos': '15+', 'ufc_videos': '15+',
                'yt_videos': '12+', 'anime_videos': '12+', 'animação_videos': '12+', 'animation_videos': '12+',
                'amamentacao_videos': 'ALL', 'breastfeeding_videos': 'ALL',
                'model_videos': 'ALL', 'pool_videos': 'ALL', 'gymnastics_videos': 'ALL', 'yoga_videos': 'ALL',
                'fisiculturismo_videos': 'ALL', 'pool_party_videos': 'ALL', 'surf_videos': 'ALL',
                'swimming_videos': 'ALL', 'beach_videos': 'ALL'
            }

            self.num_classes = len(set(self.age_to_index.values()))
        else:
            # 바이너리 레이블 (적절/부적절)
            self.label_to_index = {'proper': 0, 'improper': 1}
            self.num_classes = len(set(self.label_to_index.values()))

        

    def __read_data__(self):
        self.scaler = StandardScaler()
        self.f_path = os.path.join(self.root_path, self.data_path) + '/*'
        
        self.batch_filepaths = glob.glob(self.f_path)
        self.batch_filepaths.sort(key=os.path.getmtime)

        self.labels_list = []
        self.features_list = []
        self.name_list = []
        self.csv_data = pd.read_csv(self.csv_path)
        
        print(">> load dataset...")
        
        # proper : 0 , improper : 1
        error_count = 0  # 에러 카운트 변수 초기화
        count = 4
        
        for batch_filepath in tqdm(self.batch_filepaths):
            # if count <= 0:                
            #     break
            # count-=1
            with np.load(batch_filepath) as batch:
                for keys, values in batch.items():
                    parts = keys.split('_')
                    name = '_'.join(parts[1:])
                    try:
                        if self.featuresTo == 'M':
                            label_row = self.csv_data[self.csv_data['filename'] == name]
                            label = self.age_to_index[self.label_to_index[label_row['parentdir'].iloc[0]]]
                            # label = label_row['parentdir'].iloc[0] if not label_row.empty else 'unknown'
                            # label = self.label_to_index.get(label, 'unknown')
                        else:
                            label = keys.split('_')[0]
                            # label = self.label_to_index.get(label, 'unknown')

                        self.labels_list.append(label)
                        self.features_list.append(values)
                        self.name_list.append(name)
                    except Exception as e:
                        print(f"Error processing file {name} : {e}")
                        print(f"Key from npz file : {keys}")
                        print(f"Batch filepath : {batch_filepath}")
                        print(f"label_row : {label_row}")
                        print(f"label_row[parentdir] : {label_row['parentdir']}")
                        error_count += 1
        
        print(f"Total data points excluded due to errors: {error_count}")  # 에러로 인해 제외된 데이터 수 출력

        # 레이블을 원-핫 인코딩으로 변환
        self.labels_list = torch.nn.functional.one_hot(torch.tensor(self.labels_list), num_classes=self.num_classes).numpy()
        self.features_list = np.array(self.features_list)
        if self.scale:
            self.features_list = self.scaler.fit_transform(np.vstack(self.features_list))
        
        print(np.array(self.features_list).shape)  # (?, 1, ?)

        # # 데이터를 학습, 검증, 테스트 세트로 분할
        # self.train_size = int(len(self.features_list) * self.train_ratio)
        # self.val_size = int(len(self.features_list) * self.val_ratio)
        # self.test_size = len(self.features_list) - self.train_size - self.val_size

        # if self.set_type == 0:  # 훈련 세트
        #     self.labels_list = self.labels_list[:self.train_size]
        #     self.features_list = self.features_list[:self.train_size]
        #     self.name_list = self.name_list[:self.train_size]
        # elif self.set_type == 1:  # 검증 세트
        #     start = self.train_size
        #     self.labels_list = self.labels_list[start:start + self.val_size]
        #     self.features_list = self.features_list[start:start + self.val_size]
        #     self.name_list = self.name_list[start:start + self.val_size]
        # elif self.set_type == 2:  # 테스트 세트
        #     start = self.train_size + self.val_size
        #     self.labels_list = self.labels_list[start:]
        #     self.features_list = self.features_list[start:]
        #     self.name_list = self.name_list[start:]


    def get_subset(self, start, end):
        # 서브셋 데이터 반환
        subset_labels = self.labels_list[start:end]
        subset_features = self.features_list[start:end]
        subset_names = self.name_list[start:end]
        return subset_labels, subset_features


    def __getitem__(self, index):
        feature = self.features_list[index]
        label = self.labels_list[index]
        return feature, label

    def __len__(self):
        return len(self.features_list)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
    



class Dataset_Pred(Dataset):
    def __init__(self, root_path, flag='train',
                 featuresTo='M', data_path='Sensitive Content Dataset',
                 target='bi', scale=True):
                
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.featuresTo = featuresTo
        self.target = target
        self.scale = scale

        self.root_path = root_path
        self.data_path = data_path
        
        self.train_ratio = 0.6
        self.val_ratio = 0.2
        self.test_ratio = 0.2
        
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        self.f_path = os.path.join(self.root_path, self.data_path) + '/*'
            
        
        self.batch_filepaths = glob.glob(self.f_path)
        self.batch_filepaths.sort(key=os.path.getmtime)
        
        self.labels_list = []
        self.features_list = []
        self.name_list = []
        
        print(">> load dataset...")
        
        if self.featuresTo != 'M':
            for batch_filepath in tqdm(self.batch_filepaths):
                with np.load(batch_filepath) as batch:
                    for keys, values in batch.items():
                        label = keys.split('_')[0]
                        name = keys.split('_')[1]
                        self.labels_list.append(keys)
                        self.features_list.append(
                            from_sequence_to_single_features(values))
                        self.name_list.append(name)
        else:
            for batch_filepath in tqdm(self.batch_filepaths):
                with np.load(batch_filepath) as batch:
                    for keys, values in batch.items():
                        label = keys.split('_')[0]
                        name = keys.split('_')[1]
                        self.labels_list.append(keys)
                        self.features_list.append(values)
                        self.name_list.append(name)
        
        self.train_size = len(self.features_list)*self.train_ratio
        self.val_size = len(self.features_list)*self.val_ratio
        self.test_size = len(self.features_list) - self.train_size - self.val_size
                                
        if self.set_type == 0: # train
            size = self.train_size
            self.labels_list = self.labels_list[:size]
            self.features_list_list = self.features_list_list[:size]
            self.name_list = self.name_list[:size]
        elif self.set_type == 1: # test
            size = self.test_size
            self.labels_list = self.labels_list[:size]
            self.features_list_list = self.features_list_list[:size]
            self.name_list = self.name_list[:size]
        elif self.set_type == 2: # val
            size = self.val_size
            self.labels_list = self.labels_list[:size]
            self.features_list_list = self.features_list_list[:size]
            self.name_list = self.name_list[:size]



    def __getitem__(self, index):
        feature = self.features_list[index]
        label = self.labels_list[index]
        return feature, label

    def __len__(self):
        return len(self.features_list)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)