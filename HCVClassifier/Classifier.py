import sys
sys.path.append("../")
import torchaudio
import torch
from torchaudio.prototype.pipelines import VGGISH
from moviepy.editor import VideoFileClip
import tensorflow as tf
import numpy as np
import os
sys.path.append("./feature_extractor/feature_extractor")
sys.path.append("./tent")
from feature_extractor_image import ImageFeatureExtractor #, extract_image_features
from feature_extractor_audio import AudioFeatureExtractor #, extract_audio_features
from models import MLPCE
from utils.tools import from_sequence_to_single_features
from tent import Tent
from concurrent.futures import ThreadPoolExecutor, as_completed

PARAMS_PATH = "./feature_extractor/parameter"
TEMP_PATH = "./temp"
CHECKPOINT = f"{PARAMS_PATH}/vggish_model.ckpt"
PCA_PARAMS = f"{PARAMS_PATH}/vggish_pca_params.npz"

# video_path = './temp/target_video.mp4'

import argparse

parser = argparse.ArgumentParser(description='Sensitive Conetent Classification!!')

# data loader
parser.add_argument('--root_path', type=str, default='./dataset/', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='Sensitive Content Dataset', help='data folder name')
parser.add_argument('--featuresTo', type=str, default='M',
                    help='input feature type, options:[M, S]; M:B*T*D, S:B*D')
parser.add_argument('--target', type=str, default='bi', help='target feature in bi or micro task')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

# classification task
parser.add_argument('--seq_len', type=int, default=1, help='input sequence length')
parser.add_argument('--pred_len', type=int, default=1, help='prediction sequence length')

# model
parser.add_argument('--channel', type=int, default=7, help='num of channel')
parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
parser.add_argument('--layers', type=int, default=2, help='num of layers')
parser.add_argument('--embed', type=str, default='timeF', help='time features encoding, options:[timeF, fixed, learned]')

# Formers 
parser.add_argument('--enc_in', type=int, default=5760, help='encoder input size') # DLinear with --individual, use this hyperparameter as the number of channels
parser.add_argument('--dec_in', type=int, default=5760, help='decoder input size')
parser.add_argument('--c_out', type=int, default=5, help='output size')
parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
parser.add_argument('--activation', type=str, default='mish', help='activation')
parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')

# Linear
parser.add_argument('--d_linear1', type=int, default=3072, help='dimension of model')
parser.add_argument('--d_linear2', type=int, default=3072, help='dimension of model')

# GPU
parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
parser.add_argument('--gpu', type=int, default=0, help='gpu')
parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

args = parser.parse_args()

class Classifier:
    def __init__(self):
        """
        MyClass의 초기화 메서드입니다.
        
        Args:
            arg1: 첫 번째 인자 설명
            arg2: 두 번째 인자 설명
        """
        self.model_dict = MLPCE.Model(args).float()

        checkpoint = torch.load('./checkpoints/SensitiveContentInVideo_rank5_MLPCE_0005/MLPCE_Sensitive Content Dataset/non_sequential_train_val_batches/_ftM_bs512_sl1_pl1_dm512_dff2048_1dl3072_2dl3072_ebtimeF_0/checkpoint.pth', map_location='cpu')
        self.model_dict.load_state_dict(checkpoint)
        self.featVExtractor = ImageFeatureExtractor(which_gpu=0)
        self.featAExtractor = AudioFeatureExtractor(CHECKPOINT, PCA_PARAMS, which_gpu=0)

        self.isSensitivDict={
            'ALL': 0,
            '12+': 1,
            '15+': 2,
            'porn': 3,
            'gore': 4,
        }
        
        self.extract_audio_features = self.featAExtractor.extract_audio_features
        self.extract_image_features = self.featVExtractor.extract_image_features
        

    def classify(self, video_path):
        # featV = self.extract_image_features(video_path)
        # if not self.extract_and_save_wav(video_path, TEMP_PATH):
        #     no_audio = True  # we set the audio features as 128 zeroed features
        #     featA = np.zeros((len(featV), 128))
        # else:
        #     featA = self.extract_audio_features(wav_file=os.path.join(TEMP_PATH, "audio.wav"))

        audio_extracted = self.extract_and_save_wav(video_path, TEMP_PATH)

        with ThreadPoolExecutor() as executor:
            future_image_features = executor.submit(self.extract_image_features, video_path)
            if audio_extracted:
                wav_file_path = os.path.join(TEMP_PATH, "audio.wav")
                future_audio_features = executor.submit(self.extract_audio_features, wav_file_path)
            else:
                future_audio_features = None

        try:
            featV = future_image_features.result()
        except Exception as e:
            print(f'Error extracting video features: {e}')
            featV = np.array([])  # 비어있는 배열로 처리

        if future_audio_features:
            try:
                featA = future_audio_features.result()
            except Exception as e:
                print(f'Error extracting audio features: {e}')
                featA = np.zeros((len(featV), 128))  # 오디오 피처 추출 실패 시 0으로 채움
        else:
            featA = np.zeros((len(featV), 128))  # 오디오 없는 경우 0으로 채움

        featV = np.array(featV)
        featA = np.array(featA)
        
        # print(featV.shape)
        # print(featA.shape)
        
        if len(featV) == 0 or len(featV) == 0:
            print('Error extracting features. One of the medias is empty.')        

        if featA.shape[0] > featV.shape[0]:
            audio_image_diff = featA.shape[0] - featV.shape[0]
            print(f'Correcting samples by dropping {audio_image_diff} samples of audio!')
            featA = featA[:-audio_image_diff]
        if featA.shape[0] < featV.shape[0]:
            audio_image_diff = featV.shape[0] - featA.shape[0]
            print(f'Correcting samples by dropping {audio_image_diff} samples of imaging!')
            featV = featV[audio_image_diff:]

        # aggregating audio and video
        try:
            feat = np.hstack((featV, featA))
        except Exception as e:
            print(f'featV shape:{featV.shape}')
            print(f'featA shape:{featA.shape}')
            print(e)
            quit('Error matching shapes!')
        
        # feat = np.hstack((featV, featA))
        
        input = from_sequence_to_single_features(feat)
        input = torch.tensor(input).float()
        
        predict = self.model_dict.predict(input)
        print(predict)
        print(torch.nn.functional.softmax(predict))
        
        # 확률값이 가장 큰 인덱스를 찾습니다.
        max_index = torch.argmax(torch.nn.functional.softmax(predict))

        # 반환할 값 설정
        result = False if max_index == 0 else True
        
        return result
    
    # 저장되어 있는 영상으로부어 wav 파일을 추출하여 저장한다.
    def extract_and_save_wav(self, video_path, save_path):
        # VideoFileClip을 사용하여 비디오 로드
        video_clip = VideoFileClip(video_path)

        # 오디오 부분 추출
        audio_clip = video_clip.audio
        
        if not audio_clip == None:
            print("비디오 파일에 음성이 있습니다.")
            # WAV 파일로 저장   
            audio_clip.write_audiofile(os.path.join(save_path, "audio.wav"))
            return True
        else:
            print("비디오 파일에 음성이 없습니다.")
            return False