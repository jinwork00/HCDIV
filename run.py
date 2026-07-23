import torch
import numpy as np
import random
from exp.exp_main import Exp_Main
import argparse
import time

fix_seed = 1024
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sensitive Conetent Classification!!')

    # basic config
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model', type=str, required=True, default='Affine',
                        help='model name, options: [Transformer]')
    parser.add_argument('--output_default_path', type=str, required=False, default='./SenstiveConetentresults', help='set output path')
    parser.add_argument('--output_folder_name', type=str, required=False, default='SensitiveContentInVideo', help='set output folder name')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='Sensitive Content Dataset', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./dataset/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='Sensitive Content Dataset', help='data folder name')
    parser.add_argument('--featuresTo', type=str, default='M',
                        help='input feature type, options:[M, S]; M:B*T*D, S:B*D')
    parser.add_argument('--target', type=str, default='bi', help='target feature in bi or micro task')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # classification task
    parser.add_argument('--seq_len', type=int, default=1, help='input sequence length')
    parser.add_argument('--pred_len', type=int, default=1, help='prediction sequence length')
    parser.add_argument('--individual', action='store_true', default=False, help='DLinear: a linear layer for each variate(channel) individually')
    parser.add_argument('--seg', type=int, default=20, help='prediction plot segments')

    # model
    parser.add_argument('--channel', type=int, default=7, help='num of channel')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--layers', type=int, default=2, help='num of layers')
    parser.add_argument('--embed', type=str, default='timeF', help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')
    parser.add_argument('--rev', action='store_true', help='whether to apply RevIN')
    # parser.add_argument('--drop', type=float, default=0.1, help='dropout ratio')
    parser.add_argument('--embed_type', type=int, default=0, help='0: value embedding + temporal embedding + positional embedding 1: value embedding + positional embedding')

    # Formers 
    parser.add_argument('--enc_in', type=int, default=5760, help='encoder input size') # DLinear with --individual, use this hyperparameter as the number of channels
    parser.add_argument('--dec_in', type=int, default=5760, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=2, help='output size')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
    parser.add_argument('--activation', type=str, default='mish', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')

    # Linear
    parser.add_argument('--d_linear1', type=int, default=2048, help='dimension of model')
    parser.add_argument('--d_linear2', type=int, default=3096, help='dimension of model')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=15, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='optimizer learning rate')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=False, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    args = parser.parse_args()

    # args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    # if args.use_gpu and args.use_multi_gpu:
    #     args.dvices = args.devices.replace(' ', '')
    #     device_ids = args.devices.split(',')
    #     args.device_ids = [int(id_) for id_ in device_ids]
    #     args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print(args)

    Exp = Exp_Main

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            setting = '{}/{}_{}_ft{}_bs{}_sl{}_pl{}_dm{}_dff{}_1dl{}_2dl{}_eb{}_{}'.format(
                args.output_folder_name,
                args.model,
                args.data_path[14:],
                # args.data_path,
                args.featuresTo,
                args.batch_size,
                args.seq_len,
                args.pred_len,
                args.d_model,
                args.d_ff,
                args.d_linear1,
                args.d_linear2,
                args.embed, ii)

            exp = Exp(args)  # set experiments
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            time_now = time.time()
            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            print('Inference time: ', time.time() - time_now)

            if args.do_predict:
                print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.predict(setting, True)

            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}/{}_{}_ft{}_bs{}_sl{}_pl{}_dm{}_dff{}_1dl{}_2dl{}_eb{}_{}'.format(
            args.output_folder_name,
            # args.model_id,
            args.model,
            args.data_path[14:],
            # args.data_path,
            args.featuresTo,
            args.batch_size,
            args.seq_len,
            args.pred_len,
            args.d_model,
            args.d_ff,
            args.d_linear1,
            args.d_linear2,
            args.embed, ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()