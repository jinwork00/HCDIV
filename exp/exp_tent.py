import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import Transformer, MLP, MLPTent, MLPCE
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
from torcheval.metrics import MulticlassAccuracy, MulticlassPrecision, MulticlassRecall, MulticlassF1Score
from torchmetrics.classification import MulticlassPrecisionRecallCurve
import matplotlib.pyplot as plt
# from tent.tent import Tent
import tent.tent as tent
from torch.nn import functional as F
# from exp.exp_tent import Exp_Tent as Exp_Main
warnings.filterwarnings('ignore')

class Exp_Tent(Exp_Basic):
    def __init__(self, args):
        super(Exp_Tent, self).__init__(args)
        self._tent_build()

    def _tent_build(self):
        self.model = tent.configure_model(self.model)
        self.params, self.param_names = tent.collect_params(self.model)

    def _build_model(self):
        model_dict = {
            'Transformer': Transformer,
            'MLP' : MLP,
            'MLPCE' : MLPCE,
            'MLPTent' : MLPTent
        }
        model = model_dict[self.args.model].Model(self.args).float()
        
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)

        total = sum([param.nelement() for param in model.parameters()])
        print('Number of parameters: %.2fM' % (total / 1e6))

        return model

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def BCE_loss(self, pred, true):
        # return F.cross_entropy(pred, true)
        return F.binary_cross_entropy(torch.sigmoid(pred), true)

    def vali(self, vali_loader, criterion):
        # acc = MulticlassAccuracy(num_classes=2, device=self.device)
        # pre = MulticlassPrecision(num_classes=2, device=self.device)
        # rec = MulticlassRecall(num_classes=2, device=self.device)
        # f1 = MulticlassF1Score(num_classes=2, device=self.device)
        
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for _, (batch_x, batch_y) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                # batch_x_mark = batch_x_mark.float().to(self.device)
                # batch_y_mark = batch_y_mark.float().to(self.device)
                
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        pred = self.model(batch_x)
                        loss = self.BCE_loss(pred, batch_y)

                else: 
                    pred = self.model(batch_x)
                    loss = self.BCE_loss(pred, batch_y)
                
                # indices = torch.nonzero(batch_y == 1).squeeze()
                # indices = indices[:,1]
                
                # acc.update(pred, indices)
                # pre.update(pred, indices)
                # rec.update(pred, indices)
                # f1.update(pred, indices)
                
                total_loss.append(loss.detach().cpu())

        total_loss = np.average(total_loss)
        self.model.train()
        # f1score = f1.compute()
        # accuracy = acc.compute()
        # recall = rec.compute()
        # precision = pre.compute()
        
        # print('acc:{:.4f}, precision:{:.4f}, recall:{:.4f}, f1:{:.4f}'.format(accuracy, precision, recall, f1score))
        
        return total_loss

    def train(self, setting):
        train_loader = self._get_data(flag='train')
        vali_loader = self._get_data(flag='val')
        test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        # model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        model_optim = optim.NAdam(self.model.parameters(), lr=self.args.learning_rate)
        self.model = tent.Tent(self.model, model_optim) # Tent 완
        criterion = nn.BCELoss()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        total_loss = []

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                # batch_x_mark = batch_x_mark.float().to(self.device)
                # batch_y_mark = batch_y_mark.float().to(self.device)

                # print("bx : ", batch_x.shape)
                # print("by : ", batch_y.shape)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        pred = self.model(batch_x)
                        loss = self.BCE_loss(pred, batch_y)
                        train_loss.append(loss.item())
                else:
                    pred = self.model(batch_x)
                    loss = self.BCE_loss(pred, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()
                    
                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_loader, criterion)
            test_loss = self.vali(test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            
            total_loss.append(np.array([train_loss, vali_loss, test_loss]))
            
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        
        folder_path = os.path.join(self.args.output_default_path, 'results', setting)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(os.path.join(folder_path,'total_losses.npy'), np.array(total_loss))

        return self.model

    def test(self, setting, test=0):
        test_loader = self._get_data(flag='test')
        
        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        acc = MulticlassAccuracy(num_classes=2, device=self.device)
        pre = MulticlassPrecision(num_classes=2, device=self.device)
        rec = MulticlassRecall(num_classes=2, device=self.device)
        f1 = MulticlassF1Score(num_classes=2, device=self.device)
        precision_recall_curve = MulticlassPrecisionRecallCurve(num_classes=2)
        
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth'), map_location=self.device))

        preds = []
        trues = []
        inputx = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for idx, (batch_x, batch_y) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                # batch_x_mark = batch_x_mark.float().to(self.device)
                # batch_y_mark = batch_y_mark.float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x)
                        loss = self.BCE_loss(outputs, batch_y)

                else:
                    outputs = self.model(batch_x)
                    loss = self.BCE_loss(outputs, batch_y)
                
                indices = torch.nonzero(batch_y == 1).squeeze()
                indices = indices[:,1]

                pred = outputs
                
                acc.update(pred, indices)
                pre.update(pred, indices)
                rec.update(pred, indices)
                f1.update(pred, indices)
                precision_recall_curve.update(pred, indices)

                pred = outputs.detach().cpu().numpy()
                true = batch_y.detach().cpu().numpy()
                preds.append(pred)
                trues.append(true)
                inputx.append(batch_x.detach().cpu().numpy())
            
        f1score = f1.compute()
        accuracy = acc.compute()
        recall = rec.compute()
        precision = pre.compute()
        precisions, recalls, _ = precision_recall_curve.compute()
        
        df = pd.DataFrame({
            "Metric": ["F1 Score", "Accuracy", "Recall", "Precision"],
             "Value": [f1score.detach().cpu(), accuracy.detach().cpu(), recall.detach().cpu(), precision.detach().cpu()]
            })
        
        print("\n"*3)
        print("↘"*50)
        print("="*50)
        print("\n")
        print("test metrics printing >>")
        print("\n"*3)
        
        print('acc:{:.4f}, precision:{:.4f}, recall:{:.4f}, f1:{:.4f}'.format(accuracy, precision, recall, f1score))
        
        csv_file_path = os.path.join(self.args.output_default_path, 'results', setting, "metrics.csv")
        df.to_csv(csv_file_path, index=False)
        
        # 그래프 저장
        
        precision_recall_curve.plot(score=True)
        # fig, ax = plt.subplots()
        # ax.step(recalls,precisions,color='r',alpha=0.99,where='post')
        # ax.fill_between(recalls, precisions, alpha=0.2, color='b', step='post')
        # plt.xlabel('Recall')
        # plt.ylabel('Precision')
        # plt.ylim([0.0, 1.05])
        # plt.xlim([0.0, 1.0])
        plt.savefig(os.path.join(self.args.output_default_path, 'results', setting,'multiclass_precision_recall_curve.png'))

        print("\n"*3)
        print("="*50)
        print("↗"*50)
        print("\n"*3)
                
                # if idx % self.args.seg == 0:
                #     input = batch_x.detach().cpu().numpy()
                #     gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                #     pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                #     visual(gt, pd, os.path.join(folder_path, str(idx) + '.pdf'))
        
        # preds = np.array(preds)
        # trues = np.array(trues)
        # inputx = np.array(inputx)

        # preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        # trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        # inputx = inputx.reshape(-1, inputx.shape[-2], inputx.shape[-1])

        # mse, mae, r_squared = metric(preds, trues)
        # print('mse:{:.4f}, mae:{:.4f}, R2:{:.4f}'.format(mse, mae, r_squared))

        return

    def predict(self, setting, load=False):
        pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        preds = []
        self.model.eval()
        with torch.no_grad():
            for _, (batch_x, batch_y) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                # batch_x_mark = batch_x_mark.float().to(self.device)
                # batch_y_mark = batch_y_mark.float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x)
                        loss = self.BCE_loss(outputs, batch_y)

                else: 
                    outputs = self.model(batch_x)
                    loss = self.BCE_loss(outputs, batch_y)
                

                preds.append(outputs.detach().cpu().numpy())

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)

        return