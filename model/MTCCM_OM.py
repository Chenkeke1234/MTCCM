# -*- conding: utf-8 -*-
"""
@File   : MTCCM.py
@Time   : 2021/3/15
@Author : Kezhou Chen
@Desc   : None
"""

import random
import numpy as np
import torch

# 设置随机种子
SEED = 42  # 你可以更改为任意整数
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)  # 适用于多GPU
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


import os
import sys
import time
import torch.nn as nn
from torch.utils.data.sampler import SubsetRandomSampler

curPath = os.path.abspath(os.path.dirname('__file__'))
rootPath = os.path.split(curPath)[0]
sys.path.append(rootPath)

from tools.dataset_class import *
from tools.metric import metric
from tools.utils import *

class MTFMConfig(object):
    def __init__(self, ds_config):
        self.model_name = 'MTCCM_lr_New'

        # RoBERTa-base 的隐藏层维度
        self.embed_dim = 768

        # 注意力机制隐藏层维度（应与模型 attention 部分匹配）
        self.attention_dim = 128

        # Dropout
        self.dropout = 0.3 # 适当增大 dropout 防止过拟合

        # 任务参数
        self.num_category = ds_config.num_category
        self.num_api = ds_config.num_api

        # RoBERTa 的特征丰富，特征交互部分 `feature_dim` 需要更大
        self.feature_dim = 512  # 原值 128，建议增加到 256 以增强表达能力

        # 其他参数
        self.num_mashup = ds_config.num_mashup
        self.vocab_size = ds_config.vocab_size  # RoBERTa 实际不使用，但为了兼容性保留
        self.embed = None  # RoBERTa 不需要单独的 embedding

        # 训练超参数
        self.lr = 2e-5  # 原值 1e-5，适当增加 RoBERTa 的学习率
        self.batch_size = 8  # 计算开销大，batch size 适当减小
        self.epochs = 100  # 训练轮数，可适当增加

        # 设备
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu')


# api预测+api类别预测
class MTFM(nn.Module):
    def __init__(self, config):
        super(MTFM, self).__init__()

        # 加载预训练的 RoBERTa 模型
        self.roberta = RobertaModel.from_pretrained("roberta-base")
        self.roberta_config = RobertaConfig.from_pretrained("roberta-base")

        # 额外加载一个 RoBERTa 模型用于 API 描述
        self.api_roberta = RobertaModel.from_pretrained("roberta-base")

        # API 描述的特征交互模块
        self.api_fc = nn.Linear(self.roberta_config.hidden_size, config.feature_dim)

        # 多头注意力机制，用于 Mashup 和 API 描述的交互
        self.multihead_attention = nn.MultiheadAttention(embed_dim=config.feature_dim, num_heads=config.num_heads)

        # 任务层（API 任务 + API 类别任务）
        self.api_task_layer = nn.Linear(config.feature_dim*2, config.num_api)
        self.api_category_task_layer = nn.Linear(config.feature_dim, config.num_category)  # 用于 API 类别预测

        # Dropout
        self.dropout = nn.Dropout(config.dropout)

        # 激活函数
        self.logistic = nn.Sigmoid()


    def forward(self, mashup_des, api_des):
        # 处理 Mashup 描述
        mashup_output = self.roberta(input_ids=mashup_des["input_ids"],
                                     attention_mask=mashup_des["attention_mask"])
        mashup_hidden = mashup_output.last_hidden_state.mean(dim=1)  # (batch_size, hidden_dim)
        mashup_context = self.api_fc(mashup_hidden)  # 投影到 feature_dim

        # 处理 API 描述
        api_output = self.api_roberta(input_ids=api_des["input_ids"],
                                      attention_mask=api_des["attention_mask"])
        api_hidden = api_output.last_hidden_state.mean(dim=1)  # (num_api, hidden_dim)
        api_context = self.api_fc(api_hidden)  # 投影到 feature_dim

        # 计算 Attention 相关性
        mashup_api_attention, _ = self.multihead_attention(mashup_context.unsqueeze(0),
                                                           api_context.unsqueeze(0),
                                                           api_context.unsqueeze(0))
        mashup_api_attention = mashup_api_attention.squeeze(0)  # (batch_size, feature_dim)


        # 将 mashup_context 和 mashup_api_attention 拼接
        combined_representation = torch.cat((mashup_context, mashup_api_attention), dim=1)

        # 结合 API 交互信息
        combined_representation = self.dropout(combined_representation)
        # 结合 API 交互信息
        mashup_api_fusion = self.dropout(mashup_api_attention)

        # API 任务预测
        y_m = self.api_task_layer(combined_representation)  # API 预测
        z_m = self.api_category_task_layer(mashup_api_fusion)  # API 类别预测

        return self.logistic(y_m), self.logistic(z_m)

class Train(object):
    def __init__(self, input_model, input_config, train_iter, test_iter, val_iter, case_iter, log, input_ds, model_path=None):
        self.model = input_model
        self.config = input_config
        self.train_iter = train_iter
        self.test_iter = test_iter
        self.val_iter = val_iter
        self.case_iter = case_iter
        self.api_cri = torch.nn.BCELoss()
        self.cate_cri = torch.nn.BCELoss()
        self.optim = torch.optim.AdamW(model.parameters(), lr=self.config.lr)
        self.epoch = 100
        self.top_k_list = [1, 5, 10, 15, 20, 25, 30]
        self.log = log
        self.ds = input_ds  # 在Train中没有使用

        if model_path:
            self.model_path = model_path
        else:
            self.model_path = 'checkpoint/%s.pth' % self.config.model_name
        self.early_stopping = EarlyStopping(patience=7, path=self.model_path)

    def train(self, bias_weight):
        data_iter = self.train_iter
        self.model.train()
        print('Start training ...')

        for epoch in range(self.epoch):
            torch.cuda.empty_cache()  # 释放 PyTorch 缓存显存，防止 OOM
            api_loss_list = []
            category_loss_list = []

            for batch_idx, batch_data in enumerate(data_iter):
                index = batch_data[0].to(self.config.device)
                des = {
                    "input_ids": batch_data[1].to(self.config.device),
                    "attention_mask": batch_data[2].to(self.config.device)
                }
                api_des = {
                    "input_ids": batch_data[5].to(self.config.device),
                    "attention_mask": batch_data[6].to(self.config.device)
                }
                api_target = batch_data[4].float().to(self.config.device)
                category_target = batch_data[3].float().to(self.config.device)  # API 的类别标签

                # 清空梯度
                self.optim.zero_grad()

                # 前向传播
                api_pred, category_pred = self.model(des, api_des)

                # 计算损失
                api_loss = self.api_cri(api_pred, api_target)
                category_loss = self.cate_cri(category_pred, category_target)

                # 计算梯度
                api_loss.backward(retain_graph=True)
                category_loss.backward()

                # 获取梯度
                api_grads = [param.grad.clone() if param.grad is not None else torch.zeros_like(param) for param in
                             self.model.parameters()]
                category_grads = [param.grad.clone() if param.grad is not None else torch.zeros_like(param) for param in
                                  self.model.parameters()]

                # 计算 PCGrad 进行梯度投影
                for i, param in enumerate(self.model.parameters()):
                    if param.grad is not None:
                        g1, g2 = api_grads[i], category_grads[i]
                        cosine_sim = torch.cosine_similarity(g1.view(-1), g2.view(-1), dim=0)
                        bias = bias_weight * cosine_sim # 偏向 API 任务
                        if cosine_sim < 0:  # 存在冲突
                            g1_proj = g1 - (torch.dot(g1.view(-1), g2.view(-1)) / torch.norm(g2.view(-1)) ** 2) * g2
                            g2_proj = g2 - (torch.dot(g2.view(-1), g1.view(-1)) / torch.norm(g1.view(-1)) ** 2) * g1
                            param.grad = (g1_proj + g2_proj) / 2  # 计算平均梯度
                        else:
                            # param.grad = (g1 + g2) / 2  # 正相关时直接取平均梯度
                            param.grad = ((bias * g1) + g2) / (bias + 1)  # 正相关时 API 任务占更大权重

                # 更新参数
                self.optim.step()

                api_loss_list.append(api_loss.item())
                category_loss_list.append(category_loss.item())

            api_loss_ = np.average(api_loss_list)
            category_loss_ = np.average(category_loss_list)

            info = f'[Epoch:{epoch + 1}] ApiLoss:{api_loss_.round(6)} CateLoss:{category_loss_.round(6)} bias_weight:{bias_weight}'

            print(info)
            self.log.write(info + '\n')
            self.log.flush()
            val_loss = self.evaluate()
            self.early_stopping(float(val_loss), self.model)

            if self.early_stopping.early_stop:
                print("Early stopping")
                break

    def evaluate(self, test=False):
        if test:
            data_iter = self.test_iter
            label = 'Test'
            print('Start testing ...')
        else:
            data_iter = self.val_iter
            label = 'Evaluate'
        self.model.eval()

        # API
        ndcg_a = np.zeros(len(self.top_k_list))
        recall_a = np.zeros(len(self.top_k_list))
        ap_a = np.zeros(len(self.top_k_list))
        pre_a = np.zeros(len(self.top_k_list))
        # category_performance
        ndcg_c = np.zeros(len(self.top_k_list))
        recall_c = np.zeros(len(self.top_k_list))
        ap_c = np.zeros(len(self.top_k_list))
        pre_c = np.zeros(len(self.top_k_list))

        api_loss = []
        category_loss = []

        num_batch = len(data_iter)

        with torch.no_grad():
            for batch_idx, batch_data in enumerate(data_iter):
                index = batch_data[0].to(self.config.device)
                des = {
                    "input_ids": batch_data[1].to(self.config.device),
                    "attention_mask": batch_data[2].to(self.config.device)
                }
                api_des = {
                    "input_ids": batch_data[5].to(self.config.device),  # batch_data[0]调用__getitem__
                    "attention_mask": batch_data[6].to(self.config.device)
                }
                category_target = batch_data[3].float().to(self.config.device)
                api_target = batch_data[4].float().to(self.config.device)
                api_pred, category_pred = self.model(des, api_des)
                api_loss_ = self.api_cri(api_pred, api_target)
                category_loss_ = self.cate_cri(category_pred, category_target)
                api_loss.append(api_loss_.item())
                category_loss.append(category_loss_.item())

                api_pred = api_pred.cpu().detach()
                category_pred = category_pred.cpu().detach()

                ndcg_, recall_, ap_, pre_ = metric(batch_data[4], api_pred.cpu(), top_k_list=self.top_k_list)
                ndcg_a += ndcg_
                recall_a += recall_
                ap_a += ap_
                pre_a += pre_

                ndcg_, recall_, ap_, pre_ = metric(batch_data[3], category_pred.cpu(), top_k_list=self.top_k_list)
                ndcg_c += ndcg_
                recall_c += recall_
                ap_c += ap_
                pre_c += pre_

        api_loss = np.average(api_loss)
        category_loss = np.average(category_loss)

        ndcg_a /= num_batch
        recall_a /= num_batch
        ap_a /= num_batch
        pre_a /= num_batch
        ndcg_c /= num_batch
        recall_c /= num_batch
        ap_c /= num_batch
        pre_c /= num_batch

        info = '[%s] ApiLoss:%s CateLoss:%s\n' \
               'NDCG_A:%s\n' \
               'AP_A:%s\n' \
               'Pre_A:%s\n' \
               'Recall_A:%s\n' \
               'NDCG_C:%s\n' \
               'AP_C:%s\n' \
               'Pre_C:%s\n' \
               'Recall_C:%s' % (
                   label, api_loss.round(6), category_loss.round(6), ndcg_a.round(6), ap_a.round(6), pre_a.round(6),
                   recall_a.round(6), ndcg_c.round(6), ap_c.round(6), pre_c.round(6), recall_c.round(6))

        print(info)
        self.log.write(info + '\n')
        self.log.flush()
        return api_loss + category_loss



if __name__ == '__main__':
    import torch
    torch.cuda.set_per_process_memory_fraction(0.65, device=0)

    # 加载数据集（只需加载一次）
    print('Start ...')
    start_time = time.time()
    mashup_ds = MashupDataset()
    ds = TextDataset()
    print('Time for loading dataset: ', time.time() - start_time)

    # 数据划分（只需做一次）
    train_idx, val_idx, test_idx = get_indices(ds.mashup_ds)

    # 学习率列表
    lr_list = [1e-5, 2e-5, 4e-5, 6e-5, 8e-4, 1e-4]

    for lr in lr_list:
        # 初始化 config 并设置当前学习率
        config = MTFMConfig(ds)
        config.num_heads = 4
        config.lr = lr  # 设置学习率

        # 创建模型
        model = MTFM(config)
        model.to(config.device)

        # 构建 DataLoader
        train_iter = DataLoader(mashup_ds, batch_size=config.batch_size, sampler=SubsetRandomSampler(train_idx))
        val_iter = DataLoader(mashup_ds, batch_size=len(val_idx), sampler=SubsetRandomSampler(val_idx))
        test_iter = DataLoader(mashup_ds, batch_size=len(test_idx), sampler=SubsetRandomSampler(test_idx))
        case_iter = DataLoader(mashup_ds, batch_size=len(ds.mashup_ds))

        now = int(time.time())
        timeStruct = time.localtime(now)
        strTime = time.strftime("%Y-%m-%d", timeStruct)
        log_path = 'log/%s.log' % config.model_name
        log = open(log_path, mode='a')
        log.write(strTime + '\n')
        log.flush()

        # 构造训练对象
        train_func = Train(input_model=model,
                           input_config=config,
                           train_iter=train_iter,
                           test_iter=test_iter,
                           val_iter=val_iter,
                           case_iter=None,
                           log=log,
                           input_ds=ds)

        # 训练
        train_func.train(bias_weight=1.4)

        # 测试
        train_func.evaluate(test=True)

        log.close()
