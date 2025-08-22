#训练后保存MTFM再加载训练MTDM
# -*- conding: utf-8 -*-
"""
@File   : MTDM.py
@Time   : 2021/3/15
@Author : Kezhou Chen
@Desc   : 任务蒸馏（训练 MTFM_API_ONLY）
"""

from tools.dataset_class import *
from tools.metric import metric
from tools.utils import *

import torch
import torch.nn as nn
from transformers import RobertaModel, RobertaConfig, RobertaTokenizer
import numpy as np
import os
import time
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
import torch.nn.functional as F

curPath = os.path.abspath(os.path.dirname('__file__'))
rootPath = os.path.split(curPath)[0]
sys.path.append(rootPath)

class MTFMConfig(object):
    def __init__(self, ds_config):
        self.model_name = 'MTDM'

        # RoBERTa-base 的隐藏层维度
        self.embed_dim = 768

        # 注意力机制隐藏层维度（应与模型 attention 部分匹配）
        self.attention_dim = 128

        # Dropout
        self.dropout = 0.3  # 适当增大 dropout 防止过拟合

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
        self.batch_size = 16  # 计算开销大，batch size 适当减小
        self.epochs = 100  # 训练轮数，可适当增加

        # 设备
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu')


class MTFM(nn.Module):
    def __init__(self, config):
        super(MTFM, self).__init__()

        # 加载预训练的 RoBERTa 模型
        self.roberta = RobertaModel.from_pretrained("roberta-base").to(config.device)
        self.roberta_config = RobertaConfig.from_pretrained("roberta-base")

        # 额外加载一个 RoBERTa 模型用于 API 描述
        self.api_roberta = RobertaModel.from_pretrained("roberta-base").to(config.device)

        # API 描述的特征交互模块
        self.api_fc = nn.Linear(self.roberta_config.hidden_size, config.feature_dim)

        # 多头注意力机制，用于 Mashup 和 API 描述的交互
        self.multihead_attention = nn.MultiheadAttention(embed_dim=config.feature_dim, num_heads=4)

        # 任务层（API 任务 + API 类别任务）
        self.api_task_layer = nn.Linear(config.feature_dim, config.num_api)
        self.api_category_task_layer = nn.Linear(config.feature_dim, config.num_category)  # 用于 API 类别预测
        self.Mashup_category_task_layer = nn.Linear(config.feature_dim, config.num_category)  # 用于 API 类别预测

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

        # 结合 API 交互信息
        mashup_api_fusion = self.dropout(mashup_api_attention)

        # API 任务预测
        y_m = self.api_task_layer(mashup_api_fusion)  # API 预测
        z_m = self.api_category_task_layer(api_context)  # API 类别预测
        c_m = self.Mashup_category_task_layer(mashup_api_fusion)  # Mashup 类别预测

        return self.logistic(y_m), self.logistic(z_m), self.logistic(c_m)


# ==============================
# 🔥 仅用于 API 预测的模型（学生模型）
# ==============================
class MTFM_API_ONLY(nn.Module):
    def __init__(self, config):
        super(MTFM_API_ONLY, self).__init__()
        self.roberta = RobertaModel.from_pretrained("roberta-base")
        self.api_fc = nn.Linear(config.embed_dim, config.feature_dim)
        self.multihead_attention = nn.MultiheadAttention(embed_dim=config.feature_dim, num_heads=4)
        self.api_task_layer = nn.Linear(config.feature_dim, config.num_api)

        self.dropout = nn.Dropout(config.dropout)
        self.logistic = nn.Sigmoid()

    def forward(self, mashup_des, api_des):
        mashup_output = self.roberta(input_ids=mashup_des["input_ids"],
                                     attention_mask=mashup_des["attention_mask"])
        mashup_hidden = mashup_output.last_hidden_state.mean(dim=1)
        mashup_context = self.api_fc(mashup_hidden)

        api_output = self.roberta(input_ids=api_des["input_ids"],
                                  attention_mask=api_des["attention_mask"])
        api_hidden = api_output.last_hidden_state.mean(dim=1)
        api_context = self.api_fc(api_hidden)

        mashup_api_attention, _ = self.multihead_attention(mashup_context.unsqueeze(0),
                                                           api_context.unsqueeze(0),
                                                           api_context.unsqueeze(0))
        mashup_api_attention = mashup_api_attention.squeeze(0)
        mashup_api_fusion = self.dropout(mashup_api_attention)

        y_m = self.api_task_layer(mashup_api_fusion)
        return self.logistic(y_m)

# ==============================
# 🔥 任务蒸馏
# ==============================
def distill_model():
    criterion = torch.nn.BCELoss()  # 真实 API 预测损失
    alpha = 0.5  # 任务蒸馏和真实标签损失的平衡因子
    T = 0.5
    mashup_ds = MashupDataset()
    ds = TextDataset()
    train_idx, val_idx, test_idx = get_indices(ds.mashup_ds)
    config = MTFMConfig(ds)

    train_iter = DataLoader(mashup_ds, batch_size=config.batch_size, sampler=SubsetRandomSampler(train_idx))
    val_iter = DataLoader(mashup_ds, batch_size=len(val_idx), sampler=SubsetRandomSampler(val_idx))
    test_iter = DataLoader(mashup_ds, batch_size=len(test_idx), sampler=SubsetRandomSampler(test_idx))

    teacher_model = MTFM(config)
    teacher_model.load_state_dict(torch.load('checkpoint/MTFM.pth', map_location=config.device))
    teacher_model.to(config.device)
    teacher_model.eval()

    student_model = MTFM_API_ONLY(config)
    student_model.load_state_dict(torch.load('checkpoint/MTDM.pth', map_location=config.device))
    student_model.to(config.device)

    optimizer = torch.optim.AdamW(student_model.parameters(), lr=config.lr)
    distillation_loss = nn.KLDivLoss(reduction='batchmean')

    now = int(time.time())
    timeStruct = time.localtime(now)
    strTime = time.strftime("%Y-%m-%d", timeStruct)
    log_path = 'log/%s.log' % config.model_name
    log = open(log_path, mode='a')
    log.write(strTime + '\n')
    log.flush()

    evaluate(student_model, test_iter, val_iter, config, test=True)

    fine_tune_student_model(student_model, train_iter, config)

    evaluate(student_model, test_iter, val_iter, config, test=True)

    # print("Start Task Distillation Training ...")
    # for epoch in range(30):
    #     student_model.train()
    #     epoch_loss = []
    #     for batch_idx, batch_data in enumerate(train_iter):
    #         des = {"input_ids": batch_data[1].to(config.device), "attention_mask": batch_data[2].to(config.device)}
    #         api_des = {"input_ids": batch_data[5].to(config.device), "attention_mask": batch_data[6].to(config.device)}
    #         api_target = batch_data[4].float().to(config.device)
    #         with torch.no_grad():
    #             teacher_logits = teacher_model(des, api_des)[0]
    #
    #         student_logits = student_model(des, api_des)
    #         loss = alpha * distillation_loss(
    #             F.log_softmax(student_logits / T, dim=1),
    #             F.softmax(teacher_logits / T, dim=1)
    #         ) + (1 - alpha) * criterion(student_logits, api_target)  # 真实标签损失
    #         # loss = student_model.api_weight * student_logits
    #
    #         optimizer.zero_grad()
    #         loss.backward()
    #         optimizer.step()
    #         epoch_loss.append(loss.item())
    #
    #     Dis_Loss = np.average(epoch_loss)
    #     info = '[Epoch:%s] Distillation Loss:%s' % (epoch + 1, Dis_Loss.round(6))
    #     print(info)
    #     log.write(info + '\n')
    #     log.flush()
    #     evaluate(student_model, test_iter, val_iter, config)
    #
    # # 训练完成后保存蒸馏模型
    # torch.save(student_model.state_dict(), "checkpoint/MTDM.pth")
    # print("Task Distillation Model saved as MTDM.pth")
    #
    # # 进行测试评估
    # evaluate(student_model, test_iter, val_iter, config, test=True)



# ==============================
# 在蒸馏训练 MTDM 后，再进行 Fine-tune
# ==============================
def fine_tune_student_model(student_model, train_iter, config, epochs=30):
    student_model.train()
    optimizer = torch.optim.AdamW(student_model.parameters(), lr=config.lr * 0.1)  # Fine-tune 降低学习率
    criterion = torch.nn.BCELoss()

    print("Fine-tuning student model ...")
    for epoch in range(epochs):
        epoch_loss = []
        for batch_idx, batch_data in enumerate(train_iter):
            des = {"input_ids": batch_data[1].to(config.device), "attention_mask": batch_data[2].to(config.device)}
            api_des = {"input_ids": batch_data[5].to(config.device), "attention_mask": batch_data[6].to(config.device)}
            api_target = batch_data[4].float().to(config.device)

            optimizer.zero_grad()
            student_logits = student_model(des, api_des)
            loss = criterion(student_logits, api_target)  # 让学生模型直接学习真实标签
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.item())

        print(f'[Fine-tune Epoch {epoch+1}] Loss: {sum(epoch_loss) / len(epoch_loss)}')



# ==============================
# 🔥 测试阶段：计算 ndcg_a, recall_a, ap_a, pre_a
# ==============================
def evaluate(model, test_iter, val_iter, config, test=False):
    if test:
        data_iter = test_iter
        label = 'Test'
        print('Start testing ...')
    else:
        data_iter = val_iter
        label = 'Evaluate'
    model.eval()

    log_path = 'log/%s.log' % config.model_name
    log = open(log_path, mode='a')


    ndcg_a = np.zeros(7)
    recall_a = np.zeros(7)
    ap_a = np.zeros(7)
    pre_a = np.zeros(7)

    test_loss = []
    criterion = torch.nn.BCELoss()
    num_batches = len(data_iter)

    with torch.no_grad():
        for batch_idx, batch_data in enumerate(data_iter):
            des = {"input_ids": batch_data[1].to(config.device), "attention_mask": batch_data[2].to(config.device)}
            api_des = {"input_ids": batch_data[5].to(config.device), "attention_mask": batch_data[6].to(config.device)}
            api_target = batch_data[4].float().to(config.device)

            api_pred = model(des, api_des)
            loss = criterion(api_pred, api_target)
            test_loss.append(loss.item())

            # 计算 API 预测的 ndcg, recall, ap, precision
            api_pred = api_pred.cpu().detach()
            ndcg_, recall_, ap_, pre_ = metric(batch_data[4], api_pred, top_k_list=[1, 5, 10, 15, 20, 25, 30])

            ndcg_a += ndcg_
            recall_a += recall_
            ap_a += ap_
            pre_a += pre_

    test_loss = np.mean(test_loss)
    ndcg_a /= num_batches
    recall_a /= num_batches
    ap_a /= num_batches
    pre_a /= num_batches

    info = '[%s] ApiLoss:%s\n' \
           'NDCG_A:%s\n' \
           'AP_A:%s\n' \
           'Pre_A:%s\n' \
           'Recall_A:%s\n'  % (
               label, test_loss.round(6), ndcg_a.round(6), recall_a.round(6), ap_a.round(6), pre_a.round(6))

    print(info)
    log.write(info + '\n')
    log.flush()

    return test_loss

if __name__ == "__main__":
    distill_model()



# #训练MTFM后马上训练MTDM
# # -*- conding: utf-8 -*-
# """
# @File   : MTFM.py
# @Time   : 2021/3/15
# @Author : Kezhou Chen
# @Desc   : None
# """
#
# from tools.dataset_class import *
# from tools.metric import metric
# from tools.utils import *
# from torch.nn.utils.rnn import pad_sequence
#
# import torch
# import torch.nn as nn
# from transformers import RobertaModel, RobertaConfig, RobertaTokenizer
# import numpy as np
# import os
# import time
# from torch.utils.data import DataLoader
# from torch.utils.data.sampler import SubsetRandomSampler
# import torch.nn.functional as F
#
# curPath = os.path.abspath(os.path.dirname('__file__'))
# rootPath = os.path.split(curPath)[0]
# sys.path.append(rootPath)
#
# # ==============================
# # 🔥 仅用于 API 预测的模型（学生模型）
# # ==============================
# class MTFM_API_ONLY(nn.Module):
#     def __init__(self, config):
#         super(MTFM_API_ONLY, self).__init__()
#         self.roberta = RobertaModel.from_pretrained("roberta-base")
#         self.api_fc = nn.Linear(config.embed_dim, config.feature_dim)
#         self.multihead_attention = nn.MultiheadAttention(embed_dim=config.feature_dim, num_heads=4)
#         self.api_task_layer = nn.Linear(config.feature_dim, config.num_api)
#
#         self.dropout = nn.Dropout(config.dropout)
#         self.logistic = nn.Sigmoid()
#
#     def forward(self, mashup_des, api_des):
#         mashup_output = self.roberta(input_ids=mashup_des["input_ids"],
#                                      attention_mask=mashup_des["attention_mask"])
#         mashup_hidden = mashup_output.last_hidden_state.mean(dim=1)
#         mashup_context = self.api_fc(mashup_hidden)
#
#         api_output = self.roberta(input_ids=api_des["input_ids"],
#                                   attention_mask=api_des["attention_mask"])
#         api_hidden = api_output.last_hidden_state.mean(dim=1)
#         api_context = self.api_fc(api_hidden)
#
#         mashup_api_attention, _ = self.multihead_attention(mashup_context.unsqueeze(0),
#                                                            api_context.unsqueeze(0),
#                                                            api_context.unsqueeze(0))
#         mashup_api_attention = mashup_api_attention.squeeze(0)
#         mashup_api_fusion = self.dropout(mashup_api_attention)
#
#         y_m = self.api_task_layer(mashup_api_fusion)
#         return self.logistic(y_m)
#
# # ==============================
# # 🔥 任务蒸馏
# # ==============================
# def distill_model():
#     # 加载数据集
#     print('Start ...')
#     start_time = time.time()
#     mashup_ds = MashupDataset()
#     ds = TextDataset()
#
#     print('Time for loading dataset: ', time.time() - start_time)
#
#     # 初始化
#     train_idx, val_idx, test_idx = get_indices(ds.mashup_ds)
#     config = MTFMConfig(ds)
#     teacher_model = MTFM(config)
#     # teacher_model.load_state_dict(torch.load('checkpoint/MTFM.pth', map_location=config.device))
#     teacher_model.to(config.device)
#     student_model = MTFM_API_ONLY(config)
#     student_model.to(config.device)
#
#     train_iter = DataLoader(mashup_ds, batch_size=config.batch_size,
#                             sampler=SubsetRandomSampler(train_idx))  # 原数据不变增加了抽样索引
#     val_iter = DataLoader(mashup_ds, batch_size=len(val_idx), sampler=SubsetRandomSampler(val_idx))
#     test_iter = DataLoader(mashup_ds, batch_size=len(test_idx), sampler=SubsetRandomSampler(test_idx))
#     case_iter = DataLoader(mashup_ds, batch_size=len(ds.mashup_ds))
#
#     now = int(time.time())
#     timeStruct = time.localtime(now)
#     strTime = time.strftime("%Y-%m-%d", timeStruct)
#     log_path = 'log/%s.log' % config.model_name
#     log = open(log_path, mode='a')
#     log.write(strTime + '\n')
#     log.flush()
#
#     train_func = Train(input_model=teacher_model,
#                        input_config=config,
#                        train_iter=train_iter,
#                        test_iter=test_iter,
#                        val_iter=val_iter,
#                        case_iter=None,
#                        log=log,
#                        input_ds=ds)
#
#     # 训练
#     train_func.train()
#
#     # 测试
#     train_func.evaluate(test=True)
#
#     optimizer = torch.optim.AdamW(student_model.parameters(), lr=config.lr)
#     distillation_loss = nn.KLDivLoss(reduction='batchmean')
#     T = 2
#     student_model_name ='MTDM'
#
#     now = int(time.time())
#     timeStruct = time.localtime(now)
#     strTime = time.strftime("%Y-%m-%d", timeStruct)
#     log_path = 'log/%s.log' % student_model_name
#     log = open(log_path, mode='a')
#     log.write(strTime + '\n')
#     log.flush()
#
#     print("Start Task Distillation Training ...")
#     for epoch in range(40):
#         student_model.train()
#         epoch_loss = []
#         for batch_idx, batch_data in enumerate(train_iter):
#             des = {"input_ids": batch_data[1].to(config.device), "attention_mask": batch_data[2].to(config.device)}
#             api_des = {"input_ids": batch_data[5].to(config.device), "attention_mask": batch_data[6].to(config.device)}
#
#             with torch.no_grad():
#                 teacher_logits = teacher_model(des, api_des)[0]
#
#             student_logits = student_model(des, api_des)
#             loss = distillation_loss(F.log_softmax(student_logits / T, dim=1), F.softmax(teacher_logits / T, dim=1))
#
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()
#             epoch_loss.append(loss.item())
#
#         Dis_Loss = np.average(epoch_loss)
#         info = '[Epoch:%s] Distillation Loss:%s' % (epoch + 1, Dis_Loss.round(6))
#         print(info)
#         log.write(info + '\n')
#         log.flush()
#         evaluate(student_model, test_iter, val_iter, config)
#
#     # 训练完成后保存蒸馏模型
#     torch.save(student_model.state_dict(), "checkpoint/MTDM.pth")
#     print("Task Distillation Model saved as MTDM.pth")
#
#     # 进行测试评估
#     evaluate(student_model, test_iter, val_iter, config, test=True)
#
#
# # ==============================
# # 🔥 测试阶段：计算 ndcg_a, recall_a, ap_a, pre_a
# # ==============================
# def evaluate(model, test_iter, val_iter, config, test=False):
#     if test:
#         data_iter = test_iter
#         label = 'Test'
#         print('Start testing ...')
#     else:
#         data_iter = val_iter
#         label = 'Evaluate'
#     model.eval()
#
#     log_path = 'log/%s.log' % config.model_name
#     log = open(log_path, mode='a')
#
#
#     ndcg_a = np.zeros(7)
#     recall_a = np.zeros(7)
#     ap_a = np.zeros(7)
#     pre_a = np.zeros(7)
#
#     test_loss = []
#     criterion = torch.nn.BCELoss()
#     num_batches = len(data_iter)
#
#     with torch.no_grad():
#         for batch_idx, batch_data in enumerate(data_iter):
#             des = {"input_ids": batch_data[1].to(config.device), "attention_mask": batch_data[2].to(config.device)}
#             api_des = {"input_ids": batch_data[5].to(config.device), "attention_mask": batch_data[6].to(config.device)}
#             api_target = batch_data[4].float().to(config.device)
#
#             api_pred = model(des, api_des)
#             loss = criterion(api_pred, api_target)
#             test_loss.append(loss.item())
#
#             # 计算 API 预测的 ndcg, recall, ap, precision
#             api_pred = api_pred.cpu().detach()
#             ndcg_, recall_, ap_, pre_ = metric(batch_data[4], api_pred, top_k_list=[1, 5, 10, 15, 20, 25, 30])
#
#             ndcg_a += ndcg_
#             recall_a += recall_
#             ap_a += ap_
#             pre_a += pre_
#
#     test_loss = np.mean(test_loss)
#     ndcg_a /= num_batches
#     recall_a /= num_batches
#     ap_a /= num_batches
#     pre_a /= num_batches
#
#     info = '[%s] ApiLoss:%s\n' \
#            'NDCG_A:%s\n' \
#            'AP_A:%s\n' \
#            'Pre_A:%s\n' \
#            'Recall_A:%s\n'  % (
#                label, test_loss.round(6), ndcg_a.round(6), recall_a.round(6), ap_a.round(6), pre_a.round(6))
#
#     print(info)
#     log.write(info + '\n')
#     log.flush()
#
#     return test_loss
#
#
# class MTFMConfig(object):
#     def __init__(self, ds_config):
#         self.model_name = 'MTFM'
#
#         # RoBERTa-base 的隐藏层维度
#         self.embed_dim = 768
#
#         # 注意力机制隐藏层维度（应与模型 attention 部分匹配）
#         self.attention_dim = 128
#
#         # Dropout
#         self.dropout = 0.3  # 适当增大 dropout 防止过拟合
#
#         # 任务参数
#         self.num_category = ds_config.num_category
#         self.num_api = ds_config.num_api
#
#         # RoBERTa 的特征丰富，特征交互部分 `feature_dim` 需要更大
#         self.feature_dim = 512  # 原值 128，建议增加到 256 以增强表达能力
#
#         # 其他参数
#         self.num_mashup = ds_config.num_mashup
#         self.vocab_size = ds_config.vocab_size  # RoBERTa 实际不使用，但为了兼容性保留
#         self.embed = None  # RoBERTa 不需要单独的 embedding
#
#         # 训练超参数
#         self.lr = 2e-5  # 原值 1e-5，适当增加 RoBERTa 的学习率
#         self.batch_size = 16  # 计算开销大，batch size 适当减小
#         self.epochs = 100  # 训练轮数，可适当增加
#
#         # 设备
#         self.device = ('cuda' if torch.cuda.is_available() else 'cpu')
#
#
# # api预测+api类别预测+Mashup类别预测
# class MTFM(nn.Module):
#     def __init__(self, config):
#         super(MTFM, self).__init__()
#
#         # 加载预训练的 RoBERTa 模型
#         self.roberta = RobertaModel.from_pretrained("roberta-base")
#         self.roberta_config = RobertaConfig.from_pretrained("roberta-base")
#
#         # 额外加载一个 RoBERTa 模型用于 API 描述
#         self.api_roberta = RobertaModel.from_pretrained("roberta-base")
#
#         # API 描述的特征交互模块
#         self.api_fc = nn.Linear(self.roberta_config.hidden_size, config.feature_dim)
#
#         # 多头注意力机制，用于 Mashup 和 API 描述的交互
#         self.multihead_attention = nn.MultiheadAttention(embed_dim=config.feature_dim, num_heads=4)
#
#         # 任务层（API 任务 + API 类别任务）
#         self.api_task_layer = nn.Linear(config.feature_dim, config.num_api)
#         self.api_category_task_layer = nn.Linear(config.feature_dim, config.num_category)  # 用于 API 类别预测
#         self.Mashup_category_task_layer = nn.Linear(config.feature_dim, config.num_category)  # 用于 API 类别预测
#
#         # Dropout
#         self.dropout = nn.Dropout(config.dropout)
#
#         # 激活函数
#         self.logistic = nn.Sigmoid()
#
#     def forward(self, mashup_des, api_des):
#         # 处理 Mashup 描述
#         mashup_output = self.roberta(input_ids=mashup_des["input_ids"],
#                                      attention_mask=mashup_des["attention_mask"])
#         mashup_hidden = mashup_output.last_hidden_state.mean(dim=1)  # (batch_size, hidden_dim)
#         mashup_context = self.api_fc(mashup_hidden)  # 投影到 feature_dim
#
#         # 处理 API 描述
#         api_output = self.api_roberta(input_ids=api_des["input_ids"],
#                                       attention_mask=api_des["attention_mask"])
#         api_hidden = api_output.last_hidden_state.mean(dim=1)  # (num_api, hidden_dim)
#         api_context = self.api_fc(api_hidden)  # 投影到 feature_dim
#
#         # 计算 Attention 相关性
#         mashup_api_attention, _ = self.multihead_attention(mashup_context.unsqueeze(0),
#                                                            api_context.unsqueeze(0),
#                                                            api_context.unsqueeze(0))
#         mashup_api_attention = mashup_api_attention.squeeze(0)  # (batch_size, feature_dim)
#
#         # 结合 API 交互信息
#         mashup_api_fusion = self.dropout(mashup_api_attention)
#
#         # API 任务预测
#         y_m = self.api_task_layer(mashup_api_fusion)  # API 预测
#         z_m = self.api_category_task_layer(api_context)  # API 类别预测
#         c_m = self.Mashup_category_task_layer(mashup_api_fusion)  # Mashup 类别预测
#
#         return self.logistic(y_m), self.logistic(z_m), self.logistic(c_m)
#
#
#
# class Train(object):
#     def __init__(self, input_model, input_config, train_iter, test_iter, val_iter, case_iter, log, input_ds, model_path=None):
#         self.model = input_model
#         self.config = input_config
#         self.train_iter = train_iter
#         self.test_iter = test_iter
#         self.val_iter = val_iter
#         self.case_iter = case_iter
#         self.api_cri = torch.nn.BCELoss()
#         self.cate_cri = torch.nn.BCELoss()
#         self.optim = torch.optim.AdamW(self.model.parameters(), lr=self.config.lr)
#         self.epoch = 100
#         self.top_k_list = [1, 5, 10, 15, 20, 25, 30]
#         self.log = log
#         self.ds = input_ds  # 在Train中没有使用
#
#         if model_path:
#             self.model_path = model_path
#         else:
#             self.model_path = 'checkpoint/%s.pth' % self.config.model_name
#         self.early_stopping = EarlyStopping(patience=7, path=self.model_path)
#
#     def train(self):
#         data_iter = self.train_iter
#         self.model.train()
#         print('Start training ...')
#
#         for epoch in range(self.epoch):
#             api_loss = []
#             api_category_loss = []
#             Mashup_category_loss = []
#
#             for batch_idx, batch_data in enumerate(data_iter):
#                 index = batch_data[0].to(self.config.device)
#                 des = {
#                     "input_ids": batch_data[1].to(self.config.device),
#                     "attention_mask": batch_data[2].to(self.config.device)
#                 }
#                 api_des = {
#                     "input_ids": batch_data[5].to(self.config.device),
#                     "attention_mask": batch_data[6].to(self.config.device)
#                 }
#                 api_target = batch_data[4].float().to(self.config.device)
#                 api_category_target = batch_data[3].float().to(self.config.device)  # API 的类别标签
#                 Mashup_category_target = batch_data[7].float().to(self.config.device)  # Mashup 的类别标签
#
#                 self.optim.zero_grad()
#                 api_pred, api_category_pred, Mashup_category_pred = self.model(des, api_des)
#
#                 api_loss_ = self.api_cri(api_pred, api_target)
#                 Mashup_category_loss_ = self.cate_cri(Mashup_category_pred, Mashup_category_target)  # 计算 Mashup 类别损失
#                 api_category_loss_ = self.cate_cri(api_category_pred, api_category_target)  # 计算 API 类别损失
#                 loss_ = api_loss_ + api_category_loss_ + Mashup_category_loss_
#                 loss_.backward()
#                 self.optim.step()
#                 api_loss.append(api_loss_.item())
#                 api_category_loss.append(api_category_loss_.item())
#                 Mashup_category_loss.append(Mashup_category_loss_.item())
#
#             api_loss = np.average(api_loss)
#             api_category_loss = np.average(api_category_loss)
#             Mashup_category_loss = np.average(Mashup_category_loss)
#
#             info = '[Epoch:%s] ApiLoss:%s ApiCateLoss:%s MapCateLoss:%s' % (epoch + 1, api_loss.round(6), api_category_loss.round(6), Mashup_category_loss.round(6))
#             print(info)
#             self.log.write(info + '\n')
#             self.log.flush()
#             val_loss = self.evaluate()
#             self.early_stopping(float(val_loss), self.model)
#
#             if self.early_stopping.early_stop:
#                 print("Early stopping")
#                 break
#
#         torch.save(self.model.state_dict(), self.model_path)
#         print(f"Final MTFM model saved at {self.model_path}")
#
#     def evaluate(self, test=False):
#         if test:
#             data_iter = self.test_iter
#             label = 'Test'
#             print('Start testing ...')
#         else:
#             data_iter = self.val_iter
#             label = 'Evaluate'
#         self.model.eval()
#
#         # API
#         ndcg_a = np.zeros(len(self.top_k_list))
#         recall_a = np.zeros(len(self.top_k_list))
#         ap_a = np.zeros(len(self.top_k_list))
#         pre_a = np.zeros(len(self.top_k_list))
#         # category_performance
#         ndcg_c = np.zeros(len(self.top_k_list))
#         recall_c = np.zeros(len(self.top_k_list))
#         ap_c = np.zeros(len(self.top_k_list))
#         pre_c = np.zeros(len(self.top_k_list))
#         ndcg_mc = np.zeros(len(self.top_k_list))
#         recall_mc = np.zeros(len(self.top_k_list))
#         ap_mc = np.zeros(len(self.top_k_list))
#         pre_mc = np.zeros(len(self.top_k_list))
#
#         api_loss = []
#         api_category_loss = []
#         Mashup_category_loss = []
#
#         num_batch = len(data_iter)
#
#         with torch.no_grad():
#             for batch_idx, batch_data in enumerate(data_iter):
#                 index = batch_data[0].to(self.config.device)
#                 des = {
#                     "input_ids": batch_data[1].to(self.config.device),
#                     "attention_mask": batch_data[2].to(self.config.device)
#                 }
#                 api_des = {
#                     "input_ids": batch_data[5].to(self.config.device),  # batch_data[0]调用__getitem__
#                     "attention_mask": batch_data[6].to(self.config.device)
#                 }
#                 api_category_target = batch_data[3].float().to(self.config.device)
#                 api_target = batch_data[4].float().to(self.config.device)
#                 Mashup_target = batch_data[7].float().to(self.config.device)
#                 api_pred, api_category_pred, Mashup_category_pred = self.model(des, api_des)
#                 api_loss_ = self.api_cri(api_pred, api_target)
#                 api_category_loss_ = self.cate_cri(api_category_pred, api_category_target)
#                 Mashup_category_loss_ = self.cate_cri(Mashup_category_pred, Mashup_target)
#                 api_loss.append(api_loss_.item())
#                 api_category_loss.append(api_category_loss_.item())
#                 Mashup_category_loss.append(Mashup_category_loss_.item())
#
#                 api_pred = api_pred.cpu().detach()
#                 api_category_pred = api_category_pred.cpu().detach()
#                 Mashup_category_pred = Mashup_category_pred.cpu().detach()
#
#
#
#                 ndcg_, recall_, ap_, pre_ = metric(batch_data[4], api_pred.cpu(), top_k_list=self.top_k_list)
#                 ndcg_a += ndcg_
#                 recall_a += recall_
#                 ap_a += ap_
#                 pre_a += pre_
#
#                 ndcg_, recall_, ap_, pre_ = metric(batch_data[3], api_category_pred.cpu(), top_k_list=self.top_k_list)
#                 ndcg_c += ndcg_
#                 recall_c += recall_
#                 ap_c += ap_
#                 pre_c += pre_
#
#                 ndcg_, recall_, ap_, pre_ = metric(batch_data[7], Mashup_category_pred.cpu(), top_k_list=self.top_k_list)
#                 ndcg_mc += ndcg_
#                 recall_mc += recall_
#                 ap_mc += ap_
#                 pre_mc += pre_
#
#         api_loss = np.average(api_loss)
#         api_category_loss = np.average(api_category_loss)
#         Mashup_category_loss = np.average(Mashup_category_loss)
#
#         ndcg_a /= num_batch
#         recall_a /= num_batch
#         ap_a /= num_batch
#         pre_a /= num_batch
#         ndcg_c /= num_batch
#         recall_c /= num_batch
#         ap_c /= num_batch
#         pre_c /= num_batch
#         ndcg_mc /= num_batch
#         recall_mc /= num_batch
#         ap_mc /= num_batch
#         pre_mc /= num_batch
#
#         info = '[%s] ApiLoss:%s CateLoss:%s MapCateLoss:%s\n' \
#                'NDCG_A:%s\n' \
#                'AP_A:%s\n' \
#                'Pre_A:%s\n' \
#                'Recall_A:%s\n' \
#                'NDCG_C:%s\n' \
#                'AP_C:%s\n' \
#                'Pre_C:%s\n' \
#                'Recall_C:%s\n' \
#                'NDCG_MC:%s\n' \
#                'AP_MC:%s\n' \
#                'Pre_MC:%s\n' \
#                'Recall_MC:%s' % (
#                    label, api_loss.round(6), api_category_loss.round(6), Mashup_category_loss.round(6), ndcg_a.round(6), ap_a.round(6), pre_a.round(6),
#                    recall_a.round(6), ndcg_c.round(6), ap_c.round(6), pre_c.round(6), recall_c.round(6), ndcg_mc.round(6), ap_mc.round(6), pre_mc.round(6), recall_mc.round(6))
#
#         print(info)
#         self.log.write(info + '\n')
#         self.log.flush()
#         return api_loss + api_category_loss + Mashup_category_loss
#
#
#
# if __name__ == "__main__":
#     distill_model()