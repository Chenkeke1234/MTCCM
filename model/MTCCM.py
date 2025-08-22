# # -*- conding: utf-8 -*-
# """
# @File   : MTCCM.py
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
# import torch.nn.functional as F
# from torch.utils.data import DataLoader
# from torch.utils.data.sampler import SubsetRandomSampler
#
# curPath = os.path.abspath(os.path.dirname('__file__'))
# rootPath = os.path.split(curPath)[0]
# sys.path.append(rootPath)
#
#
# class GraphEncoder(nn.Module):
#     def __init__(self, input_dim, output_dim):
#         super(GraphEncoder, self).__init__()
#         self.fc = nn.Linear(input_dim, output_dim)
#
#     def forward(self, X, G):
#         X = X.to(G.device)  # 确保 X 在 G 的设备上
#         X = torch.mm(G, X)  # 传播 API 之间的特征
#         X = self.fc(X)  # 线性变换
#         X = F.relu(X)
#         return X
#
#
# class MTSFMConfig(object):
#     def __init__(self, ds_config):
#         self.model_name = 'MTSFM'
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
# """
# # api预测+api类别预测: Pre_A:0.3278
# class MTSFM(nn.Module):
#     def __init__(self, config):
#         super(MTSFM, self).__init__()
#
#         # RoBERTa 预训练模型
#         self.roberta = RobertaModel.from_pretrained("roberta-base")
#         self.roberta_config = RobertaConfig.from_pretrained("roberta-base")
#
#         # 额外的 RoBERTa 处理 API 描述
#         self.api_roberta = RobertaModel.from_pretrained("roberta-base")
#
#         # API 特征提取层
#         self.api_fc = nn.Linear(self.roberta_config.hidden_size, config.feature_dim)  # [768,512]
#
#         # 多头注意力（Mashup - API 交互）
#         self.multihead_attention = nn.MultiheadAttention(embed_dim=config.feature_dim, num_heads=4)  #[512,]
#
#         # API 类别任务特征提取层
#         self.category_fc = nn.Linear(config.feature_dim, config.feature_dim)  #[512,512]
#
#         # 相似性计算层（Mashup - API 相似性）
#         self.similarity_fc = nn.Linear(config.feature_dim, config.feature_dim)  #[512,512]
#
#         # API 任务 + API 类别任务的任务层
#         self.api_task_layer = nn.Linear(config.feature_dim, config.num_api)  #[512,1647]
#         self.api_category_task_layer = nn.Linear(config.feature_dim, config.num_category)  #[512,499]
#
#         # 门控机制：控制 API 预测如何使用类别信息
#         self.gate_fc = nn.Linear(config.feature_dim * 2, 1)  #[512*3,1]
#
#         # Dropout
#         self.dropout = nn.Dropout(config.dropout)
#
#         # 激活函数
#         self.logistic = nn.Sigmoid()
#
#     def forward(self, mashup_des, api_des):
#
#         # 处理 Mashup 描述
#         mashup_output = self.roberta(input_ids=mashup_des["input_ids"],
#                                      attention_mask=mashup_des["attention_mask"])
#         mashup_hidden = mashup_output.last_hidden_state.mean(dim=1)  # 768
#         mashup_context = self.api_fc(mashup_hidden)  # 512
#
#         # 处理 API 描述
#         api_output = self.api_roberta(input_ids=api_des["input_ids"],
#                                       attention_mask=api_des["attention_mask"])
#         api_hidden = api_output.last_hidden_state.mean(dim=1)
#         api_context = self.api_fc(api_hidden) # 512
#
#         # 计算 API 类别特征
#         category_embedding = self.category_fc(api_context)  # 512
#
#         # 计算 Mashup 和 API 之间的相似性
#         similarity_vector = torch.relu(self.similarity_fc(torch.abs(mashup_context - api_context)))  # 512
#         similarity_vector = self.dropout(
#             similarity_vector / (torch.norm(similarity_vector, p=2, dim=-1, keepdim=True) + 1e-8))  # 512
#
#         # 计算 API 类别感知的相似性 (用 API 类别加权相似性)
#         category_weight = torch.sigmoid(self.category_fc(api_context))  # (batch_size, feature_dim)
#         similarity_vector = similarity_vector * category_weight  # (batch_size, feature_dim)
#
#         # 计算 Mashup 和 API 之间的注意力交互 (使用类别感知的相似性)
#         mashup_api_attention, _ = self.multihead_attention(mashup_context.unsqueeze(0),
#                                                            api_context.unsqueeze(0),
#                                                            similarity_vector.unsqueeze(0))
#         mashup_api_attention = mashup_api_attention.squeeze(0)  # (batch_size, feature_dim)
#
#         # 任务信息融合 (Mashup-API 交互 + API 类别信息)
#         task_fusion = torch.cat([mashup_api_attention, category_embedding], dim=-1)  # (batch_size, 1024)
#         gate = torch.sigmoid(self.gate_fc(task_fusion))  # (batch_size, 1)
#         mashup_api_fusion = gate * mashup_api_attention + (1 - gate) * category_embedding
#
#         # API 预测任务 (Mashup-API 交互 + 类别信息)
#         y_m = self.api_task_layer(mashup_api_fusion)  # (batch_size, num_api)
#
#         # API 类别预测
#         z_m = self.api_category_task_layer(category_embedding)  # (batch_size, num_category)
#
#         return self.logistic(y_m), self.logistic(z_m)
# """
#
# class MTSFM(nn.Module):
#     def __init__(self, config, api_graph):
#         super(MTSFM, self).__init__()
#
#         # 加载 RoBERTa 预训练模型
#         self.roberta = RobertaModel.from_pretrained("roberta-base")
#         self.roberta_config = RobertaConfig.from_pretrained("roberta-base")
#
#         # API RoBERTa（用于 API 描述编码）
#         self.api_roberta = RobertaModel.from_pretrained("roberta-base")
#
#         # API 关系图 G
#         self.api_graph = api_graph.to(config.device)  # API-API 关系图
#         self.graph_encoder = GraphEncoder(config.feature_dim, config.feature_dim).to(config.device)  # GNN 传播层
#
#         # API 描述的特征投影层
#         self.api_fc = nn.Linear(self.roberta_config.hidden_size, config.feature_dim)
#
#         # API 类别任务特征
#         self.category_fc = nn.Linear(config.feature_dim, config.feature_dim)
#
#         # 多头注意力（用于 Mashup 和 API 交互）
#         self.multihead_attention = nn.MultiheadAttention(embed_dim=config.feature_dim, num_heads=4)
#
#         # 相似性表示层
#         self.similarity_fc = nn.Linear(config.feature_dim, config.feature_dim)
#
#         # 任务层（API 任务 + API 类别任务）
#         self.api_task_layer = nn.Linear(config.feature_dim*2, config.num_api)  # 修改为 feature_dim
#         self.api_category_task_layer = nn.Linear(config.feature_dim*2, config.num_category)
#
#         # **注意力权重计算层**
#         self.api_attention_fc = nn.Linear(config.feature_dim, 1)  # (512,1) 计算 API 重要性
#
#         # Attention 门控机制
#         self.att_fc = nn.Linear(config.feature_dim * 2, config.feature_dim)
#         self.category_gate = nn.Linear(config.feature_dim*2, config.feature_dim)
#
#         # Dropout
#         self.dropout = nn.Dropout(config.dropout)
#
#         # 激活函数
#         self.logistic = nn.Sigmoid()
#
#     def forward(self, mashup_des, api_des, api_embedding, I):
#         """
#                mashup_des: Mashup 的描述 (tokenized)
#                api_des: API 的描述 (tokenized)
#                api_embedding: 所有 API 的嵌入 (batch_size, feature_dim)
#                I: 当前 batch 每个 mashup 调度的 API 索引列表 (list of lists)
#         """
#
#         # 处理 Mashup 描述
#         mashup_output = self.roberta(input_ids=mashup_des["input_ids"],
#                                      attention_mask=mashup_des["attention_mask"])
#         mashup_hidden = mashup_output.last_hidden_state.mean(dim=1)
#         mashup_context = self.api_fc(mashup_hidden)
#
#         # 处理 API 描述
#         api_output = self.api_roberta(input_ids=api_des["input_ids"],
#                                       attention_mask=api_des["attention_mask"])
#         api_hidden = api_output.last_hidden_state.mean(dim=1)
#         api_context = self.api_fc(api_hidden)
#
#
#         # # # 直接融合 GNN 计算的 API 嵌入
#         # # api_context = api_context + api_embedding  #(batch_size, 512)
#         #
#         # # 计算 Mashup 和 API 之间的注意力交互
#         # mashup_api_attention, _ = self.multihead_attention(mashup_context.unsqueeze(0),
#         #                                                    api_context.unsqueeze(0),
#         #                                                    api_context.unsqueeze(0))
#         # mashup_api_attention = mashup_api_attention.squeeze(0)
#         #
#         # # 计算 Mashup 和 API 之间的相似性
#         # similarity_vector = self.similarity_fc(mashup_context * api_context)  # 用点积计算相似性
#         # similarity_vector = similarity_vector / (torch.norm(similarity_vector, p=2, dim=-1, keepdim=True) + 1e-8)
#         #
#         # # 让 Attention 动态调整 Mashup-API 交互和相似性
#         # alpha = torch.sigmoid(self.att_fc(torch.cat([mashup_api_attention, similarity_vector], dim=-1)))
#         # mashup_api_fusion = alpha * mashup_api_attention + (1 - alpha) * similarity_vector
#         #
#         # # 计算 API 类别信息
#         # category_embedding = self.category_fc(api_context)
#         # # category_embedding = torch.nn.functional.pad(category_embedding,
#         # #                                              (0, config.feature_dim - category_embedding.shape[1]))
#         # beta = torch.sigmoid(self.category_gate(torch.cat([mashup_api_attention, category_embedding], dim=-1)))
#         # mashup_api_fusion = beta * mashup_api_fusion + (1 - beta) * category_embedding
#
#         # **Step 1: 计算 API 注意力权重**
#         batch_api_embedding_list = []
#         for api_idx in I:
#             if len(api_idx) == 0:
#                 # 该 Mashup 没有 API，填充零向量
#                 batch_api_embedding_list.append(torch.zeros((api_embedding.shape[1],)).to(self.config.device))
#             else:
#                 selected_api_embeddings = api_embedding[api_idx]  # (num_api_for_mashup, feature_dim)
#
#                 # 计算 Mashup 对每个 API 的注意力分数
#                 attn_scores = self.api_attention_fc(selected_api_embeddings)  # (num_api_for_mashup, 1)
#                 attn_weights = torch.softmax(attn_scores, dim=0)  # 归一化
#
#                 # 加权求和 API 嵌入
#                 mashup_api_representation = torch.sum(attn_weights * selected_api_embeddings, dim=0)  # (feature_dim,)
#                 batch_api_embedding_list.append(mashup_api_representation)
#
#         # 转换成 batch tensor
#         batch_api_embedding = torch.stack(batch_api_embedding_list, dim=0)  # (batch_size, feature_dim)
#
#         # **Step 2: Mashup 和 API 交互**
#         mashup_api_attention, _ = self.multihead_attention(mashup_context.unsqueeze(0),
#                                                            batch_api_embedding.unsqueeze(0),
#                                                            batch_api_embedding.unsqueeze(0))
#         mashup_api_attention = mashup_api_attention.squeeze(0)
#
#         # **Step 3: Mashup 和 API 融合**
#         y_m = self.api_task_layer(torch.cat([mashup_api_attention, batch_api_embedding], dim=-1))
#
#         # # API 任务预测
#         # y_m = self.api_task_layer(mashup_api_fusion)
#
#         # API 类别任务
#         z_m = self.api_category_task_layer(torch.cat([api_context, batch_api_embedding], dim=-1))
#
#
#         return self.logistic(y_m), self.logistic(z_m)
#
#
# class Train(object):
#     def __init__(self, input_model, input_config, train_iter, test_iter, val_iter, case_iter, log, input_ds, api_graph, api_emb, uesd_api_index, model_path=None):
#         self.model = input_model
#         self.config = input_config
#         self.train_iter = train_iter
#         self.test_iter = test_iter
#         self.val_iter = val_iter
#         self.case_iter = case_iter
#         self.api_graph = api_graph.to(self.config.device)  # 传入 API 关系图
#         self.api_embeddings = api_emb.to(self.config.device)
#         self.uesd_api_index = uesd_api_index
#         self.api_cri = torch.nn.BCELoss()
#         self.cate_cri = torch.nn.BCELoss()
#         self.optim = torch.optim.AdamW(model.parameters(), lr=self.config.lr)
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
#             category_loss = []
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
#                 category_target = batch_data[3].float().to(self.config.device)  # API 的类别标签
#
#                 # 计算 API 关系嵌入
#                 api_embedding = self.model.graph_encoder(self.api_embeddings.to(self.config.device), self.api_graph.to(self.config.device))
#
#                 I = np.array(mashup_ds.converted_list)[index.tolist()]
#
#
#                 self.optim.zero_grad()
#                 api_pred, category_pred = self.model(des, api_des, api_embedding, I)
#
#                 api_loss_ = self.api_cri(api_pred, api_target)
#                 category_loss_ = self.cate_cri(category_pred, category_target)  # 计算 API 类别损失
#                 loss_ = api_loss_ + category_loss_
#                 loss_.backward()
#                 self.optim.step()
#                 api_loss.append(api_loss_.item())
#                 category_loss.append(category_loss_.item())
#
#             api_loss = np.average(api_loss)
#             category_loss = np.average(category_loss)
#
#             info = '[Epoch:%s] ApiLoss:%s CateLoss:%s' % (epoch + 1, api_loss.round(6), category_loss.round(6))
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
#
#         api_loss = []
#         category_loss = []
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
#                 category_target = batch_data[3].float().to(self.config.device)
#                 api_target = batch_data[4].float().to(self.config.device)
#                 # 计算 API 关系嵌入
#                 api_embedding = self.model.graph_encoder(self.api_embeddings.to(self.config.device), self.api_graph.to(self.config.device))
#
#                 I = np.array(mashup_ds.converted_list)[index.tolist()]
#                 flattened_list = np.concatenate(I).tolist()
#                 # **取出当前 batch 相关 API 的嵌入**
#                 batch_api_embedding = api_embedding[flattened_list]  # (batch_size, feature_dim)
#                 api_pred, category_pred = self.model(des, api_des, batch_api_embedding)
#                 api_loss_ = self.api_cri(api_pred, api_target)
#                 category_loss_ = self.cate_cri(category_pred, category_target)
#                 api_loss.append(api_loss_.item())
#                 category_loss.append(category_loss_.item())
#
#                 api_pred = api_pred.cpu().detach()
#                 category_pred = category_pred.cpu().detach()
#
#                 ndcg_, recall_, ap_, pre_ = metric(batch_data[4], api_pred.cpu(), top_k_list=self.top_k_list)
#                 ndcg_a += ndcg_
#                 recall_a += recall_
#                 ap_a += ap_
#                 pre_a += pre_
#
#                 ndcg_, recall_, ap_, pre_ = metric(batch_data[3], category_pred.cpu(), top_k_list=self.top_k_list)
#                 ndcg_c += ndcg_
#                 recall_c += recall_
#                 ap_c += ap_
#                 pre_c += pre_
#
#         api_loss = np.average(api_loss)
#         category_loss = np.average(category_loss)
#
#         ndcg_a /= num_batch
#         recall_a /= num_batch
#         ap_a /= num_batch
#         pre_a /= num_batch
#         ndcg_c /= num_batch
#         recall_c /= num_batch
#         ap_c /= num_batch
#         pre_c /= num_batch
#
#         info = '[%s] ApiLoss:%s CateLoss:%s\n' \
#                'NDCG_A:%s\n' \
#                'AP_A:%s\n' \
#                'Pre_A:%s\n' \
#                'Recall_A:%s\n' \
#                'NDCG_C:%s\n' \
#                'AP_C:%s\n' \
#                'Pre_C:%s\n' \
#                'Recall_C:%s' % (
#                    label, api_loss.round(6), category_loss.round(6), ndcg_a.round(6), ap_a.round(6), pre_a.round(6),
#                    recall_a.round(6), ndcg_c.round(6), ap_c.round(6), pre_c.round(6), recall_c.round(6))
#
#         print(info)
#         self.log.write(info + '\n')
#         self.log.flush()
#         return api_loss + category_loss
#
#
# def build_api_graph(api_names, api_categories):
#     """
#     构建 API-API 关系图，并返回邻接矩阵的 PyTorch Tensor 和 API 初始嵌入
#
#     参数:
#     - api_names (list): API 名称列表
#     - api_categories (list): 对应的 API 类别列表
#
#     返回:
#     - api_graph_tensor (torch.Tensor): API 关系图的邻接矩阵张量
#     - api_embeddings (torch.Tensor): API 的初始嵌入矩阵 (num_api, feature_dim)
#     - api_index (dict): API 名称到索引的映射字典
#     """
#     # 确保 API 名称和类别列表长度匹配
#     assert len(api_names) == len(api_categories), "API 名称与类别数据长度不匹配"
#
#     # 构建 API -> 类别 映射
#     api_to_category = {api[0]: categories for api, categories in zip(api_names, api_categories)}
#
#     # 构建 类别 -> API 反向映射
#     category_to_api = {}
#     for api, categories in api_to_category.items():
#         for category in categories:
#             if category not in category_to_api:
#                 category_to_api[category] = []
#             category_to_api[category].append(api)
#
#     # 创建无向图
#     G = nx.Graph()
#
#     # 添加 API 节点
#     for api in api_to_category.keys():
#         G.add_node(api)
#
#     # 添加 API 之间的边，如果它们共享相同类别
#     for category, apis in category_to_api.items():
#         if len(apis) > 1:
#             for i in range(len(apis)):
#                 for j in range(i + 1, len(apis)):
#                     api1, api2 = apis[i], apis[j]
#                     if G.has_edge(api1, api2):
#                         G[api1][api2]['weight'] += 1  # 共享多个类别增加权重
#                     else:
#                         G.add_edge(api1, api2, weight=1)  # 初始权重为 1
#
#     # 获取 API 名称列表（保证索引顺序）
#     api_list = list(api_to_category.keys())
#     num_api = len(api_list)
#
#     # 创建 API 索引映射（API 名称 → 索引）
#     api_index = {api: idx for idx, api in enumerate(api_list)}
#
#     # 初始化邻接矩阵
#     adj_matrix = np.zeros((num_api, num_api))
#
#     # 遍历图的边，填充邻接矩阵
#     for api1, api2, data in G.edges(data=True):
#         idx1, idx2 = api_index[api1], api_index[api2]
#         adj_matrix[idx1, idx2] = data["weight"]
#         adj_matrix[idx2, idx1] = data["weight"]  # 无向图，矩阵对称
#
#     # 归一化邻接矩阵，防止数值过大
#     if np.max(adj_matrix) > 0:
#         adj_matrix = adj_matrix / np.max(adj_matrix)
#
#     # 转换为 PyTorch 张量
#     api_graph_tensor = torch.tensor(adj_matrix, dtype=torch.float32)
#
#     # 生成 API 的初始嵌入 (这里随机初始化，实际可以用 RoBERTa 计算)
#     feature_dim = 512  # 假设特征维度为 512
#     api_embeddings = torch.randn((num_api, feature_dim), dtype=torch.float32)
#
#     return api_graph_tensor, api_embeddings
#
#
# if __name__ == '__main__':
#     # 加载数据集
#     print('Start ...')
#     start_time = time.time()
#     mashup_ds = MashupDataset()
#     ds = TextDataset()
#     api_G, api_emb  = build_api_graph(ds.api_ds.used_api,ds.api_ds.category)
#
#     print('Time for loading dataset: ', time.time() - start_time)
#
#     # 初始化
#     train_idx, val_idx, test_idx = get_indices(ds.mashup_ds)
#     config = MTSFMConfig(ds)
#     model = MTSFM(config,api_G)
#     model.to(config.device)
#
#     train_iter = DataLoader(mashup_ds, batch_size=config.batch_size, sampler=SubsetRandomSampler(train_idx))  #原数据不变增加了抽样索引
#     val_iter = DataLoader(mashup_ds, batch_size=len(val_idx), sampler=SubsetRandomSampler(val_idx))
#     test_iter = DataLoader(mashup_ds, batch_size=len(test_idx), sampler=SubsetRandomSampler(test_idx))
#     case_iter = DataLoader(mashup_ds, batch_size=len(ds.mashup_ds))
#
#
#     now = int(time.time())
#     timeStruct = time.localtime(now)
#     strTime = time.strftime("%Y-%m-%d", timeStruct)
#     log_path = 'log/%s.log' % config.model_name
#     log = open(log_path, mode='a')
#     log.write(strTime + '\n')
#     log.flush()
#
#     train_func = Train(input_model=model,
#                        input_config=config,
#                        train_iter=train_iter,
#                        test_iter=test_iter,
#                        val_iter=val_iter,
#                        case_iter=None,
#                        log=log,
#                        input_ds=ds,
#                        api_graph=api_G,
#                        api_emb=api_emb,
#                        uesd_api_index = mashup_ds.converted_list
#                        )
#
#     # 训练
#     train_func.train()
#
#     # 测试
#     train_func.evaluate(test=True)
#
#     log.close()

# -*- conding: utf-8 -*-
"""
@File   : MTCCM.py
@Time   : 2021/3/15
@Author : Kezhou Chen
@Desc   : None
"""


import torch
import torch.nn as nn
from transformers import RobertaModel, RobertaConfig, RobertaTokenizer
import numpy as np
import os
import sys
import time
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
import torch.nn.functional as F

curPath = os.path.abspath(os.path.dirname('__file__'))
rootPath = os.path.split(curPath)[0]
sys.path.append(rootPath)

from tools.dataset_class import *
from tools.metric import metric
from tools.utils import *
from torch.nn.utils.rnn import pad_sequence

class MTFMConfig(object):
    def __init__(self, ds_config):
        self.model_name = 'MTCCM'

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
        self.batch_size = 16  # 计算开销大，batch size 适当减小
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
        self.multihead_attention = nn.MultiheadAttention(embed_dim=config.feature_dim, num_heads=4)

        # 任务层（API 任务 + API 类别任务）
        self.api_task_layer = nn.Linear(config.feature_dim, config.num_api)
        self.api_category_task_layer = nn.Linear(config.feature_dim, config.num_category)  # 用于 API 类别预测

        # Dropout
        self.dropout = nn.Dropout(config.dropout)

        # 激活函数
        self.logistic = nn.Sigmoid()

        # # **API 任务权重**
        # self.api_weight = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        # # **类别预测任务权重（依赖 API 权重）**
        # self.category_weight = nn.Parameter(torch.tensor(0.2, requires_grad=True))  # α=0.5 可调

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

    def train(self):
        data_iter = self.train_iter
        self.model.train()
        print('Start training ...')

        for epoch in range(self.epoch):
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
                bias_weight = 1.4  # 偏向 API 任务
                for i, param in enumerate(self.model.parameters()):
                    if param.grad is not None:
                        g1, g2 = api_grads[i], category_grads[i]
                        cosine_sim = torch.cosine_similarity(g1.view(-1), g2.view(-1), dim=0)
                        if cosine_sim < 0:  # 存在冲突
                            g1_proj = g1 - (torch.dot(g1.view(-1), g2.view(-1)) / torch.norm(g2.view(-1)) ** 2) * g2
                            g2_proj = g2 - (torch.dot(g2.view(-1), g1.view(-1)) / torch.norm(g1.view(-1)) ** 2) * g1
                            param.grad = (g1_proj + g2_proj) / 2  # 计算平均梯度
                        else:
                            # param.grad = (g1 + g2) / 2  # 正相关时直接取平均梯度
                            param.grad = ((bias_weight * g1) + g2) / (bias_weight + 1)  # 正相关时 API 任务占更大权重

                # 更新参数
                self.optim.step()

                api_loss_list.append(api_loss.item())
                category_loss_list.append(category_loss.item())

            api_loss_ = np.average(api_loss_list)
            category_loss_ = np.average(category_loss_list)

            info = '[Epoch:%s] ApiLoss:%s CateLoss:%s Bias_weight:%s' % (epoch + 1, api_loss_.round(6), category_loss_.round(6), bias_weight)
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
    # 加载数据集
    print('Start ...')
    start_time = time.time()
    mashup_ds = MashupDataset()
    ds = TextDataset()

    print('Time for loading dataset: ', time.time() - start_time)

    # 初始化
    train_idx, val_idx, test_idx = get_indices(ds.mashup_ds)
    config = MTFMConfig(ds)
    model = MTFM(config)
    model.to(config.device)

    train_iter = DataLoader(mashup_ds, batch_size=config.batch_size, sampler=SubsetRandomSampler(train_idx))  #原数据不变增加了抽样索引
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

    train_func = Train(input_model=model,
                       input_config=config,
                       train_iter=train_iter,
                       test_iter=test_iter,
                       val_iter=val_iter,
                       case_iter=None,
                       log=log,
                       input_ds=ds)

    # 训练
    train_func.train()

    # 测试
    train_func.evaluate(test=True)

    log.close()