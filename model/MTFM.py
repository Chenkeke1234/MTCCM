# # -*- conding: utf-8 -*-
# """
# @File   : MTFM.py
# @Time   : 2021/3/15
# @Author : yhduan
# @Desc   : None
# """
#
# import torch.nn as nn
# from torch.utils.data import DataLoader, SubsetRandomSampler
#
# from tools.dataset_class import *
# from tools.metric import metric
# from tools.utils import *
#
# curPath = os.path.abspath(os.path.dirname('__file__'))
# rootPath = os.path.split(curPath)[0]
# sys.path.append(rootPath)
#
#
# class MTFMConfig(object):
#     def __init__(self, ds_config):
#         self.model_name = 'MTFM'
#         self.embed_dim = ds_config.embed_dim
#         self.max_doc_len = ds_config.max_doc_len
#         self.dropout = 0.2
#         self.num_category = ds_config.num_category
#         self.feature_dim = 8
#         self.num_kernel = 256
#         self.dropout = 0.2
#         self.kernel_size = [2, 3, 4, 5]
#         self.num_mashup = ds_config.num_mashup
#         self.num_api = ds_config.num_api
#         self.vocab_size = ds_config.vocab_size
#         self.embed = ds_config.embed
#         self.lr = 1e-3
#         self.batch_size = 128
#         self.device = ('cuda' if torch.cuda.is_available() else 'cpu')
#
#
# class MTFM(nn.Module):
#     def __init__(self, config):
#         super(MTFM, self).__init__()
#         if config.embed is not None:
#             self.embedding = nn.Embedding.from_pretrained(config.embed, freeze=False)
#         else:
#             self.embedding = nn.Embedding(config.vocab_size, config.embed_dim, padding_idx=config.vocab_size - 1)
#
#         self.sc_convs = nn.ModuleList([
#             nn.Sequential(nn.Conv1d(in_channels=config.embed_dim,
#                                     out_channels=config.num_kernel,
#                                     kernel_size=h),
#                           nn.ReLU(),
#                           nn.MaxPool1d(kernel_size=config.max_doc_len - h + 1))
#             for h in config.kernel_size
#         ])
#         self.sc_fcl = nn.Linear(in_features=config.num_kernel * len(config.kernel_size),
#                                 out_features=config.num_api)
#
#         self.fic_fc = nn.Linear(in_features=config.num_kernel * len(config.kernel_size),
#                                 out_features=config.feature_dim)
#         self.fic_api_feature_embedding = nn.Parameter(torch.rand(config.feature_dim, config.num_api))
#         self.fic_mlp = nn.Sequential(
#             nn.Linear(config.feature_dim * 2, config.feature_dim),
#             nn.Linear(config.feature_dim, 1),
#             nn.Tanh()
#         )
#         self.fic_fcl = nn.Linear(config.num_api * 2, config.num_api)
#
#         self.fusion_layer = nn.Linear(config.num_api * 2, config.num_api)
#
#         self.api_task_layer = nn.Linear(config.num_api, config.num_api)
#         self.category_task_layer = nn.Linear(config.num_api, config.num_category)
#
#         self.dropout = nn.Dropout(config.dropout)
#         self.logistic = nn.Sigmoid()
#         self.tanh = nn.Tanh()
#         self.relu = nn.ReLU()
#
#     def init_weight(self):
#         nn.init.kaiming_normal_(self.fic_api_feature_embedding)
#
#     def forward(self, mashup_des):
#         # semantic component
#         embed = self.embedding(mashup_des)
#         embed = embed.permute(0, 2, 1)
#         e = [conv(embed) for conv in self.sc_convs]
#         e = torch.cat(e, dim=2)
#         e = e.view(e.size(0), -1)
#         u_sc = self.sc_fcl(e)
#         # u_sc = self.tanh(u_sc)
#
#         # feature interaction component
#         u_sc_trans = self.fic_fc(e)
#         u_mm = torch.matmul(u_sc_trans, self.fic_api_feature_embedding)
#         u_concate = []
#         for u_sc_single in u_sc_trans:
#             u_concate_single = torch.cat(
#                 (u_sc_single.repeat(self.fic_api_feature_embedding.size(1), 1), self.fic_api_feature_embedding.t()),
#                 dim=1)
#             u_concate.append(self.fic_mlp(u_concate_single).squeeze())
#         u_mlp = torch.cat(u_concate).view(u_mm.size(0), -1)
#         u_fic = self.fic_fcl(torch.cat((u_mm, u_mlp), dim=1))
#         u_fic = self.tanh(u_fic)
#
#         # fusion layer
#         u_mmf = self.fusion_layer(torch.cat((u_sc, u_fic), dim=1))
#
#         # dropout
#         u_mmf = self.dropout(u_mmf)
#
#         # api-specific task layer
#         y_m = self.api_task_layer(u_mmf)
#
#         # mashup category-specific task layer
#         z_m = self.category_task_layer(u_mmf)
#
#         return self.logistic(y_m), self.logistic(z_m)
#
#
# class Train(object):
#     def __init__(self, input_model, input_config, train_iter, test_iter, val_iter, case_iter, log, input_ds,
#                  model_path=None):
#         self.model = input_model
#         self.config = input_config
#         self.train_iter = train_iter
#         self.test_iter = test_iter
#         self.val_iter = val_iter
#         self.case_iter = case_iter
#         self.api_cri = torch.nn.BCELoss()
#         self.cate_cri = torch.nn.BCELoss()
#         self.optim = torch.optim.Adam(model.parameters(), lr=self.config.lr)
#         self.epoch = 100
#         self.top_k_list = [1, 5, 10, 15, 20, 25, 30]
#         self.log = log
#         self.ds = input_ds
#         if model_path:
#             self.model_path = model_path
#         else:
#             self.model_path = 'checkpoint/%s.pth' % self.config.model_name
#         self.early_stopping = EarlyStopping(patience=7, path=self.model_path)
#
#     def train(self):
#
#         data_iter = self.train_iter
#         self.model.train()
#         print('Start training ...')
#
#         for epoch in range(self.epoch):
#
#             api_loss = []
#             category_loss = []
#
#             for batch_idx, batch_data in enumerate(data_iter):
#                 # batch_data: index, des, category_performance, used_api
#                 index = batch_data[0].to(self.config.device)
#                 des = batch_data[1].to(self.config.device)
#                 category_target = batch_data[2].float().to(self.config.device)
#                 api_target = batch_data[3].float().to(self.config.device)
#
#                 self.optim.zero_grad()
#                 api_pred, category_pred = self.model(des)
#
#                 api_loss_ = self.api_cri(api_pred, api_target)
#                 category_loss_ = self.cate_cri(category_pred, category_target)
#                 loss_ = category_loss_ + api_loss_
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
#                 des = batch_data[1].to(self.config.device)
#                 category_target = batch_data[2].float().to(self.config.device)
#                 api_target = batch_data[3].float().to(self.config.device)
#                 api_pred, category_pred = self.model(des)
#                 api_loss_ = self.api_cri(api_pred, api_target)
#                 category_loss_ = self.cate_cri(category_pred, category_target)
#                 api_loss.append(api_loss_.item())
#                 category_loss.append(category_loss_.item())
#
#                 api_pred = api_pred.cpu().detach()
#                 category_pred = category_pred.cpu().detach()
#
#                 ndcg_, recall_, ap_, pre_ = metric(batch_data[3], api_pred.cpu(), top_k_list=self.top_k_list)
#                 ndcg_a += ndcg_
#                 recall_a += recall_
#                 ap_a += ap_
#                 pre_a += pre_
#
#                 ndcg_, recall_, ap_, pre_ = metric(batch_data[2], category_pred.cpu(), top_k_list=self.top_k_list)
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
#     def case_analysis(self):
#         case_path = 'case/{0}.json'.format(config.model_name)
#         a_case = open(case_path, mode='w')
#         case_path = 'case/{0}_c.json'.format(config.model_name)
#         c_case = open(case_path, mode='w')
#         api_case = []
#         cate_case = []
#         self.model.eval()
#         with torch.no_grad():
#
#             for batch_idx, batch_data in enumerate(self.case_iter):
#                 index = batch_data[0].to(self.config.device)
#                 des = batch_data[1].to(self.config.device)
#                 category_target = []
#                 for category_data in batch_data[2]:
#                     if isinstance(category_data.nonzero().squeeze().tolist(), list):
#                         category_target.append(category_data.nonzero().squeeze().tolist())
#                     else:
#                         category_target.append([category_data.nonzero().squeeze().tolist()])
#                 api_target = []
#                 for api_data in batch_data[3]:
#                     if isinstance(api_data.nonzero().squeeze().tolist(), list):
#                         api_target.append(api_data.nonzero().squeeze().tolist())
#                     else:
#                         api_target.append([api_data.nonzero().squeeze().tolist()])
#                 api_pred_, category_pred_ = self.model(des)
#                 api_pred_ = api_pred_.cpu().argsort(descending=True)[:, :5].tolist()
#                 category_pred_ = category_pred_.cpu().argsort(descending=True)[:, :5].tolist()
#                 for i, api_tuple in enumerate(zip(api_target, api_pred_)):
#                     target = []
#                     pred = []
#                     name = self.ds.mashup_ds.name[index[i].cpu().tolist()]
#                     for t in api_tuple[0]:
#                         target.append(self.ds.mashup_ds.used_api_mlb.classes_[t])
#                     for t in api_tuple[1]:
#                         pred.append(self.ds.mashup_ds.used_api_mlb.classes_[t])
#                     api_case.append((name, target, pred))
#                 for i, cate_tuple in enumerate(zip(category_target, category_pred_)):
#                     target = []
#                     pred = []
#                     name = self.ds.mashup_ds.name[index[i].cpu().tolist()]
#                     for t in cate_tuple[0]:
#                         target.append(self.ds.mashup_ds.category_mlb.classes_[t])
#                     for t in cate_tuple[1]:
#                         pred.append(self.ds.mashup_ds.category_mlb.classes_[t])
#                     cate_case.append((name, target, pred))
#         json.dump(api_case, a_case)
#         json.dump(cate_case, c_case)
#         a_case.close()
#         c_case.close()
#
#
#
#
# if __name__ == '__main__':
#     # load ds
#     print('Start ...')
#     start_time = time.time()
#     now = time.time()
#     # mashup_ds = MashupDataset()
#     # description_max_length = max(len(sublist) for sublist in mashup_ds.description)
#     # api_ds = ApiDataset()
#     ds = TextDataset()
#     # ds.mashup_ds.description = mashup_ds.description
#     print('Time for loading dataset: ', get_time(now))
#
#     # initial
#     train_idx, val_idx, test_idx = get_indices(ds.mashup_ds)  # list[6808,534,...]
#     config = MTFMConfig(ds)
#     model = MTFM(config)
#     model.to(config.device)
#     train_iter = DataLoader(ds.mashup_ds, batch_size=config.batch_size, sampler=SubsetRandomSampler(train_idx))
#     val_iter = DataLoader(ds.mashup_ds, batch_size=len(val_idx), sampler=SubsetRandomSampler(val_idx))
#     test_iter = DataLoader(ds.mashup_ds, batch_size=len(test_idx), sampler=SubsetRandomSampler(test_idx))
#     case_iter = DataLoader(ds.mashup_ds, batch_size=len(ds.mashup_ds))
#
#
#     # training
#     now = int(time.time())
#     timeStruct = time.localtime(now)
#     strTime = time.strftime("%Y-%m-%d", timeStruct)
#     log_path = 'log/{0}.log'.format(config.model_name)
#     log = open(log_path, mode='a')
#     log.write(strTime + '\n')
#     log.flush()
#
#     # model_path = 'checkpoint/%s.pth' % config.model_name
#     # model.load_state_dict(torch.load(model_path, map_location=config.device))
#     train_func = Train(input_model=model,
#                        input_config=config,
#                        train_iter=train_iter,
#                        test_iter=test_iter,
#                        val_iter=val_iter,
#                        case_iter=case_iter,
#                        log=log,
#                        input_ds=ds)
#     # training
#     train_func.train()
#
#     # testing
#     train_func.evaluate(test=True)
#
#     train_func.case_analysis()
#     log.close()

"""
#api预测+mashup类别预测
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

        # 任务层
        self.api_task_layer = nn.Linear(config.feature_dim, config.num_api)
        self.category_task_layer = nn.Linear(config.feature_dim, config.num_category)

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


        api_output = self.api_roberta(input_ids=api_des["input_ids"],
                                      attention_mask=api_des["attention_mask"])
        api_hidden = api_output.last_hidden_state.mean(dim=1)  # (num_api, hidden_dim)
        api_context = self.api_fc(api_hidden)  # 投影到 feature_dim

        # 计算 Attention 相关性
        mashup_api_attention, _ = self.multihead_attention(mashup_context.unsqueeze(0),  # (1, batch_size, feature_dim)
                                                           api_context.unsqueeze(0),  # (1, num_api, feature_dim)
                                                           api_context.unsqueeze(0))  # (1, num_api, feature_dim)
        mashup_api_attention = mashup_api_attention.squeeze(0)  # (batch_size, feature_dim)

        # 结合 API 交互信息
        mashup_api_fusion = self.dropout(mashup_api_attention)

        # 任务输出
        y_m = self.api_task_layer(mashup_api_fusion)  # API 预测
        z_m = self.category_task_layer(mashup_api_fusion)  # 类别预测

        return self.logistic(y_m), self.logistic(z_m)


class Train(object):
    def __init__(self, input_model, input_config, train_iter, test_iter, val_iter, case_iter, log, input_ds,
                 model_path=None):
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
        self.ds = input_ds  #在Train中没有使用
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
            api_loss = []
            category_loss = []

            for batch_idx, batch_data in enumerate(data_iter):
                index = batch_data[0].to(self.config.device)
                des = {
                    "input_ids": batch_data[1].to(self.config.device),  # batch_data[0]调用__getitem__
                    "attention_mask": batch_data[2].to(self.config.device)
                }
                api_des = {
                    "input_ids": batch_data[5].to(self.config.device),
                    "attention_mask": batch_data[6].to(self.config.device)
                }
                category_target = batch_data[3].float().to(self.config.device)
                api_target = batch_data[4].float().to(self.config.device)

                self.optim.zero_grad()
                api_pred, category_pred = self.model(des, api_des)

                api_loss_ = self.api_cri(api_pred, api_target)
                category_loss_ = self.cate_cri(category_pred, category_target)
                loss_ = category_loss_ + api_loss_
                loss_.backward()
                self.optim.step()
                api_loss.append(api_loss_.item())
                category_loss.append(category_loss_.item())

            api_loss = np.average(api_loss)
            category_loss = np.average(category_loss)

            info = '[Epoch:%s] ApiLoss:%s CateLoss:%s' % (epoch + 1, api_loss.round(6), category_loss.round(6))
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
"""

"""
# 单独预测api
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

        # 任务层
        self.api_task_layer = nn.Linear(config.feature_dim, config.num_api)
        # self.category_task_layer = nn.Linear(config.feature_dim, config.num_category)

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

        api_output = self.api_roberta(input_ids=api_des["input_ids"],
                                      attention_mask=api_des["attention_mask"])
        api_hidden = api_output.last_hidden_state.mean(dim=1)  # (num_api, hidden_dim)
        api_context = self.api_fc(api_hidden)  # 投影到 feature_dim

        # 计算 Attention 相关性
        mashup_api_attention, _ = self.multihead_attention(mashup_context.unsqueeze(0),
                                                           api_context.unsqueeze(0),
                                                           api_context.unsqueeze(0))
        mashup_api_attention = mashup_api_attention.squeeze(0)

        # 结合 API 交互信息
        mashup_api_fusion = self.dropout(mashup_api_attention)

        # 任务输出（只保留 API 预测）
        y_m = self.api_task_layer(mashup_api_fusion)

        return self.logistic(y_m)  # 只返回 API 预测

class Train(object):
    def __init__(self, input_model, input_config, train_iter, test_iter, val_iter, case_iter, log, input_ds,
                 model_path=None):
        self.model = input_model
        self.config = input_config
        self.train_iter = train_iter
        self.test_iter = test_iter
        self.val_iter = val_iter
        self.case_iter = case_iter
        self.api_cri = torch.nn.BCELoss()  # 只保留 API 任务的损失函数
        self.optim = torch.optim.AdamW(model.parameters(), lr=self.config.lr)
        self.epoch = 100
        self.top_k_list = [1, 5, 10, 15, 20, 25, 30]
        self.log = log
        self.ds = input_ds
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
            api_loss = []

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

                self.optim.zero_grad()
                api_pred = self.model(des, api_des)  # 只返回 API 预测

                api_loss_ = self.api_cri(api_pred, api_target)
                api_loss_.backward()
                self.optim.step()
                api_loss.append(api_loss_.item())

            api_loss = np.average(api_loss)

            info = '[Epoch:%s] ApiLoss:%s' % (epoch + 1, api_loss.round(6))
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

        ndcg_a = np.zeros(len(self.top_k_list))
        recall_a = np.zeros(len(self.top_k_list))
        ap_a = np.zeros(len(self.top_k_list))
        pre_a = np.zeros(len(self.top_k_list))

        api_loss = []

        num_batch = len(data_iter)

        with torch.no_grad():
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

                api_pred = self.model(des, api_des)

                api_loss_ = self.api_cri(api_pred, api_target)
                api_loss.append(api_loss_.item())

                api_pred = api_pred.cpu().detach()
                ndcg_, recall_, ap_, pre_ = metric(batch_data[4], api_pred.cpu(), top_k_list=self.top_k_list)
                ndcg_a += ndcg_
                recall_a += recall_
                ap_a += ap_
                pre_a += pre_

        api_loss = np.average(api_loss)
        ndcg_a /= num_batch
        recall_a /= num_batch
        ap_a /= num_batch
        pre_a /= num_batch

        info = '[%s] ApiLoss:%s\n' \
               'NDCG_A:%s\n' \
               'AP_A:%s\n' \
               'Pre_A:%s\n' \
               'Recall_A:%s' % (
                   label, api_loss.round(6), ndcg_a.round(6), ap_a.round(6), pre_a.round(6), recall_a.round(6))

        print(info)
        self.log.write(info + '\n')
        self.log.flush()
        return api_loss
"""

# -*- conding: utf-8 -*-
"""
@File   : MTFM.py
@Time   : 2021/3/15
@Author : Kezhou Chen
@Desc   : None
"""

from tools.dataset_class import *
from tools.metric import metric
from tools.utils import *
from torch.nn.utils.rnn import pad_sequence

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
        self.model_name = 'MTFM'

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

"""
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
            api_loss = []
            category_loss = []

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

                self.optim.zero_grad()
                api_pred, category_pred = self.model(des, api_des)

                api_loss_ = self.api_cri(api_pred, api_target)
                category_loss_ = self.cate_cri(category_pred, category_target)  # 计算 API 类别损失
                loss_ = api_loss_ + category_loss_
                loss_.backward()
                self.optim.step()
                api_loss.append(api_loss_.item())
                category_loss.append(category_loss_.item())

            api_loss = np.average(api_loss)
            category_loss = np.average(category_loss)

            info = '[Epoch:%s] ApiLoss:%s CateLoss:%s' % (epoch + 1, api_loss.round(6), category_loss.round(6))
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

"""


# api预测+api类别预测+Mashup类别预测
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
            api_loss = []
            api_category_loss = []
            Mashup_category_loss = []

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
                api_category_target = batch_data[3].float().to(self.config.device)  # API 的类别标签
                Mashup_category_target = batch_data[7].float().to(self.config.device)  # Mashup 的类别标签

                self.optim.zero_grad()
                api_pred, api_category_pred, Mashup_category_pred = self.model(des, api_des)

                api_loss_ = self.api_cri(api_pred, api_target)
                Mashup_category_loss_ = self.cate_cri(Mashup_category_pred, Mashup_category_target)  # 计算 Mashup 类别损失
                api_category_loss_ = self.cate_cri(api_category_pred, api_category_target)  # 计算 API 类别损失
                loss_ = api_loss_ + api_category_loss_ + Mashup_category_loss_
                loss_.backward()
                self.optim.step()
                api_loss.append(api_loss_.item())
                api_category_loss.append(api_category_loss_.item())
                Mashup_category_loss.append(Mashup_category_loss_.item())

            api_loss = np.average(api_loss)
            api_category_loss = np.average(api_category_loss)
            Mashup_category_loss = np.average(Mashup_category_loss)

            info = '[Epoch:%s] ApiLoss:%s ApiCateLoss:%s MapCateLoss:%s' % (epoch + 1, api_loss.round(6), api_category_loss.round(6), Mashup_category_loss.round(6))
            print(info)
            self.log.write(info + '\n')
            self.log.flush()
            val_loss = self.evaluate()
            self.early_stopping(float(val_loss), self.model)

            if self.early_stopping.early_stop:
                print("Early stopping")
                break

        torch.save(self.model.state_dict(), self.model_path)
        print(f"Final MTFM model saved at {self.model_path}")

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
        ndcg_mc = np.zeros(len(self.top_k_list))
        recall_mc = np.zeros(len(self.top_k_list))
        ap_mc = np.zeros(len(self.top_k_list))
        pre_mc = np.zeros(len(self.top_k_list))

        api_loss = []
        api_category_loss = []
        Mashup_category_loss = []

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
                api_category_target = batch_data[3].float().to(self.config.device)
                api_target = batch_data[4].float().to(self.config.device)
                Mashup_target = batch_data[7].float().to(self.config.device)
                api_pred, api_category_pred, Mashup_category_pred = self.model(des, api_des)
                api_loss_ = self.api_cri(api_pred, api_target)
                api_category_loss_ = self.cate_cri(api_category_pred, api_category_target)
                Mashup_category_loss_ = self.cate_cri(Mashup_category_pred, Mashup_target)
                api_loss.append(api_loss_.item())
                api_category_loss.append(api_category_loss_.item())
                Mashup_category_loss.append(Mashup_category_loss_.item())

                api_pred = api_pred.cpu().detach()
                api_category_pred = api_category_pred.cpu().detach()
                Mashup_category_pred = Mashup_category_pred.cpu().detach()



                ndcg_, recall_, ap_, pre_ = metric(batch_data[4], api_pred.cpu(), top_k_list=self.top_k_list)
                ndcg_a += ndcg_
                recall_a += recall_
                ap_a += ap_
                pre_a += pre_

                ndcg_, recall_, ap_, pre_ = metric(batch_data[3], api_category_pred.cpu(), top_k_list=self.top_k_list)
                ndcg_c += ndcg_
                recall_c += recall_
                ap_c += ap_
                pre_c += pre_

                ndcg_, recall_, ap_, pre_ = metric(batch_data[7], Mashup_category_pred.cpu(), top_k_list=self.top_k_list)
                ndcg_mc += ndcg_
                recall_mc += recall_
                ap_mc += ap_
                pre_mc += pre_

        api_loss = np.average(api_loss)
        api_category_loss = np.average(api_category_loss)
        Mashup_category_loss = np.average(Mashup_category_loss)

        ndcg_a /= num_batch
        recall_a /= num_batch
        ap_a /= num_batch
        pre_a /= num_batch
        ndcg_c /= num_batch
        recall_c /= num_batch
        ap_c /= num_batch
        pre_c /= num_batch
        ndcg_mc /= num_batch
        recall_mc /= num_batch
        ap_mc /= num_batch
        pre_mc /= num_batch

        info = '[%s] ApiLoss:%s CateLoss:%s MapCateLoss:%s\n' \
               'NDCG_A:%s\n' \
               'AP_A:%s\n' \
               'Pre_A:%s\n' \
               'Recall_A:%s\n' \
               'NDCG_C:%s\n' \
               'AP_C:%s\n' \
               'Pre_C:%s\n' \
               'Recall_C:%s\n' \
               'NDCG_MC:%s\n' \
               'AP_MC:%s\n' \
               'Pre_MC:%s\n' \
               'Recall_MC:%s' % (
                   label, api_loss.round(6), api_category_loss.round(6), Mashup_category_loss.round(6), ndcg_a.round(6), ap_a.round(6), pre_a.round(6),
                   recall_a.round(6), ndcg_c.round(6), ap_c.round(6), pre_c.round(6), recall_c.round(6), ndcg_mc.round(6), ap_mc.round(6), pre_mc.round(6), recall_mc.round(6))

        print(info)
        self.log.write(info + '\n')
        self.log.flush()
        return api_loss + api_category_loss + Mashup_category_loss


class Fine_MTFM(object):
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
        print('Start Fine-tuning ...')

        for epoch in range(self.epoch):
            api_loss = []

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

                self.optim.zero_grad()
                api_pred, _, _ = self.model(des, api_des)

                loss_ = self.api_cri(api_pred, api_target)
                loss_.backward()
                self.optim.step()
                api_loss.append(loss_.item())

            api_loss = np.average(api_loss)

            info = '[Epoch:%s] ApiLoss:%s' % (epoch + 1, api_loss.round(6))
            print(info)
            self.log.write(info + '\n')
            self.log.flush()
            val_loss = self.evaluate()
            self.early_stopping(float(val_loss), self.model)

            if self.early_stopping.early_stop:
                print("Early stopping")
                break

        # torch.save(self.model.state_dict(), self.model_path)
        # print(f"Final MTFM model saved at {self.model_path}")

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

        api_loss = []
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
                api_target = batch_data[4].float().to(self.config.device)
                api_pred, _, _ = self.model(des, api_des)
                api_loss_ = self.api_cri(api_pred, api_target)
                api_loss.append(api_loss_.item())

                api_pred = api_pred.cpu().detach()


                ndcg_, recall_, ap_, pre_ = metric(batch_data[4], api_pred.cpu(), top_k_list=self.top_k_list)
                ndcg_a += ndcg_
                recall_a += recall_
                ap_a += ap_
                pre_a += pre_

        api_loss = np.average(api_loss)


        ndcg_a /= num_batch
        recall_a /= num_batch
        ap_a /= num_batch
        pre_a /= num_batch

        info = '[%s] ApiLoss:%s\n' \
               'NDCG_A:%s\n' \
               'AP_A:%s\n' \
               'Pre_A:%s\n' \
               'Recall_A:%s\n' % (
                   label, api_loss.round(6), ndcg_a.round(6), ap_a.round(6), pre_a.round(6),
                   recall_a.round(6))

        print(info)
        self.log.write(info + '\n')
        self.log.flush()
        return api_loss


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

    # MTFM_Fine = Fine_MTFM(input_model=model,
    #                       input_config=config,
    #                       train_iter=train_iter,
    #                       test_iter=test_iter,
    #                       val_iter=val_iter,
    #                       case_iter=None,
    #                       log=log,
    #                       input_ds=ds)
    #
    # # 训练
    # MTFM_Fine.train()
    #
    # MTFM_Fine.evaluate(test=True)

    log.close()

# if __name__ == '__main__':
#     print('Start ...')
#     start_time = time.time()
#     mashup_ds = MashupDataset()
#     ds = TextDataset()
#
#     train_idx, val_idx, test_idx = get_indices(ds.mashup_ds)
#     config = MTFMConfig(ds)
#
#     # **第一阶段：训练多任务模型**
#     # model = MTFM(config)
#     teacher_model = MTFM(config)
#     teacher_model.to(config.device)
#
#     train_iter = DataLoader(mashup_ds, batch_size=config.batch_size, sampler=SubsetRandomSampler(train_idx))
#     val_iter = DataLoader(mashup_ds, batch_size=len(val_idx), sampler=SubsetRandomSampler(val_idx))
#     test_iter = DataLoader(mashup_ds, batch_size=len(test_idx), sampler=SubsetRandomSampler(test_idx))
#
#     log = open('log/%s.log' % config.model_name, mode='a')
#     train_func = Train(input_model=teacher_model,
#                        input_config=config,
#                        train_iter=train_iter,
#                        test_iter=test_iter,
#                        val_iter=val_iter,
#                        case_iter=None,
#                        log=log,
#                        input_ds=ds)
#
#     print("Training multi-task model (Teacher Model)...")
#     train_func.train()
#     print("Multi-task model training complete.")
#
#     # **第二阶段：任务蒸馏**
#     print("Starting Task Distillation...")
#     student_model = MTFM_API_ONLY(config)  # 仅 API 预测的模型
#     student_model.to(config.device)
#
#     distill_trainer = TaskDistillationTrainer(
#         teacher_model=teacher_model,
#         student_model=student_model,
#         config=config,
#         train_iter=train_iter
#     )
#
#     distill_trainer.distill_train(epochs=30)
#     print("Task Distillation Complete.")
#
#     # **最终测试 API 预测模型**
#     student_model.eval()
#     print("Evaluating distilled API prediction model...")
#     train_func.evaluate(test=True)
#
#     log.close()


