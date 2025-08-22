import json
import os
import sys
import re
from random import randint, choice
import pickle
import torch
from sklearn.preprocessing import MultiLabelBinarizer
from torchtext.vocab import GloVe, build_vocab_from_iterator
import warnings
from torch.utils.data import Dataset, DataLoader
from tools.utils import tokenize
from transformers import RobertaModel, RobertaConfig, RobertaTokenizer
import networkx as nx
import numpy as np

warnings.filterwarnings('ignore')

curPath = os.path.abspath(os.path.dirname('__file__'))
rootPath = os.path.split(curPath)[0]
sys.path.append(rootPath)


# class MashupDataset(Dataset):
#     def __init__(self, all_api=False):
#         super().__init__()
#         with open(rootPath + '/data/mashup_name.json', 'r') as f:
#             self.name = json.load(f)
#         with open(rootPath + '/data/mashup_description.json', 'r') as f:
#             self.description = json.load(f)
#         # with open(rootPath + '/data/MA_D_RE_updated.txt', 'r', encoding='utf-8') as file:
#         #     self.descr = file.readlines()
#         with open(rootPath + '/data/mashup_category.json', 'r') as f:
#             self.category = json.load(f)
#         with open(rootPath + '/data/mashup_used_api.json', 'r') as f:
#             self.used_api = json.load(f)
#         with open(rootPath + '/data/category_list.json', 'r') as f:
#             category_list = json.load(f)
#
#         if all_api:
#             with open(rootPath + '/data/api_name.json', 'r') as f:
#                 api_list = json.load(f)
#         else:
#             with open(rootPath + '/data/used_api_list.json', 'r') as f:
#                 api_list = json.load(f)
#         self.num_api = len(api_list)
#         self.num_category = len(category_list)
#         self.category_mlb = MultiLabelBinarizer()
#         self.category_mlb.fit([category_list])
#         self.used_api_mlb = MultiLabelBinarizer()
#         self.used_api_mlb.fit([api_list])
#         self.des_lens = []
#         self.descr_lens = []
#         self.category_token = []
#         for des in self.description:
#             self.des_lens.append(len(des) if len(des) < 50 else 50)
#
#         # for desc in self.descr:
#         #     self.descr_lens.append(len(list(desc)) if len(des) < 256 else 256)
#
#
#     def __len__(self):
#         return len(self.name)
#
#     def __getitem__(self, index):
#         if torch.is_tensor(index):  # torch.is_tensor()如果传递的对象是PyTorch张量，则方法返回True
#             index = index.tolist()  # 返回列表或者数字
#         description = self.description[index]
#         category_tensor = torch.tensor(self.category_mlb.transform([self.category[index]]), dtype=torch.long).squeeze()
#         used_api_tensor = torch.tensor(self.used_api_mlb.transform([self.used_api[index]]), dtype=torch.long).squeeze()
#         des_len = torch.tensor(self.des_lens[index])
#         category_token = torch.LongTensor(self.category_token[index])
#         return torch.tensor(index).long(), torch.tensor(
#             description).long(), category_tensor, used_api_tensor, des_len, category_token
#
#
# class ApiDataset(Dataset):
#     def __init__(self, all_api=False):
#         super().__init__()
#         with open(rootPath + '/data/api_name.json', 'r') as f:
#             name = json.load(f)
#         with open("../kgapi/ent_emb.pkl", "rb") as tf:
#             self.emb_dict = pickle.load(tf)
#         with open(rootPath + '/data/api_description.json', 'r') as f:
#             description = json.load(f)
#         with open(rootPath + '/data/api_category.json', 'r') as f:
#             category = json.load(f)
#         with open(rootPath + '/data/category_list.json', 'r') as f:
#             category_list = json.load(f)
#         with open(rootPath + '/data/mashup_name.json', 'r') as f:
#             self.mashup = json.load(f)
#         with open(rootPath + '/data/used_api_list.json', 'r') as f:
#             used_api_list = json.load(f)
#         if all_api:
#             self.name = name
#             self.description = description
#             self.category = category
#             self.used_api = []
#             for api in self.name:
#                 self.used_api.append([api])
#         else:
#             self.name = used_api_list
#             self.description = []
#             self.category = []
#             self.used_api = []
#             for api in self.name:
#                 self.description.append(description[name.index(api)])
#                 self.category.append(category[name.index(api)])
#                 self.used_api.append([api])
#
#         self.num_category = len(category_list)
#         self.num_api = len(used_api_list)
#         self.category_mlb = MultiLabelBinarizer()
#         self.category_mlb.fit([category_list])
#         self.used_api_mlb = MultiLabelBinarizer()
#         self.used_api_mlb.fit([used_api_list])
#         self.des_lens = []
#         self.category_token = []
#
#         for des in self.description:
#             self.des_lens.append(len(des) if len(des) < 50 else 50)
#
#     def __len__(self):
#         return len(self.name)
#
#     def __getitem__(self, index):
#         if torch.is_tensor(index):
#             index = index.tolist()
#         description = self.description[index]
#         # 将索引封装成向量形式
#         category_tensor = torch.tensor(self.emb_dict[self.category[index][0]]).squeeze()
#         used_api_tensor = torch.tensor(self.used_api_mlb.transform([self.name[index]]), dtype=torch.long).squeeze()
#         des_len = torch.tensor(self.des_lens[index])
#         category_token = torch.LongTensor(self.category_token[index])
#
#         return torch.tensor(index).long(), \
#                torch.tensor(description).long(), \
#                category_tensor, \
#                used_api_tensor, \
#                des_len, category_token
#
# # 方法：计算每个名称的最大token数
# def max_token_count(names):
#     # 对于每个名称，基于连字符进行分割并计算token数量
#     token_counts = [len(name.split('-')) for name in names]
#     # 返回最大token数量
#     return max(token_counts)

# class MashupTextDataset:
#     def __init__(self,):
#         self.mashup_ds = MashupDataset()
#         self.api_ds = ApiDataset()
#         description_max_length = max(len(sublist) for sublist in self.mashup_ds.description)
#         name_max_length = max_token_count(self.mashup_ds.name)

# class TextDataset:
#     def __init__(self):
#         self.tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
#         self.mashup_ds = MashupDataset()
#         self.api_ds = ApiDataset()
#         self.max_doc_len = 512  # RoBERTa 最大支持 512 个 token
#
#     def tokenize_text(self, text_list):
#         """
#         使用 RoBERTa Tokenizer 对文本进行编码
#         """
#         encoded_dict = self.tokenizer(
#             text_list,
#             padding="max_length",
#             truncation=True,
#             max_length=self.max_doc_len,
#             return_tensors="pt"
#         )
#         return encoded_dict

# 原方法
class MashupDataset(Dataset):
    def __init__(self, all_api=False):
        super().__init__()
        with open(rootPath + '/data/mashup_name.json', 'r') as f:
            self.name = json.load(f)
        with open(rootPath + '/data/api_name.json', 'r') as f:
            name = json.load(f)
        with open(rootPath + '/data/mashup_description.json', 'r') as f:
            self.description = json.load(f)
        with open(rootPath + '/data/mashup_category.json', 'r') as f:
            self.category = json.load(f)
        with open(rootPath + '/data/api_category.json', 'r') as f:
            category = json.load(f)
        with open(rootPath + '/data/mashup_used_api.json', 'r') as f:
            self.used_api = json.load(f)
        with open(rootPath + '/data/category_list.json', 'r') as f:
            self.category_list = json.load(f)
        with open(rootPath + '/data/api_description.json', 'r') as f:
            description = json.load(f)
        with open("../kgapi/ent_emb.pkl", "rb") as tf:
            self.emb_dict = pickle.load(tf)

        if all_api:
            with open(rootPath + '/data/api_name.json', 'r') as f:
                api_list = json.load(f)
        else:
            with open(rootPath + '/data/used_api_list.json', 'r') as f:
                api_list = json.load(f)  #已使用的API的列表

        # self.api_name = api_list
        self.num_api = len(api_list)
        self.num_category = len(self.category_list)
        self.category_mlb = MultiLabelBinarizer()
        self.category_mlb.fit([self.category_list])
        self.used_api_mlb = MultiLabelBinarizer()
        self.used_api_mlb.fit([api_list])
        self.description_max_length = 512 # RoBERTa 最大支持 512 个 token
        self.max_api_length = 512  # RoBERTa 限制
        self.name_max_length = 14
        self.tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
        self.des_lens = []
        self.category_token = []
        self.api_description = []
        self.api_category = []
        api_description = []
        api_category = []
        for des in self.description:
            self.des_lens.append(len(des) if len(des) <  self.description_max_length else  self.description_max_length)

        for api in api_list:
            api_description.append(description[name.index(api)])
            api_category.append(category[name.index(api)])  # 为name中1647个API配置配类别


        # 构建used_api在api_name的索引映射
        dictionary_mapping = {item: idx for idx, item in enumerate(api_list)}
        self.converted_list = []
        for sublist in self.used_api:
            mapped_sublist = [dictionary_mapping[item] for item in sublist if item in dictionary_mapping]
            self.converted_list.append(mapped_sublist)

        # 遍历self.converted_list的每个子列表（索引列表），使得used_api描述的维度与Mashup一致，避免加载数据时出错
        for index_list in self.converted_list:
            sublist_from_list1 = []  # 用于存储当前索引列表对应的子列表,：描述索引
            sublist_from_list2 = []  # API类别索引
            for index in index_list:
                if 0 <= index < len(api_description):  # 确保索引在合法范围内
                    sublist_from_list1.append(api_description[index])  # 根据索引提取子列表
                    sublist_from_list2.extend(api_category[index])
                else:
                    print(f"Warning: Index {index} is out of range.")  # 索引超出范围时发出警告
            self.api_description.append(sublist_from_list1)  # 将结果添加到 self.api_description
            self.api_category.append(list(set(sublist_from_list2)))


    def __len__(self):
        return len(self.name)

    def __getitem__(self, index):
        if torch.is_tensor(index):  # torch.is_tensor()如果传递的对象是PyTorch张量，则方法返回True
            index = index.tolist()  # 返回列表或者数字
        description = self.description[index]
        category =  self.category[index]
        api_description = self.api_description[index]

        # 处理服务描述（多个文本段）
        api_description_input_ids = []

        for segment in api_description:
            segment_ids = self.tokenizer.encode(segment, add_special_tokens=False)  # 编码但不加特殊token
            # 检查是否还能加入当前 `segment`
            if len(api_description_input_ids) + len(segment_ids) + 1 <= self.max_api_length:
                api_description_input_ids.extend(segment_ids + [self.tokenizer.sep_token_id])  # 添加 SEP 作为分隔
            else:
                # 计算剩余空间
                remaining_space = self.max_api_length - len(api_description_input_ids) - 1
                if remaining_space > 0:
                    api_description_input_ids.extend(segment_ids[:remaining_space])  # 截取剩余空间
                break  # 停止添加更多文本段

            # 确保最终长度一致
        api_description_input_ids = api_description_input_ids[:self.max_api_length]

        api_description_attn_mask = [1] * len(api_description_input_ids)
        api_description_token_type_ids = [0] * len(api_description_input_ids)

        # 填充至最大长度
        pad_len = self.max_api_length - len(api_description_input_ids)
        api_description_input_ids += [self.tokenizer.pad_token_id] * pad_len
        api_description_attn_mask += [0] * pad_len
        api_description_token_type_ids += [0] * pad_len


        api_input_ids, api_attn_mask, api_token_type_ids = map(torch.LongTensor,
                                            [api_description_input_ids, api_description_attn_mask, api_description_token_type_ids])
        # all_api_chunks.append((torch.LongTensor(api_description_input_ids), torch.LongTensor(api_description_attn_mask)))


        # # 编码mashup类别
        # category_input_ids = self.tokenizer.encode(category)[:-1]  # 将服务名称编码为 token ID（去掉编码结果的最后一个 token，因为通常是 eos_token）。
        # category_input_ids = category_input_ids[:self.name_max_length - 1]  # 将 token ID 列表截断到最大长度减去 1（保留空间给 sep_token）。
        # category_input_ids = category_input_ids + [self.tokenizer.sep_token_id]  # 在 token ID 列表末尾添加 sep_token_id（用于分隔不同的输入段）。
        # category_attn_mask = [1] * len(category_input_ids)  # 创建注意力掩码，非填充部分设置为 1。
        # category_token_type_ids = [0] * len(category_input_ids)  # 创建 token 类型 ID，全设置为 0（假设这是第一个输入段）。
        # pad_len = self.name_max_length - len(category_input_ids)  # 计算需要填充的长度。
        # category_input_ids += [self.tokenizer.unk_token_id] * pad_len
        # category_attn_mask += [0] * pad_len
        # category_token_type_ids += [0] * pad_len  # 将输入 ID、注意力掩码和 token 类型 ID 填充到最大长度。填充值分别是 unk_token_id、0 和 0。

        # 编码Mashup描述
        description_input_ids = self.tokenizer.encode(description)[:-1]
        description_input_ids = description_input_ids[1:self.description_max_length]
        description_input_ids = description_input_ids + [self.tokenizer.sep_token_id]
        description_attn_mask = [1] * len(description_input_ids)
        description_token_type_ids = [0] * len(description_input_ids)
        pad_len = self.description_max_length - len(description_input_ids)
        description_input_ids += [self.tokenizer.unk_token_id] * pad_len
        description_attn_mask += [0] * pad_len
        description_token_type_ids += [0] * pad_len


        Mashup_input_ids = description_input_ids
        Mashup_attn_mask = description_attn_mask
        Mashup_token_type_ids = description_token_type_ids

        Mashup_input_ids, Mashup_attn_mask, Mashup_token_type_ids = map(torch.LongTensor,
                                                   [Mashup_input_ids, Mashup_attn_mask, Mashup_token_type_ids])

        Mashup_category_tensor = torch.tensor(self.category_mlb.transform([self.category[index]]), dtype=torch.long).squeeze()  # mashup类别
        api_category_tensor = torch.tensor(self.category_mlb.transform([self.api_category[index]]), dtype=torch.long).squeeze()  # api类别
        # api_category_tensor = torch.tensor(self.emb_dict[self.api_category[index][0]]).squeeze()

        used_api_tensor = torch.tensor(self.used_api_mlb.transform([self.used_api[index]]), dtype=torch.long).squeeze()
        des_len = torch.tensor(self.des_lens[index])
        #category_token = torch.LongTensor(self.category_token[index])
        return torch.tensor(index).long(), Mashup_input_ids, Mashup_attn_mask, api_category_tensor, used_api_tensor, api_input_ids, api_attn_mask, Mashup_category_tensor, des_len
        # return torch.tensor(index).long(), torch.tensor(
        #     description).long(), category_tensor, used_api_tensor, des_len, encoded_dict, category_token

#原方法
class ApiDataset(Dataset):
    def __init__(self, all_api=False):
        super().__init__()
        with open(rootPath + '/data/api_name.json', 'r') as f:
            name = json.load(f)
        with open("../kgapi/ent_emb.pkl", "rb") as tf:
            self.emb_dict = pickle.load(tf)
        with open(rootPath + '/data/api_description.json', 'r') as f:
            description = json.load(f)
        with open(rootPath + '/data/api_category.json', 'r') as f:
            category = json.load(f)
        with open(rootPath + '/data/category_list.json', 'r') as f:
            category_list = json.load(f)
        with open(rootPath + '/data/mashup_name.json', 'r') as f:
            self.mashup = json.load(f)
        with open(rootPath + '/data/used_api_list.json', 'r') as f:
            used_api_list = json.load(f)
        if all_api:
            self.name = name
            self.description = description
            self.category = category
            self.used_api = []
            for api in self.name:
                self.used_api.append([api])
        else:
            self.name = used_api_list
            self.description = []
            self.category = []
            self.used_api = []
            for api in self.name:
                self.description.append(description[name.index(api)])
                self.category.append(category[name.index(api)])
                self.used_api.append([api])

        self.num_category = len(category_list)
        self.num_api = len(used_api_list)
        self.category_mlb = MultiLabelBinarizer()
        self.category_mlb.fit([category_list])
        self.used_api_mlb = MultiLabelBinarizer()
        self.used_api_mlb.fit([used_api_list])
        self.des_lens = []
        self.category_token = []

        for des in self.description:
            self.des_lens.append(len(des) if len(des) < 50 else 50)

    def __len__(self):
        return len(self.name)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()
        description = self.description[index]
        # 将索引封装成向量形式
        category_tensor = torch.tensor(self.emb_dict[self.category[index][0]]).squeeze()
        used_api_tensor = torch.tensor(self.used_api_mlb.transform([self.name[index]]), dtype=torch.long).squeeze()
        des_len = torch.tensor(self.des_lens[index])
        # category_token = torch.LongTensor(self.category_token[index])

        return torch.tensor(index).long(), \
               torch.tensor(description).long(), \
               category_tensor, \
               used_api_tensor, \
               # des_len, category_token


class BPRDataset(Dataset):
    def __init__(self, sample_indices, neg_num):
        super(BPRDataset, self).__init__()
        self.ds = TextDataset()
        self.sample_indices = sample_indices
        self.triplet = None
        self.neg_num = neg_num  # 一个正例对应需要采样的负例数量
        self.create_triplet()

    def create_triplet(self):
        pairs = []
        triplet = []
        neg_list = list(range(len(self.ds.api_ds)))
        for sample in self.sample_indices:
            pos_indices = self.ds.mashup_ds[sample][3].nonzero().flatten().tolist()
            for pos in pos_indices:
                pairs.append([sample, pos])
        for pair in pairs:
            break_point = 0
            while True:
                ch = choice(neg_list)
                if break_point == self.neg_num:
                    break
                elif ch != pair[1]:
                    triplet.append((pair[0], pair[1], ch))
                    break_point += 1

        self.triplet = triplet

    def __len__(self):
        return len(self.triplet)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()
        sample = self.triplet[index]
        mashup = self.ds.mashup_ds[sample[0]]
        api_i = self.ds.api_ds[sample[1]]
        api_j = self.ds.api_ds[sample[2]]
        return mashup, api_i, api_j



#原方法
class TextDataset:
    def __init__(self):
        cache = rootPath + '/vector_cache'
        if not os.path.exists(cache):
            os.mkdir(cache)

        self.mashup_ds = MashupDataset()
        self.api_ds = ApiDataset()
        self.max_vocab_size = 10000
        self.max_doc_len = 512  # 最长文本描述195
        self.random_seed = 2020
        self.num_category = self.mashup_ds.num_category
        self.num_mashup = len(self.mashup_ds)
        self.num_api = len(self.api_ds)
        '''create a list to store all textual descriptions of mashups and Web APIs'''
        all_text = list()
        all_text.extend(self.mashup_ds.description)
        all_text.extend(self.api_ds.description)
        '''build the vocabulary of all texts'''
        print('build_vocab...')
        self.vocab = self.build_vocab(all_text, self.max_vocab_size)  #修改了文本表述
        '''create an object of Glove'''
        print('\nload Glove word vectors...')
        self.vectors = GloVe(name='6B', dim=300, cache=cache)
        '''extract the sub-embedding matrix of vocabulary '''  # 抽取词的子嵌入矩阵
        print('extract word vectors...')
        self.embed = self.vectors.get_vecs_by_tokens(self.vocab.lookup_tokens([i for i in range(len(self.vocab))]))
        '''output the dimensionality of embeddings'''
        self.vocab_size = self.embed.shape[0]
        self.embed_dim = self.embed.shape[1]
        self.des_lens = []
        self.word2id()
        self.tag2feature()

    @staticmethod
    def  build_vocab(all_text, max_vocab_size):
        def yield_tokens(all_text_):
            for text_ in all_text_:
                # print(str(text_))
                yield tokenize(str(text_))

        vocab = build_vocab_from_iterator(yield_tokens(all_text), specials=['<unk>'], max_tokens=max_vocab_size)
        vocab.set_default_index(vocab['<unk>'])
        return vocab

    def word2id(self):  # word to id(将word和id进行匹配输出)
        print('word2id...')  # 将所有的mashup_description 中的数组中word变为id，进行迭代
        # for i, des in enumerate(self.mashup_ds.description):
        #     tokens = [self.vocab[x] for x in des]
        #     # pdb.set_trace()
        #     if not tokens:
        #         tokens = [0]
        #     if len(tokens) < self.max_doc_len:
        #         tokens.extend([1] * (self.max_doc_len - len(tokens)))
        #         # 例如tokens：#[37, 153, 337, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        #     else:
        #         tokens = tokens[:self.max_doc_len]
        #         # print(tokens)
        #     self.mashup_ds.description[i] = tokens
        #
        # for i in range(len(self.mashup_ds.name)):
        #     self.mashup_ds.description[i] = self.mashup_ds[i]

        for i, des in enumerate(self.api_ds.description):
            tokens = [self.vocab[x] for x in des]
            if not tokens:
                tokens = [0]
            if len(tokens) < self.max_doc_len:
                tokens.extend([1] * (self.max_doc_len - len(tokens)))
            else:
                tokens = tokens[:self.max_doc_len]
            self.api_ds.description[i] = tokens


    def tag2feature(self):
        print('tag2feature...')
        for i, category in enumerate(self.mashup_ds.category):
            tokens = [self.vocab[x] for x in tokenize(' '.join(category))]
            # tokenize是tools中utils中的函数，其目的是进行词的替换，如缩写，变形
            # vacab中装的是表述api和mashup，中的description
            # print(tokens)

            if not tokens:
                tokens = [0]
            if len(tokens) < 10:
                tokens.extend([1] * (10 - len(tokens)))
            else:
                tokens = tokens[:10]
            self.mashup_ds.category_token.append(tokens)
        for i, category in enumerate(self.api_ds.category):
            tokens = [self.vocab[x] for x in tokenize(' '.join(category))]
            if not tokens:
                tokens = [0]
            if len(tokens) < 10:
                tokens.extend([1] * (10 - len(tokens)))
            else:
                tokens = tokens[:10]
            self.api_ds.category_token.append(tokens)



#原方法
class F3RMDataset(Dataset):
    def __init__(self, nn_num=10):
        super(F3RMDataset, self).__init__()
        cache = '.vec_cache'
        if not os.path.exists(cache):
            os.mkdir(cache)
        self.tds = TextDataset()
        # self.sample_indices = sample_indices
        self.nn_num = nn_num  # 近邻mashup数量
        self.neighbor_mashup_des = torch.zeros(len(self.tds.mashup_ds), self.nn_num, self.tds.max_doc_len)
        self.mashup_feature = torch.nn.functional.normalize(self.tds.embed[self.tds.mashup_ds.description].sum(dim=1))
        self.sim = torch.nn.functional.normalize(torch.mm(self.mashup_feature, self.mashup_feature.t()))
        self.neighbor_mashup_index = self.sim.argsort(descending=True)[:, :self.nn_num]
        for i in range(len(self.tds.mashup_ds)):
            for j, index in enumerate(range(self.nn_num)):
                self.neighbor_mashup_des[i, j] = self.tds.mashup_ds[index][1]

    def __len__(self):
        return len(self.tds.mashup_ds)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()
        main_mashup = self.tds.mashup_ds[index]
        n_mashup_des = self.neighbor_mashup_des[index]
        return main_mashup, n_mashup_des.long()

#原方法
class FCDataset(Dataset):
    def __init__(self, sample_indices, is_training=True):
        super(FCDataset, self).__init__()
        self.ds = TextDataset()
        self.triplet = []
        if is_training:
            self.neg_num = 14  # 一个正例对应需要采样的负例数量
            for indice in sample_indices:  # 样本指数
                pos_indices = self.ds.mashup_ds[indice][3].nonzero().flatten().tolist()
                # nonzero 不是0的坐标输出为两维数组 第一行为行标，第二行为列表（返回非0元素目录，返回值元组）
                # flatten 是将多维数据降成一维
                for pos in pos_indices:
                    self.triplet.append([indice, pos, 1])
                for idx in range(self.neg_num):
                    r = randint(0, 1646)
                    if r not in pos_indices:
                        self.triplet.append([indice, r, -1])
        else:
            for indice in sample_indices:
                pos_indices = self.ds.mashup_ds[indice][3].nonzero().flatten().tolist()
                for idx in range(len(self.ds.api_ds)):
                    if idx in pos_indices:
                        self.triplet.append([indice, idx, 1])
                    else:
                        self.triplet.append([indice, idx, -1])

    def __len__(self):
        return len(self.triplet)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()
        sample = self.triplet[index]
        mashup = self.ds.mashup_ds[sample[0]]
        api = self.ds.api_ds[sample[1]]
        label = sample[2]
        return mashup, api, label



def build_api_graph(api_names, api_categories):
    """
    构建 API-API 关系图，并返回邻接矩阵的 PyTorch Tensor 和 API 初始嵌入

    参数:
    - api_names (list): API 名称列表
    - api_categories (list): 对应的 API 类别列表

    返回:
    - api_graph_tensor (torch.Tensor): API 关系图的邻接矩阵张量
    - api_embeddings (torch.Tensor): API 的初始嵌入矩阵 (num_api, feature_dim)
    - api_index (dict): API 名称到索引的映射字典
    """
    # 确保 API 名称和类别列表长度匹配
    assert len(api_names) == len(api_categories), "API 名称与类别数据长度不匹配"

    # 构建 API -> 类别 映射
    api_to_category = {api[0]: categories for api, categories in zip(api_names, api_categories)}

    # 构建 类别 -> API 反向映射
    category_to_api = {}
    for api, categories in api_to_category.items():
        for category in categories:
            if category not in category_to_api:
                category_to_api[category] = []
            category_to_api[category].append(api)

    # 创建无向图
    G = nx.Graph()

    # 添加 API 节点
    for api in api_to_category.keys():
        G.add_node(api)

    # 添加 API 之间的边，如果它们共享相同类别
    for category, apis in category_to_api.items():
        if len(apis) > 1:
            for i in range(len(apis)):
                for j in range(i + 1, len(apis)):
                    api1, api2 = apis[i], apis[j]
                    if G.has_edge(api1, api2):
                        G[api1][api2]['weight'] += 1  # 共享多个类别增加权重
                    else:
                        G.add_edge(api1, api2, weight=1)  # 初始权重为 1

    # 获取 API 名称列表（保证索引顺序）
    api_list = list(api_to_category.keys())
    num_api = len(api_list)

    # 创建 API 索引映射（API 名称 → 索引）
    api_index = {api: idx for idx, api in enumerate(api_list)}

    # 初始化邻接矩阵
    adj_matrix = np.zeros((num_api, num_api))

    # 遍历图的边，填充邻接矩阵
    for api1, api2, data in G.edges(data=True):
        idx1, idx2 = api_index[api1], api_index[api2]
        adj_matrix[idx1, idx2] = data["weight"]
        adj_matrix[idx2, idx1] = data["weight"]  # 无向图，矩阵对称

    # 归一化邻接矩阵，防止数值过大
    if np.max(adj_matrix) > 0:
        adj_matrix = adj_matrix / np.max(adj_matrix)

    # 转换为 PyTorch 张量
    api_graph_tensor = torch.tensor(adj_matrix, dtype=torch.float32)

    # 生成 API 的初始嵌入 (这里随机初始化，实际可以用 RoBERTa 计算)
    feature_dim = 512  # 假设特征维度为 512
    api_embeddings = torch.randn((num_api, feature_dim), dtype=torch.float32)

    return api_graph_tensor, api_embeddings


if __name__ == '__main__':
    mashup_ds = MashupDataset()
    # l = len(mashup_ds.name)
    A = mashup_ds[2]
    # for i in range(len(mashup_ds)):
    #     A.append(mashup_ds[i])

    # api_des = {
    #     "input_ids": A[5],  # batch_data[0]调用__getitem__
    #     "attention_mask": A[6]
    # }
    # name_max_length = max_token_count(mashup_ds.name)
    # mashup_ds.__getitem__()
    api_ds = ApiDataset()
    B = api_ds[2][0]
    api_names = api_ds.used_api  # 读取 API 名称列表

    api_categories = api_ds.category  # 读取 API 类别列表


    # 转换为 PyTorch 张量
    api_graph_tensor, api_embeddings = build_api_graph(api_names, api_categories)

    # 检查矩阵形状
    SH = api_graph_tensor.shape

    index = A[0]

    use_api_emb = api_embeddings[mashup_ds.converted_list[index.tolist()]]  # (batch_size, feature_dim)]


    # # 定义列表1
    # list1 = api_ds.name
    # # 定义列表2
    # list2 = mashup_ds.used_api
    # # 构建 list1 的索引映射
    # dictionary_mapping = {item: idx for idx, item in enumerate(list1)}
    # # 处理列表2
    # mapped_list2 = []
    # for sublist in list2:
    #     mapped_sublist = [dictionary_mapping[item] for item in sublist if item in dictionary_mapping]
    #     mapped_list2.append(mapped_sublist)

    # api_description_id = mashup_ds.converted_list[2]
    # max_length = max(len(sublist) for sublist in api_ds.description)
    # # ds = F3RMDataset()
    ds = TextDataset()
    # sd = ServiceDataset()
    # print(ds.build_vocab())
    # print(ds.word2id().tokens)
