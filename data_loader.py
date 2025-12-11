# 加载DBLP数据集并划分为训练、测试集
import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

class DBLPDataReader:
    """专门用于加载预处理好的DBLP数据集"""
    def __init__(self, data_dir='dblp_data', test_size=0.2, random_state=42):
        self.data_dir = data_dir
        self.test_size = test_size
        self.random_state = random_state
    
    def load_data(self):
        """加载预处理好的数据并划分训练测试集"""
        # 加载节点数据
        nodes = {
            'authors': pd.read_csv(os.path.join(self.data_dir, 'authors.csv')),
            'papers': pd.read_csv(os.path.join(self.data_dir, 'papers.csv')),
            'conferences': pd.read_csv(os.path.join(self.data_dir, 'conferences.csv')),
            'terms': pd.read_csv(os.path.join(self.data_dir, 'terms.csv'))
        }
        
        # 加载边数据
        edges = {
            'author_paper': pd.read_csv(os.path.join(self.data_dir, 'author_paper.csv')),
            'paper_conference': pd.read_csv(os.path.join(self.data_dir, 'paper_conference.csv')),
            'paper_term': pd.read_csv(os.path.join(self.data_dir, 'paper_term.csv'))
        }
        
        # 添加基于术语的AI标签
        nodes = self.add_term_labels(nodes, edges)
        
        # 确保所有ID都是整数类型
        nodes['authors']['author_id'] = nodes['authors']['author_id'].astype(int)
        nodes['papers']['paper_id'] = nodes['papers']['paper_id'].astype(int)
        nodes['conferences']['conference_id'] = nodes['conferences']['conference_id'].astype(int)
        nodes['terms']['term_id'] = nodes['terms']['term_id'].astype(int)
        
        edges['author_paper']['author_id'] = edges['author_paper']['author_id'].astype(int)
        edges['author_paper']['paper_id'] = edges['author_paper']['paper_id'].astype(int)
        edges['paper_conference']['paper_id'] = edges['paper_conference']['paper_id'].astype(int)
        edges['paper_conference']['conference_id'] = edges['paper_conference']['conference_id'].astype(int)
        edges['paper_term']['paper_id'] = edges['paper_term']['paper_id'].astype(int)
        edges['paper_term']['term_id'] = edges['paper_term']['term_id'].astype(int)
        
        # 划分训练集和测试集（只在论文节点上划分）
        nodes = self.split_train_test(nodes)
        
        print("数据加载完成:")
        print(f"  论文数量: {len(nodes['papers'])}")
        print(f"  训练集论文: {nodes['papers']['train_mask'].sum()}")
        print(f"  测试集论文: {nodes['papers']['test_mask'].sum()}")
        print(f"  作者数量: {len(nodes['authors'])}")
        print(f"  会议数量: {len(nodes['conferences'])}")
        print(f"  术语数量: {len(nodes['terms'])}")
        print(f"  作者-论文关系数量: {len(edges['author_paper'])}")
        print(f"  论文-会议关系数量: {len(edges['paper_conference'])}")
        print(f"  论文-术语关系数量: {len(edges['paper_term'])}")
        
        return nodes, edges
    
    def add_term_labels(self, nodes, edges):
        """添加基于术语的AI标签"""
        ai_terms = {'machine learning', 'artificial intelligence', 'deep learning', 'neural network'}
        paper_terms = edges['paper_term'].merge(nodes['terms'], on='term_id')
        ai_papers = set(paper_terms[paper_terms['term'].isin(ai_terms)]['paper_id'])
        nodes['papers']['is_ai'] = nodes['papers']['paper_id'].apply(
            lambda x: 1 if x in ai_papers else 0
        )
        return nodes
    
    def split_train_test(self, nodes):
        """划分训练集和测试集"""
        papers = nodes['papers']
        
        # 创建索引数组
        indices = np.arange(len(papers))
        
        # 使用分层抽样划分训练集和测试集
        train_indices, test_indices = train_test_split(
            indices,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=papers['is_ai']  # 保持AI和非AI论文的比例
        )
        
        # 创建训练集掩码
        papers['train_mask'] = False
        papers.loc[train_indices, 'train_mask'] = True
        
        # 创建测试集掩码
        papers['test_mask'] = False
        papers.loc[test_indices, 'test_mask'] = True
        
        # 更新节点数据
        nodes['papers'] = papers
        
        # 验证划分结果
        train_count = papers['train_mask'].sum()
        test_count = papers['test_mask'].sum()
        overlap = papers[papers['train_mask'] & papers['test_mask']].shape[0]
        
        print(f"训练集大小: {train_count}")
        print(f"测试集大小: {test_count}")
        print(f"重叠数量: {overlap}")
        
        if overlap > 0:
            print("警告: 训练集和测试集有重叠节点!")
            # 自动修复重叠问题
            papers.loc[papers['train_mask'], 'test_mask'] = False
            nodes['papers'] = papers
            print(f"已修复: 测试集大小调整为 {papers['test_mask'].sum()}")
        
        return nodes