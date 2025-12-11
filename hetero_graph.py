
# =====================嵌入特征===========================
# 使用sentence-transformers库加载预训练模型all-MiniLM-L6-v2
    # 该模型轻量高效，适合学术文本
    # 提供批量处理功能提高效率
# ​​节点特征增强​​：
    # ​​论文节点​​：结合标题嵌入、摘要嵌入、年份和标签特征
    # ​​作者节点​​：使用作者名字嵌入
    # ​​会议节点​​：使用会议名称嵌入
    # ​​术语节点​​：使用术语文本嵌入
# 模型选择：
    # all-MiniLM-L6-v2：轻量级模型，适合快速实验
    # all-mpnet-base-v2：更强大的模型，适合最终实验
    # bert-base-uncased：经典BERT模型，效果最好但计算开销大
import torch
import numpy as np
import pandas as pd
import os
import hashlib
import joblib
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from sentence_transformers import SentenceTransformer


import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def visualize_embeddings(embeddings, labels=None, title="Embedding Visualization"):
    """
    使用PCA和t-SNE可视化嵌入向量
    """
    # 使用PCA降维到2D
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(embeddings)
    
    # 使用t-SNE降维到2D
    tsne = TSNE(n_components=2, random_state=42)
    tsne_result = tsne.fit_transform(embeddings)
    
    # 创建可视化
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    if labels is not None:
        scatter1 = ax1.scatter(pca_result[:, 0], pca_result[:, 1], c=labels, cmap='viridis', alpha=0.7)
        scatter2 = ax2.scatter(tsne_result[:, 0], tsne_result[:, 1], c=labels, cmap='viridis', alpha=0.7)
        plt.colorbar(scatter1, ax=ax1)
        plt.colorbar(scatter2, ax=ax2)
    else:
        ax1.scatter(pca_result[:, 0], pca_result[:, 1], alpha=0.7)
        ax2.scatter(tsne_result[:, 0], tsne_result[:, 1], alpha=0.7)
    
    ax1.set_title(f'{title} - PCA')
    ax2.set_title(f'{title} - t-SNE')
    ax1.set_xlabel('Component 1')
    ax1.set_ylabel('Component 2')
    ax2.set_xlabel('Component 1')
    ax2.set_ylabel('Component 2')
    
    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_")}.png')
    plt.show()
    
    return pca_result, tsne_result

# 在构建图后添加可视化检查
def check_embeddings(graph):
    """
    检查图中各节点类型的嵌入
    """
    print("\n===== 可视化检查 =====")
    
    # 检查论文节点嵌入
    if hasattr(graph['paper'], 'x'):
        paper_embeddings = graph['paper'].x.numpy()
        paper_labels = graph['paper'].y.numpy() if hasattr(graph['paper'], 'y') else None
        
        print(f"论文节点嵌入形状: {paper_embeddings.shape}")
        print(f"论文节点嵌入统计 - 均值: {paper_embeddings.mean():.4f}, 标准差: {paper_embeddings.std():.4f}")
        
        # 可视化论文嵌入
        visualize_embeddings(paper_embeddings, paper_labels, "Paper Embeddings")
    
    # 检查作者节点嵌入
    if hasattr(graph['author'], 'x'):
        author_embeddings = graph['author'].x.numpy()
        print(f"作者节点嵌入形状: {author_embeddings.shape}")
        print(f"作者节点嵌入统计 - 均值: {author_embeddings.mean():.4f}, 标准差: {author_embeddings.std():.4f}")
        
        # 可视化作者嵌入
        visualize_embeddings(author_embeddings, None, "Author Embeddings")
    
    # 检查会议节点嵌入
    if hasattr(graph['conference'], 'x'):
        conf_embeddings = graph['conference'].x.numpy()
        print(f"会议节点嵌入形状: {conf_embeddings.shape}")
        print(f"会议节点嵌入统计 - 均值: {conf_embeddings.mean():.4f}, 标准差: {conf_embeddings.std():.4f}")
        
        # 可视化会议嵌入
        visualize_embeddings(conf_embeddings, None, "Conference Embeddings")

def detect_anomalies(embeddings, threshold=3):
    """
    检测嵌入中的异常值
    """
    from scipy import stats
    
    # 计算每个维度的Z-score
    z_scores = np.abs(stats.zscore(embeddings, axis=0))
    
    # 找出异常值
    anomalies = np.where(z_scores > threshold)
    
    if len(anomalies[0]) > 0:
        print(f"发现 {len(anomalies[0])} 个异常值")
        return anomalies
    else:
        print("未发现异常值")
        return None

def check_embedding_quality(graph):
    """
    全面检查嵌入质量
    """
    print("\n===== 嵌入质量全面检查 =====")
    
    for node_type in graph.node_types:
        if hasattr(graph[node_type], 'x'):
            embeddings = graph[node_type].x.numpy()
            
            print(f"\n{node_type} 嵌入质量:")
            print(f"  形状: {embeddings.shape}")
            print(f"  均值: {embeddings.mean():.6f}")
            print(f"  标准差: {embeddings.std():.6f}")
            print(f"  NaN值: {np.isnan(embeddings).sum()}")
            print(f"  无限值: {np.isinf(embeddings).sum()}")
            
            # 检测异常值
            anomalies = detect_anomalies(embeddings)
            if anomalies:
                print(f"  异常值索引: {anomalies[0][:10]}{'...' if len(anomalies[0]) > 10 else ''}")



class DBLPHeteroGraph:
    """
    构建DBLP异构图，使用文本嵌入特征并支持缓存
    
    参数:
        nodes (dict): 节点数据字典
        edges (dict): 边数据字典
        cache_dir (str): 缓存目录路径
    """
    def __init__(self, nodes, edges, cache_dir="embedding_cache"):
        self.nodes = nodes
        self.edges = edges
        self.cache_dir = cache_dir
        self.data = HeteroData()
        
        # 创建缓存目录
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # 加载预训练文本嵌入模型
        self.text_model = self._load_text_model()
        self._build_graph()
        
    def _load_text_model(self):
        """加载预训练文本模型"""
        try:
            # 使用轻量级但效果好的sentence-transformers模型
            model = SentenceTransformer('all-MiniLM-L6-v2')
            print("加载文本嵌入模型成功")
            return model
        except Exception as e:
            print(f"无法加载文本嵌入模型: {e}")
            return None
    
    def _get_cache_key(self, node_type, feature_name, texts):
        """生成缓存键值"""
        # 确保所有文本都是字符串
        cleaned_texts = [str(text) for text in texts]
        # 使用节点类型、特征名和文本内容的哈希作为键
        text_hash = hashlib.md5("".join(cleaned_texts).encode()).hexdigest()
        return f"{node_type}_{feature_name}_{text_hash}"
    
    def _get_cached_embedding(self, cache_key):
        """从缓存获取嵌入"""
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        if os.path.exists(cache_path):
            try:
                print(f"从缓存加载嵌入: {cache_key}")
                return joblib.load(cache_path)
            except:
                print(f"缓存加载失败: {cache_path}")
        return None
    
    def _save_embedding_to_cache(self, cache_key, embedding):
        """保存嵌入到缓存"""
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        try:
            joblib.dump(embedding, cache_path)
            print(f"嵌入保存到缓存: {cache_path}")
        except Exception as e:
            print(f"缓存保存失败: {e}")
    
    def _get_text_embedding(self, texts, cache_key=None):
        """获取文本嵌入向量，支持缓存"""
        if self.text_model is None:
            return None
            
        # 如果有缓存键，尝试从缓存加载
        if cache_key:
            cached_embedding = self._get_cached_embedding(cache_key)
            if cached_embedding is not None:
                return cached_embedding
        
        try:
            # 确保所有文本都是字符串
            cleaned_texts = [str(text) for text in texts]
            
            # 批量处理文本获取嵌入
            embeddings = self.text_model.encode(
                cleaned_texts, 
                batch_size=32, 
                show_progress_bar=True,
                convert_to_tensor=True
            )
            embeddings = embeddings.cpu().numpy()
            
            # 保存到缓存
            if cache_key:
                self._save_embedding_to_cache(cache_key, embeddings)
                
            return embeddings
        except Exception as e:
            print(f"文本嵌入生成失败: {e}")
            return None
        
    def _build_graph(self):
        """构建异构图结构"""
        # 作者节点特征
        if 'name' in self.nodes['authors']:
            author_names = self.nodes['authors']['name'].tolist()
            cache_key = self._get_cache_key('author', 'name', author_names)
            author_embeddings = self._get_text_embedding(author_names, cache_key)
            
            if author_embeddings is not None:
                self.data['author'].x = torch.tensor(author_embeddings, dtype=torch.float32)
            else:
                # 回退到名字长度特征
                self.data['author'].x = torch.tensor(
                    self.nodes['authors']['name'].apply(len).values.reshape(-1, 1),
                    dtype=torch.float32
                )
        else:
            # 回退到随机特征
            self.data['author'].x = torch.tensor(
                np.random.randn(len(self.nodes['authors']), 64),
                dtype=torch.float32
            )
        
        # 论文节点特征
        paper_features = []
        # 1. 标题嵌入
        if 'title' in self.nodes['papers']:
            titles = self.nodes['papers']['title'].tolist()
            cache_key = self._get_cache_key('paper', 'title', titles)
            title_embeddings = self._get_text_embedding(titles, cache_key)
            
            if title_embeddings is not None:
                paper_features.append(title_embeddings)
            else:
                # 回退到标题长度特征
                title_len = self.nodes['papers']['title'].apply(lambda x: len(str(x))).values
                paper_features.append(title_len)
        # 2. 摘要嵌入
        if 'abstract' in self.nodes['papers']:
            abstracts = self.nodes['papers']['abstract'].fillna('').tolist()
            cache_key = self._get_cache_key('paper', 'abstract', abstracts)
            abstract_embeddings = self._get_text_embedding(abstracts, cache_key)
            
            if abstract_embeddings is not None:
                paper_features.append(abstract_embeddings)
            else:
                # 回退到摘要长度特征
                abstract_len = self.nodes['papers']['abstract'].apply(lambda x: len(str(x))).values
                paper_features.append(abstract_len)    
        # 3. 年份特征
        if 'year' in self.nodes['papers']:
            year = self.nodes['papers']['year'].fillna(0).values
            paper_features.append(year)            
        # 5、组合特征
        if paper_features:
            # 将所有特征堆叠在一起
            paper_features = np.hstack([f.reshape(len(f), -1) for f in paper_features])
        else:
            paper_features = np.random.randn(len(self.nodes['papers']), 128)
        self.data['paper'].x = torch.tensor(paper_features, dtype=torch.float32)
        
        # 会议节点特征
        if 'name' in self.nodes['conferences']:
            conf_names = self.nodes['conferences']['name'].tolist()
            cache_key = self._get_cache_key('conference', 'name', conf_names)
            conf_embeddings = self._get_text_embedding(conf_names, cache_key)
            
            if conf_embeddings is not None:
                self.data['conference'].x = torch.tensor(conf_embeddings, dtype=torch.float32)
            else:
                # 回退到会议名字长度特征
                self.data['conference'].x = torch.tensor(
                    self.nodes['conferences']['name'].apply(len).values.reshape(-1, 1),
                    dtype=torch.float32
                )
        else:
            self.data['conference'].x = torch.tensor(
                np.random.randn(len(self.nodes['conferences']), 32),
                dtype=torch.float32
            )
        
        # 术语节点特征
        if 'term' in self.nodes['terms']:
            terms = self.nodes['terms']['term'].tolist()
            cache_key = self._get_cache_key('term', 'term', terms)
            term_embeddings = self._get_text_embedding(terms, cache_key)
            
            if term_embeddings is not None:
                self.data['term'].x = torch.tensor(term_embeddings, dtype=torch.float32)
            else:
                # 回退到术语长度特征
                self.data['term'].x = torch.tensor(
                    self.nodes['terms']['term'].apply(len).values.reshape(-1, 1),
                    dtype=torch.float32
                )
        else:
            self.data['term'].x = torch.tensor(
                np.random.randn(len(self.nodes['terms']), 16),
                dtype=torch.float32
            )
        
        # 添加边 - 确保使用正确的列名
        self._add_edges('author', 'paper', self.edges['author_paper'], 'author_id', 'paper_id', 'author_paper')
        self._add_edges('paper', 'conference', self.edges['paper_conference'], 'paper_id', 'conference_id', 'paper_conference')
        self._add_edges('paper', 'term', self.edges['paper_term'], 'paper_id', 'term_id', 'paper_term')
        
        # 添加标签和掩码 - 确保列名匹配
        self.data['paper'].y = torch.tensor(
            self.nodes['papers']['label'].values, dtype=torch.long
        )
        self.data['paper'].train_mask = torch.tensor(
            self.nodes['papers']['train_mask'].values, dtype=torch.bool
        )
        self.data['paper'].test_mask = torch.tensor(
            self.nodes['papers']['test_mask'].values, dtype=torch.bool
        )
        
        # 转换为无向图（可选）
        self.data = ToUndirected()(self.data)

        print(f"异构图构建完成: {self.data}")
        print(f"节点数量: {self.data.num_nodes}")
        print(f"边数量: {self.data.num_edges}")
        print(f"训练集大小: {self.data['paper'].train_mask.sum().item()}")
        print(f"测试集大小: {self.data['paper'].test_mask.sum().item()}")
        
    def _add_edges(self, src_type, dst_type, edge_df, src_col, dst_col, edge_key):
        """添加边到异构图"""
        # 确保列名正确
        if src_col not in edge_df.columns or dst_col not in edge_df.columns:
            print(f"警告: 边数据框中缺少列 {src_col} 或 {dst_col}")
            print(f"可用列: {edge_df.columns}")
            return
        
        src_ids = edge_df[src_col].values
        dst_ids = edge_df[dst_col].values
        
        # 映射到索引（假设ID是连续的）
        src_idx = torch.tensor(src_ids, dtype=torch.long)
        dst_idx = torch.tensor(dst_ids, dtype=torch.long)
        
        self.data[src_type, edge_key, dst_type].edge_index = torch.stack([src_idx, dst_idx], dim=0)
        
    def get_graph(self):
        return self.data
    

    def validate_embeddings(self):
        """
        验证嵌入质量
        """
        # 检查基本统计信息
        check_embedding_quality(self.data)
        
        # 可视化嵌入
        check_embeddings(self.data)
    
    def get_sample_embeddings(self, node_type, indices):
        """
        获取特定节点的嵌入和原始文本
        """
        if node_type not in self.data.node_types or not hasattr(self.data[node_type], 'x'):
            return None
        
        embeddings = self.data[node_type].x.numpy()
        results = []
        
        for idx in indices:
            if idx < len(embeddings):
                result = {
                    'index': idx,
                    'embedding': embeddings[idx],
                    'embedding_norm': np.linalg.norm(embeddings[idx])
                }
                
                # 添加原始文本信息
                if node_type == 'paper' and 'title' in self.nodes['papers']:
                    result['text'] = self.nodes['papers'].iloc[idx]['title']
                elif node_type == 'author' and 'name' in self.nodes['authors']:
                    result['text'] = self.nodes['authors'].iloc[idx]['name']
                elif node_type == 'conference' and 'name' in self.nodes['conferences']:
                    result['text'] = self.nodes['conferences'].iloc[idx]['name']
                
                results.append(result)
        
        return results
    

