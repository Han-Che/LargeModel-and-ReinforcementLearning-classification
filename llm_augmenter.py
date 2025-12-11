import torch
import torch.nn as nn
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import random

"""
通过调用（模拟的）LLM生成新节点文本，并基于语义相似度为其创建连接，以增强异构图，缓解类别不平衡问题。
"""
class LLMFeatureAugmenter:
    """
    初始化增强器。
    :param embedding_model_name: 用于将文本转换为特征向量的SentenceTransformer模型。
    :param connection_threshold: 创建新边的余弦相似度阈值。
    """
    def __init__(self, embedding_model_name='all-MiniLM-L6-v2', connection_threshold=0.85):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"LLM增强器将在设备 {self.device} 上运行。")
        
        # 加载嵌入模型
        try:
            self.embedding_model = SentenceTransformer(embedding_model_name, device=self.device) # type: ignore
        except Exception as e:
            print(f"加载嵌入模型 '{embedding_model_name}' 失败: {e}")
            print("请确保已安装 sentence-transformers 库 (pip install sentence-transformers)")
            raise
            
        self.connection_threshold = connection_threshold
        print(f"LLM特征增强器初始化完成，连接阈值={self.connection_threshold}")

        # --- 2. 添加映射层初始化 ---
        self.projection_layer = None

    def _initialize_projection(self, input_dim, output_dim, device):
        """如果需要，初始化线性映射层"""
        if self.projection_layer is None and input_dim != output_dim:
            print(f"特征维度不匹配 ({input_dim} -> {output_dim})。创建线性映射层。")
            self.projection_layer = nn.Linear(input_dim, output_dim).to(device)
        elif self.projection_layer is not None:
            # 如果已经存在，确保它在正确的设备上
            self.projection_layer.to(device)

    """
    *** 这是一个LLM的模拟函数 ***
    在真实场景中，这里应该调用一个真正的LLM API（如GPT, Claude等）。
    ——注意：要接真实的API，同义词替换规则太简单，很容易过拟合——
    """
    def _simulate_llm_generation(self, original_text):
        synonyms = {
            "paper": ["article", "study", "research", "publication"],
            "method": ["approach", "technique", "methodology"],
            "analysis": ["examination", "investigation", "review"],
            "network": ["net", "system", "graph"],
        }
        words = original_text.lower().split()
        new_words = []
        for word in words:
            # 50%的概率尝试替换同义词
            if word in synonyms and random.random() > 0.5:
                new_words.append(random.choice(synonyms[word]))
            else:
                new_words.append(word)
        
        # 稍微打乱一下顺序
        if len(new_words) > 5 and random.random() > 0.7:
            idx1, idx2 = random.sample(range(len(new_words)), 2)
            new_words[idx1], new_words[idx2] = new_words[idx2], new_words[idx1]

        return " ".join(new_words).capitalize()

    def augment_graph(self, graph, papers_df, num_new_nodes):
        """
        增强异构图的主函数。
        :param graph: 原始的PyG异构图对象。
        :param papers_df: 包含原始论文信息的DataFrame，必须包含'title'和'abstract'列。
        :param num_new_nodes: 希望合成的新少数类节点的数量。
        :return: 增强后的新异构图对象。
        """
        target_device = graph['paper'].x.device
        if num_new_nodes <= 0:
            print("要生成的新节点数量为0，跳过增强。")
            return graph

        print(f"开始基于LLM的增强，目标生成 {num_new_nodes} 个新的少数类节点...")

        # 1. 识别训练集中的少数类节点
        train_mask = graph['paper'].train_mask
        labels = graph['paper'].y
        minority_class_label = 1
        minority_indices_in_train = torch.where((labels == minority_class_label) & train_mask)[0]

        if len(minority_indices_in_train) == 0:
            print("警告: 训练集中未找到少数类节点，无法进行增强。")
            return graph

        # 2. 生成新节点的文本内容并进行嵌入
        new_texts = []
        source_node_indices = []
        with tqdm(total=num_new_nodes, desc="LLM生成并嵌入新文本") as pbar:
            for i in range(num_new_nodes):
                # 随机选择一个少数类节点作为“种子”
                seed_node_idx = random.choice(minority_indices_in_train).item()
                source_node_indices.append(seed_node_idx)
                
                # 拼接标题和摘要作为LLM输入
                title = papers_df.loc[seed_node_idx, 'title']
                abstract = papers_df.loc[seed_node_idx, 'abstract']
                title_str = str(title) if isinstance(title, str) else ''
                abstract_str = str(abstract) if isinstance(abstract, str) else ''
                original_text = title_str + ". " + abstract_str
                # original_text = papers_df.loc[seed_node_idx, 'title'] + ". " + papers_df.loc[seed_node_idx, 'abstract']
                
                # ** 调用（模拟的）LLM **
                new_text = self._simulate_llm_generation(original_text)
                new_texts.append(new_text)
                pbar.update(1)
        
        # 批量嵌入新文本
        new_features_np = self.embedding_model.encode(new_texts, show_progress_bar=True, device=self.device) # type: ignore
        
        # --- 3. 核心修改：进行特征维度映射 ---
        original_feature_dim = graph['paper'].x.shape[1]
        new_feature_dim = new_features_np.shape[1]

        # 初始化映射层（如果需要）
        self._initialize_projection(new_feature_dim, original_feature_dim, target_device)

        # 将numpy数组转为tensor
        new_features_tensor_raw = torch.tensor(new_features_np, dtype=torch.float, device=target_device)

        # 应用映射层
        if self.projection_layer is not None:
            # 在推理模式下进行映射，不需要计算梯度
            with torch.no_grad():
                new_features_tensor = self.projection_layer(new_features_tensor_raw)
        else:
            new_features_tensor = new_features_tensor_raw
        # --- 修改结束 ---

        new_labels_tensor = torch.full((num_new_nodes,), minority_class_label, dtype=torch.long, device=target_device)

        # 3. 将新节点添加到图中（仅特征和标签）
        num_original_papers = graph['paper'].num_nodes
        graph['paper'].x = torch.cat([graph['paper'].x, new_features_tensor], dim=0)
        graph['paper'].y = torch.cat([graph['paper'].y, new_labels_tensor], dim=0)
        
        # 扩展掩码
        new_train_mask = torch.ones(num_new_nodes, dtype=torch.bool, device=target_device) # 新节点都用于训练
        new_test_mask = torch.zeros(num_new_nodes, dtype=torch.bool, device=target_device)
        graph['paper'].train_mask = torch.cat([graph['paper'].train_mask, new_train_mask], dim=0)
        graph['paper'].test_mask = torch.cat([graph['paper'].test_mask, new_test_mask], dim=0)
        
        print(f"已将 {num_new_nodes} 个新节点的特征和标签添加到图中。")

        # 4. 为新节点创建边
        print("基于语义相似度为新节点创建边...")
        
        # 准备好要连接的其他类型节点的特征
        other_node_types = [ntype for ntype in graph.node_types if ntype != 'paper']
        other_features = {ntype: graph[ntype].x.cpu().numpy() for ntype in other_node_types}
        
        new_edge_indices = {rel: [[], []] for rel in graph.edge_types}

        # 遍历每一个新生成的节点，问题：若新节点没有到达阈值的其他节点，则不创建边？？
        for i in tqdm(range(num_new_nodes), desc="创建新连接"):
            new_node_id = num_original_papers + i
            new_node_feature = new_features_np[i].reshape(1, -1)
            
            # 与其他类型的节点计算相似度
            for ntype in other_node_types:
                # 找到与'paper'相关的关系
                for rel in graph.edge_types:
                    if rel[0] == ntype and rel[2] == 'paper': # e.g., ('author', 'writes', 'paper')
                        sim_matrix = cosine_similarity(new_node_feature, other_features[ntype])
                        connected_indices = np.where(sim_matrix[0] > self.connection_threshold)[0]
                        
                        for conn_idx in connected_indices:
                            new_edge_indices[rel][0].append(conn_idx)
                            new_edge_indices[rel][1].append(new_node_id)
                            
                    elif rel[0] == 'paper' and rel[2] == ntype: # e.g., ('paper', 'published_in', 'conference')
                        sim_matrix = cosine_similarity(new_node_feature, other_features[ntype])
                        connected_indices = np.where(sim_matrix[0] > self.connection_threshold)[0]

                        for conn_idx in connected_indices:
                            new_edge_indices[rel][0].append(new_node_id)
                            new_edge_indices[rel][1].append(conn_idx)

        # 5. 将新边添加到图中
        for rel, (src, dst) in new_edge_indices.items():
            if len(src) > 0:
                new_edges_tensor = torch.tensor([src, dst], dtype=torch.long, device=target_device)
                graph[rel].edge_index = torch.cat([graph[rel].edge_index, new_edges_tensor], dim=1)
                print(f"为关系 {rel} 添加了 {len(src)} 条新边。")

        print("数据增强完成。")
        return graph