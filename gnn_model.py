# gnn_model.py
import torch
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv, Linear
from torch_geometric.data import HeteroData # 导入PyG的异构图数据结构
from typing import Dict, Tuple, Optional

#* 该代码实现了一个适用于异构图的 GNN 模型，核心特点包括：
#  1、处理多种节点类型：通过嵌入层统一不同节点的特征维度；
#  2、处理多种边类型：为每种边类型设计独立卷积，通过HeteroConv聚合结果；
#  3、可配置深度：通过num_layers控制卷积层数；
#  4、支持边权重：可融入边的重要性信息
#整体流程为：原始特征预处理→多层异构卷积→输出头映射，适用于异构图场景下的节点预测任务（如论文分类、作者影响力预测等）


class HeteroGNN(torch.nn.Module):
    def __init__(self, graph, hidden_channels, out_channels, num_layers=2):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers #卷积层数量（控制模型深度）
        
        # 1、存储节点特征维度
        self.node_types = graph.node_types # 获取异构图中所有节点类型（如["paper", "author", "venue"]）
        self.feature_dims = {node: graph[node].x.shape[1] for node in self.node_types}   # 记录每种节点的原始特征维度
        
        # 2、初始化嵌入层(节点特征预处理：由于异构图中不同类型节点的原始特征维度可能不同（如论文有 100 维特征，作者有 50 维特征），需要通过嵌入层将它们统一映射到相同的hidden_channels维度，便于后续卷积操作)
        self.embeddings = torch.nn.ModuleDict()
        for node_type in self.node_types:
            self.embeddings[node_type] = torch.nn.Sequential( # 每个节点类型的嵌入层是一个序列模型
                torch.nn.Linear(self.feature_dims[node_type], hidden_channels), # 线性层：将原始特征映射到隐藏维度 
                torch.nn.LeakyReLU(),
                torch.nn.Dropout(0.3) # Dropout层：随机丢弃30%神经元，防止过拟合
            )
        
        # 3、初始化异构卷积层（异构图的关键是存在多种边类型（如作者 - 写 - 论文、论文 - 引用 - 论文等），每种边类型需要独立的卷积操作）
        from torch_geometric.nn import GraphConv # 导入GraphConv（简单图卷积）
        self.convs = torch.nn.ModuleList()
        for i in range(num_layers):
            # 为每种边类型创建卷积层
            conv_dict = {} # 存储"边类型->卷积层"的映射
            for edge_type in graph.edge_types: # 遍历所有边类型（如[("author", "writes", "paper"), ...]）
                src, rel, dst = edge_type  # 解析边类型：(源节点类型, 关系类型, 目标节点类型)
                conv_dict[edge_type] = GraphConv((-1), hidden_channels) # 为该边类型创建GraphConv
            
            conv = HeteroConv(conv_dict, aggr='sum')  # 用HeteroConv封装所有边类型的卷积，聚合方式为"求和
            self.convs.append(conv)  # 将该层卷积加入ModuleList
        
        # 4、初始化线性层（输出头，将卷积层提取的特征映射到最终任务需要的维度（如分类任务的类别数））
        self.lin = torch.nn.Sequential(
            Linear(hidden_channels, hidden_channels), # 线性层：压缩特征
            torch.nn.LeakyReLU(),  
            torch.nn.Dropout(0.4), # Dropout层：进一步防止过拟合
            Linear(hidden_channels, out_channels) # 最终输出层：映射到目标维度
        )
        
        # 5、打印模型信息
        print(f"异构GNN模型初始化: {num_layers}层")
        print(f"节点类型: {self.node_types}")
        print(f"边类型: {graph.edge_types}")
    
    #x_dict：节点特征字典，格式为{节点类型: 特征矩阵}（如{"paper": tensor, "author": tensor}）
    # edge_index_dict：边索引字典，格式为{边类型: 边索引矩阵}
    # edge_weights_dict：边权重字典（可选），格式为{边类型: 权重向量}（用于加权图卷积）
    def forward(self, x_dict, edge_index_dict, edge_weights_dict=None):
        
        # ————————打印输入形状以调试
        # print("\n模型输入:")
        # print(f"节点特征: { {k: v.shape for k, v in x_dict.items()} }")
        # print(f"边索引: { {k: v.shape for k, v in edge_index_dict.items()} }")
        # if edge_weights_dict:
        #     print(f"边权重: { {k: v.shape for k, v in edge_weights_dict.items()} }")
        # else:
        #     print(f"----没有边权重!")
        
        # 1、多层卷积传播（核心传播逻辑）
            #* 对每种边类型，用对应的卷积层计算特征传递（源节点特征通过边传递到目标节点）
            #* 若有边权重，卷积时会考虑权重（如重要的边赋予更高权重）
            #* 对同一目标节点类型，聚合所有指向它的边类型的卷积结果（这里用累加，对应aggr='sum'）
            #* 对聚合后的特征应用 ReLU 激活函数，增强非线性表达能力
        for conv in self.convs: 
            out_dict = {} # 存储当前层的输出特征（按目标节点类型聚合
            for edge_type, edge_index in edge_index_dict.items():  # 遍历每种边类型
                src, rel, dst = edge_type # 解析边类型：(源节点, 关系, 目标节点)
                x_src, x_dst = x_dict[src], x_dict[dst] # 取源节点和目标节点特征

                # 是否使用边权重
                if edge_weights_dict is not None and edge_type in edge_weights_dict: # 带权重的图卷积：传入边权重
                    out = conv.convs[edge_type]((x_src, x_dst), edge_index,
                                                edge_weight=edge_weights_dict[edge_type])
                else:
                    out = conv.convs[edge_type]((x_src, x_dst), edge_index) # 普通图卷积：不带权重  

                if dst not in out_dict: # 聚合同一目标节点的不同边类型结果
                    out_dict[dst] = out     # 首次出现该目标节点，直接赋值
                else:
                    out_dict[dst] = out_dict[dst] + out   # 非首次出现，累加（对应HeteroConv的sum聚合）

            x_dict = {k: F.relu(v) for k, v in out_dict.items()}

        return self.lin(x_dict['paper'])   # 输出最终结果 数据集不同要改动：——》这里假设任务是预测"paper"节点的特征）
                                        #* 经过多层卷积后，取paper类型节点的特征，通过输出头self.lin映射到最终维度，作为模型输出。这说明该模型可能用于与论文相关的任务（如论文分类、影响力预测等）
