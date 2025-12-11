# 适用于异构图的MLP分类模型（专为论文节点设计）
import torch
import torch.nn.functional as F
from torch.nn import Linear, BatchNorm1d, ReLU, Dropout, ModuleList, ModuleDict
from torch_geometric.utils import scatter

class PaperClassifier(torch.nn.Module):
    def __init__(self, hidden_channels, num_features_per_type, num_layers=3, dropout_rate=0.5):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = Dropout(dropout_rate)
        
        # 为每种节点类型创建独立的输入层
        self.input_layers = ModuleDict()
        for node_type, in_channels in num_features_per_type.items():
            self.input_layers[node_type] = Linear(in_channels, hidden_channels)
        
        # 共享的隐藏层
        self.hidden_layers = ModuleList()
        self.batch_norms = ModuleList()
        
        for i in range(num_layers):
            # 第一层输入维度：自身特征 + 聚合特征
            input_dim = hidden_channels * 2 if i == 0 else hidden_channels
            self.hidden_layers.append(Linear(input_dim, hidden_channels))
            self.batch_norms.append(BatchNorm1d(hidden_channels))
        
        # 输出层（二分类）
        self.output = Linear(hidden_channels, 2)
        # self.dropout = Dropout(0.5)
        
    def forward(self, x_dict, edge_index_dict, edge_weight_dict=None):
        """
        x_dict: 不同类型节点的特征
        edge_index_dict: 不同类型边的索引
        edge_weight_dict: 不同类型边的权重（来自GraphCBAL）
        """
        # 应用输入层处理每种节点类型
        x_dict = {
            node_type: F.relu(self.input_layers[node_type](x))
            for node_type, x in x_dict.items()
        }
        
        # 只聚合指向论文节点的邻居特征
        paper_node_type = 'paper'
        agg_list = []
        
        # 收集所有指向论文节点的边
        in_edges = [edge_type for edge_type in edge_index_dict 
                   if edge_type[2] == paper_node_type]
        
        # 聚合邻居特征
        for edge_type in in_edges:
            src_type, rel_type, dst_type = edge_type
            edge_index = edge_index_dict[edge_type]
            edge_weight = edge_weight_dict.get(edge_type, None) if edge_weight_dict else None
            
            # 获取源节点索引
            src_indices = edge_index[0]
            # 选择与边相关的源节点特征
            selected_src_features = x_dict[src_type][src_indices]
            
            # 使用加权聚合
            if edge_weight is not None:
                weighted_src = selected_src_features * edge_weight.view(-1, 1)
            else:
                weighted_src = selected_src_features
                
            # 使用scatter进行高效聚合（均值）
            agg = scatter(weighted_src, edge_index[1], 
                        dim=0, dim_size=x_dict[paper_node_type].size(0), reduce='mean')
            agg_list.append(agg)
        
        # 合并聚合特征
        if agg_list:
            aggregated_feature = torch.mean(torch.stack(agg_list), dim=0)
        else:
            aggregated_feature = torch.zeros_like(x_dict[paper_node_type])
        
        # 准备MLP输入：论文自身特征 + 聚合特征
        x_self = x_dict[paper_node_type]
        x_combined = torch.cat([x_self, aggregated_feature], dim=1)
        
        # MLP处理（带残差连接）
        x = x_combined
        for i in range(self.num_layers):
            # 线性变换 + 批归一化 + 激活
            x = self.hidden_layers[i](x)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = self.dropout(x)
            
            # 残差连接（从第二层开始）
            if i > 0:
                x = x + residual
            residual = x
        
        return self.output(x)