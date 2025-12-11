
# 静态GrapCBAL：基于类别分布调整边权重，解决类别不平衡问题
from typing import Any, Union
import torch
import numpy as np
from collections import defaultdict
import random
from gnn_model import HeteroGNN


class GraphCBALStatic:
    def __init__(self, graph, target_node_type='paper', target_label='y'):
        self.graph = graph
        self.target_node_type = target_node_type
        self.target_label = target_label
        self.edge_weights = {}  # 存储不同类型边的权重
        
    def calculate_class_distribution(self):
        """计算目标节点的类别分布"""
        # 从图中获取目标节点的标签
        if hasattr(self.graph[self.target_node_type], self.target_label):
            labels = getattr(self.graph[self.target_node_type], self.target_label).numpy()
        else:
            print(f"警告: 目标节点类型 '{self.target_node_type}' 没有属性 '{self.target_label}'")
            return {}
        
        # 确保标签是整数类型
        labels = labels.astype(int)
        
        # 计算类别分布
        unique, counts = np.unique(labels, return_counts=True)
        total = len(labels)
        self.class_freq = {cls: count / total for cls, count in zip(unique, counts)}
        print(f"类别分布: {self.class_freq}")
        return self.class_freq
    
    def adjust_edge_weights(self):
        """根据类别平衡调整不同关系边的权重"""
        # 计算类别分布
        self.calculate_class_distribution()
        
        if not self.class_freq:
            print("无法计算类别分布，跳过权重调整")
            return {}
        
        # 找到少数类和多数类
        minority_class = min(self.class_freq, key=self.class_freq.get) # type: ignore
        majority_class = max(self.class_freq, key=self.class_freq.get) # type: ignore
        
        minority_freq = self.class_freq[minority_class]
        majority_freq = self.class_freq[majority_class]
        
        # 计算权重
        minority_weight = 1.0 / minority_freq
        majority_weight = 1.0 / majority_freq
        
        print(f"少数类权重: {minority_weight:.4f}, 多数类权重: {majority_weight:.4f}")
        
        # 对每种类型的边计算权重
        for edge_type in self.graph.edge_types:
            src_type, rel_type, dst_type = edge_type
            
            # 如果边连接到目标节点类型
            if src_type == self.target_node_type or dst_type == self.target_node_type:
                # 确定目标节点在边中的位置
                if src_type == self.target_node_type:
                    target_indices = self.graph[edge_type].edge_index[0]
                else:
                    target_indices = self.graph[edge_type].edge_index[1]
                
                # 确保索引在有效范围内
                if target_indices.max() >= len(getattr(self.graph[self.target_node_type], self.target_label)):
                    print(f"警告: 边类型 {edge_type} 的索引超出范围")
                    continue
                
                # 获取目标节点的标签
                labels = getattr(self.graph[self.target_node_type], self.target_label)[target_indices]
                
                # 为每条边分配权重
                weights = torch.ones_like(labels, dtype=torch.float32)
                
                # 为少数类边分配更高的权重
                weights[labels == minority_class] = minority_weight
                weights[labels == majority_class] = majority_weight
                
                # 存储权重
                self.edge_weights[edge_type] = weights
                print(f"调整边权重: {edge_type}, 权重均值: {weights.mean().item():.4f}")
        
        return self.edge_weights


def calculate_uncertainty_reward(model, selected_indices, graph):
    """
    基于模型预测不确定性的奖励
    """
    model.eval()
    with torch.no_grad():
        # 获取模型对所有节点的预测
        out = model(graph.x_dict, graph.edge_index_dict)
        probs = torch.softmax(out, dim=1)
        
        # 计算选择节点的平均不确定性（使用熵）
        uncertainty = -torch.sum(probs[selected_indices] * torch.log(probs[selected_indices] + 1e-10), dim=1)
        avg_uncertainty = torch.mean(uncertainty).item()
        
        # 不确定性越高，奖励越高（因为我们希望选择模型不确定的节点）
        return avg_uncertainty

def calculate_diversity_reward(selected_indices, graph, feature_name='x'):
    """
    基于节点特征多样性的奖励
    """
    selected_features = graph[feature_name][selected_indices]
    
    # 计算特征之间的平均余弦距离（多样性越高，距离越大）
    similarity = torch.nn.functional.cosine_similarity(
        selected_features.unsqueeze(1), 
        selected_features.unsqueeze(0), 
        dim=2
    )
    
    # 对角线是自身相似性（为1），我们不需要
    mask = 1 - torch.eye(len(selected_indices))
    avg_diversity = 1 - (torch.sum(similarity * mask) / torch.sum(mask))
    
    return avg_diversity.item()

# 动态强化学习GraphCBAL
# """
# ​​智能体（Agent）​​: GraphCBAL本身作为智能体,它学习如何选择节点和调整边权重
# ​​状态（State）​​: 当前的节点选择概率分布(node_probs)和边权重(edge_weights)
# ​​动作（Action）​​: 每轮选择哪些节点进行训练(select_nodes)
# 奖励（Reward）​​: 基于模型性能计算的奖励值(calculate_reward)
# ​​策略更新（Policy Update）​​: 根据奖励更新节点选择概率(update_node_probs)
# """
class GraphCBAL:
    def __init__(self, graph, target_node_type='paper', target_label='y', allowed_indices=None):
        """
        基于动态节点选择的图类别平衡器
            graph: 异构图对象、 target_node_type: 目标节点类型 (默认为'paper')、 target_label: 目标标签属性名 (默认为'y')
        """
        self.graph = graph
        self.target_node_type = target_node_type
        self.target_label = target_label
        self.edge_weights = {}  # 存储不同类型边的权重
        self._previous_selected_features  = None
        self.current_reward: Union[float, np.floating[Any]] = 0.0  # 推荐

        # 修复：限制节点选择范围
        if allowed_indices is not None:
            self.allowed_indices = allowed_indices
        else:
            # 如果没有指定，默认使用所有节点（保持向后兼容）
            self.allowed_indices = torch.arange(graph[target_node_type].num_nodes)

        """初始化节点选择概率"""
        # 获取目标节点数量，初始化为节点选择概率均匀分布
         # 只在允许的索引上初始化概率分布
        num_allowed = len(self.allowed_indices)
        self.node_probs = torch.ones(num_allowed, dtype=torch.float32) / num_allowed

        print(f"初始化节点选择概率: 仅从 {num_allowed} 个允许节点中选择")
        self.initialize_edge_weights()  # 初始化边权重

    """初始化所有边权重为1.0"""
    def initialize_edge_weights(self):
        # 1、遍历所有边类型
        for edge_type in self.graph.edge_types:
            # 2、获取当前边类型的索引
            edge_index = self.graph[edge_type].edge_index
            num_edges = edge_index.size(1)
            
            # 3、为每种边类型创建全1的权重张量
            self.edge_weights[edge_type] = torch.ones(num_edges, dtype=torch.float32)
            print(f"初始化边权重: {edge_type}, 数量: {num_edges}")
        
        return self.edge_weights

    """计算目标节点的类别分布"""
    def calculate_class_distribution(self):
        # 1、检查目标节点是否有标签属性
        if hasattr(self.graph[self.target_node_type], self.target_label):
            labels = getattr(self.graph[self.target_node_type], self.target_label).numpy()
        else:
            print(f"警告: 目标节点类型 '{self.target_node_type}' 没有属性 '{self.target_label}'")
            return {}
        
        # 2、将标签转换为int类型
        labels = labels.astype(int)
        
        # 3、计算标签所有类别的频率分布（少数类、多数类）
        unique, counts = np.unique(labels, return_counts=True)
        total = len(labels)
        class_freq = {cls: count / total for cls, count in zip(unique, counts)}
        print(f"类别分布: {class_freq}")
        return class_freq
    
    def _calculate_probability_scores(self, candidate_indices):
        """计算基于节点选择概率的得分"""
        return self.node_probs[candidate_indices]
    
    def _calculate_uncertainty_scores(self, candidate_indices, model):
        """基于模型预测不确定性计算得分（熵越高，不确定性越大）"""
        model.eval()
        with torch.no_grad():
            # 获取模型预测
            out = model(self.graph.x_dict, self.graph.edge_index_dict, self.edge_weights)
            probs = torch.softmax(out[candidate_indices], dim=1)
            
            # 计算熵（不确定性度量）
            entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
            return entropy
    
    def _calculate_diversity_scores(self, candidate_indices):
        """基于特征空间多样性计算得分"""
        features = self.graph[self.target_node_type].x[candidate_indices]
        
        if len(candidate_indices) <= 1:
            return torch.ones(len(candidate_indices))
        
        # 计算候选节点与已选节点的平均余弦相似度（负值，因为相似度越低越好）
        if hasattr(self, '_previous_selected_features') and self._previous_selected_features is not None:
            # 计算与历史选择节点的最小相似度（鼓励选择不同的节点）
            similarity = torch.nn.functional.cosine_similarity(
                features.unsqueeze(1), 
                self._previous_selected_features.unsqueeze(0),  
                dim=2
            )
            min_similarity = torch.min(similarity, dim=1)[0]  # 取最小相似度
            diversity_scores = 1 - min_similarity  # 相似度越低，多样性得分越高
        else:
            # 如果没有历史数据，使用节点间的分散度
            diversity_scores = self._calculate_intra_diversity(features)
        
        return diversity_scores
    def _calculate_intra_diversity(self, features):
        """计算候选节点内部的多样性"""
        if len(features) <= 1:
            return torch.ones(len(features))
        
        # 计算每个节点到其他节点的平均距离
        similarity_matrix = torch.nn.functional.cosine_similarity(
            features.unsqueeze(1), features.unsqueeze(0), dim=2
        )
        
        # 对角线设为0（自身相似性）
        mask = torch.eye(len(features)) == 0
        avg_similarity = torch.sum(similarity_matrix * mask.float(), dim=1) / (len(features) - 1)
        
        return 1 - avg_similarity  # 平均相似度越低，多样性越高

    def _normalize_scores(self, scores):
        """标准化得分到[0,1]范围"""
        if scores.max() == scores.min():
            return torch.ones_like(scores)
        return (scores - scores.min()) / (scores.max() - scores.min())
    
    def _balance_minority_classes(self, selected_indices, k_nodes):
        """确保选择的节点包含足够的少数类样本"""
        labels = getattr(self.graph[self.target_node_type], self.target_label)
        minority_class = self.get_minority_class()
        
        # 计算当前选择的少数类数量
        current_minority_count = torch.sum(labels[selected_indices] == minority_class).item()
        target_minority_ratio = min(0.3, torch.mean((labels == minority_class).float()).item() * 1.5)
        target_minority_count = int(target_minority_ratio * k_nodes)
        
        additional_needed = max(0, target_minority_count - current_minority_count)
        
        if additional_needed > 0:
            minority_indices = torch.where(labels == minority_class)[0]
            unselected_minority = torch.tensor([
                idx for idx in minority_indices if idx not in selected_indices
            ])
            
            if len(unselected_minority) > 0:
                replace_count = min(additional_needed, len(unselected_minority))
                # 根据多样性选择要替换的节点
                to_replace = self._select_nodes_to_replace(selected_indices, replace_count)
                
                if len(to_replace) > 0:
                    # 用少数类节点替换
                    new_minority = unselected_minority[torch.randperm(len(unselected_minority))[:replace_count]]
                    selected_indices[to_replace] = new_minority
        
        return selected_indices


    """根据当前概率分布选择节点"""
    # 要根据节点选择概率、模型预测不确定性高的（通过熵值越高越不确定）、节点在特征空间中分散多样性（余弦相似度） 
    def select_nodes(self, k, model=None, current_epoch=0):
        """
        改进的节点选择策略：结合概率、不确定性和多样性
        节点选择概率(60%) + 模型预测不确定性(20%) + 特征空间多样性(20%)
        """
        num_nodes = len(self.node_probs)
        k_nodes = int(k * num_nodes)
        
        # 基础：基于概率的初步选择
        base_indices = torch.multinomial(self.node_probs, min(2*k_nodes, num_nodes), replacement=False)
        
        if model is None or len(base_indices) == 0:
            # 回退到原始策略
            return self._fallback_selection(k)
        # 计算三个维度的得分
        prob_scores = self._calculate_probability_scores(base_indices)
        uncertainty_scores = self._calculate_uncertainty_scores(base_indices, model)
        diversity_scores = self._calculate_diversity_scores(base_indices)
        # 标准化得分
        prob_scores = self._normalize_scores(prob_scores)
        uncertainty_scores = self._normalize_scores(uncertainty_scores)
        diversity_scores = self._normalize_scores(diversity_scores)
         # 加权综合得分 (60%概率 + 20%不确定性 + 20%多样性)
        combined_scores = (
            0.6 * prob_scores + 
            0.2 * uncertainty_scores + 
            0.2 * diversity_scores
        )
        # 选择top-k节点
        _, selected_from_base = torch.topk(combined_scores, k_nodes)
        selected_indices = base_indices[selected_from_base]  
        # 少数类平衡后处理
        selected_indices = self._balance_minority_classes(selected_indices, k_nodes)    
        
        
        return selected_indices 
    

    def _fallback_selection(self, k):
        """回退选择策略（当模型不可用时）"""
        num_nodes = len(self.node_probs)
        k_nodes = int(k * num_nodes)
        selected_indices = torch.multinomial(self.node_probs, k_nodes, replacement=False)
        return self._balance_minority_classes(selected_indices, k_nodes)
    
    def _select_nodes_to_replace(self, selected_indices, replace_count):
        """选择要替换的节点（基于多样性和多数类状态）"""
        if replace_count <= 0 or len(selected_indices) == 0:
            return torch.tensor([])
        
        labels = getattr(self.graph[self.target_node_type], self.target_label)
        majority_class = 1 - self.get_minority_class()  # 假设二分类
        
        # 优先替换多数类节点
        majority_mask = labels[selected_indices] == majority_class
        majority_indices = torch.where(majority_mask)[0]
        
        if len(majority_indices) >= replace_count:
            return majority_indices[torch.randperm(len(majority_indices))[:replace_count]]
        else:
            # 如果多数类不够，补充一些随机节点
            additional_needed = replace_count - len(majority_indices)
            other_indices = torch.where(~majority_mask)[0]
            additional = other_indices[torch.randperm(len(other_indices))[:additional_needed]]
            return torch.cat([majority_indices, additional])


    """
    改进的奖励函数：平衡性能、泛化性和稳定性
    维度1: 类别平衡度 (20%)
    维度2: 少数类性能 (30%) 
    维度3: 模型泛化性 (25%)
    维度4: 不确定性奖励 (15%)
    维度5: 训练稳定性 (10%)
    """
    def calculate_reward(self, selected_indices, model_performance, class_f1_scores, 
                        class_recall_scores, class_precision_scores, model, graph, train_performance=None, current_epoch=0):
        # 1. 类别分布平衡度奖励
        balance_reward = self._calculate_balance_reward(selected_indices)
         # 2. 少数类性能奖励（保持原有逻辑但优化权重）
        minority_reward = self._calculate_minority_performance_reward(
            class_f1_scores, class_recall_scores, class_precision_scores
        )
        # 3. 模型泛化性奖励（新增）
        generalization_reward = self._calculate_generalization_reward(
            model_performance, train_performance, current_epoch
        )
        # 4. 不确定性奖励（新增）
        uncertainty_reward = self._calculate_uncertainty_reward(selected_indices, model, graph)
        # 5. 训练稳定性奖励（新增）
        stability_reward = self._calculate_stability_reward(current_epoch)
        # 加权综合奖励
        reward = (
            0.20 * balance_reward +        # 类别平衡
            0.30 * minority_reward +       # 少数类性能
            0.25 * generalization_reward + # 泛化能力
            0.15 * uncertainty_reward +    # 不确定性探索
            0.10 * stability_reward        # 训练稳定性
        )
        # 调试信息
        if current_epoch % 10 == 0:
            print(f"奖励分解: 平衡={balance_reward:.3f}, 少数类={minority_reward:.3f}, "
                f"泛化={generalization_reward:.3f}, 不确定={uncertainty_reward:.3f}, "
                f"稳定={stability_reward:.3f}, 总奖励={reward:.3f}")
        
        return reward    
    
        
    def _calculate_balance_reward(self, selected_indices):
        """计算类别分布平衡度奖励"""
        labels = getattr(self.graph[self.target_node_type], self.target_label)[selected_indices]
        if len(labels) == 0:
            return 0.0
        # 计算选择节点的类别分布
        unique, counts = torch.unique(labels, return_counts=True)
        class_proportions = counts.float() / len(labels)
        # 理想平衡分布（各类别均匀）
        ideal_proportion = 1.0 / len(unique)
        # 计算与理想分布的KL散度（越小越好）
        kl_divergence = torch.sum(class_proportions * torch.log(class_proportions / ideal_proportion + 1e-10))
        # 转换为奖励（KL散度越小，奖励越高）
        balance_reward = 1.0 / (1.0 + kl_divergence.item())
        return balance_reward
    def _calculate_minority_performance_reward(self, class_f1_scores, class_recall_scores, class_precision_scores):
        """计算少数类性能奖励（优化版）"""
        minority_class = self.get_minority_class()
        minority_f1 = class_f1_scores.get(minority_class, 0.0)
        minority_recall = class_recall_scores.get(minority_class, 0.0)
        minority_precision = class_precision_scores.get(minority_class, 0.0)
        # 更平衡的权重分配# 召回率最重要（避免漏检），F1分数次之，精确率作为约束
        recall_weight = 0.5
        f1_weight = 0.3
        precision_weight = 0.2
        # 精确率惩罚（仅在过低时惩罚）
        precision_penalty = 0.0
        if minority_precision < 0.15:  # 提高阈值
            precision_penalty = (0.15 - minority_precision) * 0.2
        minority_reward = (
            minority_recall * recall_weight +
            minority_f1 * f1_weight +
            minority_precision * precision_weight -
            precision_penalty
        )
        return max(0.0, minority_reward)
    def _calculate_generalization_reward(self, val_performance, train_performance, current_epoch):
        """计算模型泛化性奖励（防止过拟合）"""
        if train_performance is None or val_performance is None:
            return 0.5  # 默认值
        # 计算训练-验证差距（越小说明泛化越好）
        performance_gap = abs(train_performance - val_performance)
        # 差距惩罚（差距越大，惩罚越大）
        gap_penalty = max(0.0, performance_gap - 0.1) * 2.0  # 允许10%的合理差距
        # 基础泛化奖励
        base_reward = val_performance  # 验证性能仍然是基础
        # 综合考虑：高验证性能 + 小泛化差距
        generalization_reward = base_reward - gap_penalty
        # 随着训练进行，逐渐加强泛化性要求
        epoch_factor = min(1.0, current_epoch / 100.0)  # 100轮后完全生效
        generalization_reward = (1.0 - epoch_factor) * base_reward + epoch_factor * generalization_reward
        return max(0.0, generalization_reward)
    def _calculate_uncertainty_reward(self, selected_indices, model, graph):
        """计算不确定性奖励（鼓励探索）"""
        model.eval()
        with torch.no_grad():
            out = model(graph.x_dict, graph.edge_index_dict, self.edge_weights)
            probs = torch.softmax(out[selected_indices], dim=1)
            # 计算预测熵（不确定性度量）
            entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
            avg_uncertainty = torch.mean(entropy).item()
        # 不确定性越高，奖励越高（鼓励探索难样本）
        return avg_uncertainty
    def _calculate_stability_reward(self, current_epoch):
        """计算训练稳定性奖励"""
        if not hasattr(self, 'reward_history') or len(self.reward_history) < 3:
            # 初始化奖励历史
            self.reward_history = []
            return 0.5  # 默认稳定性奖励
        # 记录当前奖励（在外部调用时记录）
        if hasattr(self, 'current_reward'):
            self.reward_history.append(self.current_reward)
        # 只保留最近10个奖励值
        if len(self.reward_history) > 10:
            self.reward_history = self.reward_history[-10:]
        # 计算奖励的稳定性（标准差越小越稳定）
        if len(self.reward_history) >= 3:
            rewards_array = np.array(self.reward_history)
            stability = 1.0 / (1.0 + np.std(rewards_array))  # 标准差越小，稳定性越高
        else:
            stability = 0.5
        return stability
    
    """获取少数类"""    
    def get_minority_class(self):
        labels = getattr(self.graph[self.target_node_type], self.target_label).numpy()
        unique, counts = np.unique(labels, return_counts=True)
        return unique[np.argmin(counts)]
    
    """策略更新：根据奖励更新节点选择概率"""
    # 根据1、全局模型走一次计算每个节点的性能得分（少数类正确高奖励+错误低奖励）
    # 2、被选中且预测正确降低 3、未被选中的略微增加 4、确保概率非负并归一化
    def update_node_probs(self, selected_original_indices, reward, model=None, graph=None, current_epoch=0, penalty_factor=0.5,exploration_decay=0.95, uncertainty_weight=0.3):
        # 1. 映射索引
        selected_mask = torch.isin(self.allowed_indices, selected_original_indices)
        selected_prob_indices = torch.where(selected_mask)[0]
        if len(selected_prob_indices) == 0:
            return self.node_probs
        # 初始化历史记录（如果不存在）
        if not hasattr(self, 'selection_history'):
            self.selection_history = torch.zeros_like(self.node_probs)
            self.uncertainty_scores = torch.zeros_like(self.node_probs)
            self.last_update_epoch = torch.zeros_like(self.node_probs)
        # 2. 更新选择历史记录
        self.selection_history[selected_prob_indices] += 1
        self.last_update_epoch[selected_prob_indices] = current_epoch
        # 3. 计算多维度调整因子
        with torch.no_grad():
            # 3.1 选择频率衰减因子（抑制过度选择的节点）
            frequency_penalty = self._calculate_frequency_penalty(selected_prob_indices,  exploration_decay)
            # 3.2 不确定性奖励因子（鼓励选择不确定节点）
            uncertainty_bonus = self._calculate_uncertainty_bonus(selected_original_indices,  model, graph, uncertainty_weight)
            # 3.3 时间衰减因子（激活长期未选择的节点）
            recency_bonus = self._calculate_recency_bonus(current_epoch)
            # 3.4 多样性保持因子
            diversity_factor = self._calculate_diversity_factor(selected_original_indices, graph)
         # 4. 综合更新节点概率
        self._apply_comprehensive_update(selected_prob_indices, reward, penalty_factor,
                                    frequency_penalty, uncertainty_bonus, 
                                    recency_bonus, diversity_factor, current_epoch)
        return self.node_probs
    def _calculate_frequency_penalty(self, selected_prob_indices, exploration_decay):
        """计算选择频率惩罚（抑制过度选择的节点）"""
        # 指数衰减：选择次数越多的节点，奖励效果越弱
        frequency_penalty = exploration_decay ** self.selection_history[selected_prob_indices]
        return frequency_penalty
    def _calculate_uncertainty_bonus(self, selected_original_indices, model, graph, uncertainty_weight):
        """计算不确定性奖励（鼓励探索难样本）"""
        if model is None or graph is None:
            return torch.ones(len(selected_original_indices))
        model.eval()
        with torch.no_grad():
            # 获取模型预测
            out = model(graph.x_dict, graph.edge_index_dict, self.edge_weights)
            probs = torch.softmax(out[selected_original_indices], dim=1) 
            # 计算熵（不确定性）
            entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1) 
            # 归一化并加权
            if entropy.max() > entropy.min():
                normalized_entropy = (entropy - entropy.min()) / (entropy.max() - entropy.min())
            else:
                normalized_entropy = torch.ones_like(entropy)
            uncertainty_bonus = 1.0 + uncertainty_weight * normalized_entropy
        return uncertainty_bonus
    def _calculate_recency_bonus(self, current_epoch, recency_decay=0.99):
        """计算时间衰减奖励（激活长期未选择的节点）"""
        # 计算每个节点距离上次被选择的轮数
        epochs_since_selection = current_epoch - self.last_update_epoch
        
        # 时间衰减：越久未被选择，奖励加成越高
        recency_bonus = recency_decay ** epochs_since_selection
        return recency_bonus
    def _calculate_diversity_factor(self, selected_original_indices, graph):
        """计算多样性因子（鼓励选择特征空间分散的节点）"""
        if len(selected_original_indices) <= 1:
            return torch.ones(len(selected_original_indices))
        # 获取已选节点特征
        selected_features = graph[self.target_node_type].x[selected_original_indices]
        # 计算与历史选择节点的最小相似度
        if hasattr(self, '_previous_selected_features') and self._previous_selected_features is not None:
            similarity = torch.nn.functional.cosine_similarity(
                selected_features.unsqueeze(1), 
                self._previous_selected_features.unsqueeze(0), 
                dim=2
            )
            min_similarity = torch.min(similarity, dim=1)[0]
            diversity_factor = 1.1 - min_similarity  # 相似度越低，多样性因子越高
        else:
            diversity_factor = torch.ones(len(selected_original_indices))
        return diversity_factor
    def _apply_comprehensive_update(self, selected_prob_indices, reward, penalty_factor,
                              frequency_penalty, uncertainty_bonus, recency_bonus, 
                              diversity_factor, current_epoch):
        """应用综合概率更新"""
        all_indices = torch.arange(len(self.node_probs))
        unselected = all_indices[~torch.isin(all_indices, selected_prob_indices)]
        
        # 1. 对选中节点的综合更新
        if len(selected_prob_indices) > 0:
            # 基础奖励 × 频率惩罚 × 不确定性奖励 × 多样性因子
            # 检查尺寸一致性
            expected_size = len(selected_prob_indices)
            
            # 调整uncertainty_bonus尺寸（如果不同）
            if len(uncertainty_bonus) != expected_size:
                uncertainty_bonus = torch.ones(expected_size, device=uncertainty_bonus.device)
            
            # 调整diversity_factor尺寸（如果不同）
            if len(diversity_factor) != expected_size:
                diversity_factor = torch.ones(expected_size, device=diversity_factor.device)
            
            # 调整frequency_penalty尺寸（如果不同）
            if len(frequency_penalty) != expected_size:
                frequency_penalty = torch.ones(expected_size, device=frequency_penalty.device)
        
        # 现在所有张量尺寸应该一致
        comprehensive_reward = reward * frequency_penalty * uncertainty_bonus * diversity_factor
        self.node_probs[selected_prob_indices] *= (1 + comprehensive_reward)
        
        # 2. 对未选中节点的更新（考虑时间衰减）
        if len(unselected) > 0:
            # 基础惩罚，但被时间衰减缓解
            base_penalty = 1 - reward * penalty_factor
            time_mitigated_penalty = base_penalty * recency_bonus[unselected]
            self.node_probs[unselected] *= time_mitigated_penalty
            
            # 3. 对未选中的少数类节点特殊处理
            labels = getattr(self.graph[self.target_node_type], self.target_label)
            minority_class = self.get_minority_class()
            
            # 映射回原始索引计算少数类
            original_unselected = self.allowed_indices[unselected]
            minority_mask = (labels[original_unselected] == minority_class)
            minority_unselected = unselected[minority_mask]
            
            if len(minority_unselected) > 0:
                # 对少数类节点应用更轻的惩罚 + 时间衰减奖励
                minority_penalty = 1 - reward * penalty_factor * 0.3
                minority_penalty = minority_penalty * recency_bonus[minority_unselected] * 1.1  # 额外奖励
                self.node_probs[minority_unselected] *= minority_penalty
        # 4. 概率平滑和归一化
        self._smooth_and_normalize_probs(current_epoch)
    def _smooth_and_normalize_probs(self, current_epoch, smoothing_factor=0.1, min_prob=1e-6):
        """概率平滑和归一化"""
        # 应用拉普拉斯平滑，防止概率极端化
        avg_prob = torch.mean(self.node_probs)
        smoothed_probs = (1 - smoothing_factor) * self.node_probs + smoothing_factor * avg_prob
        
        # 确保最小概率
        self.node_probs = torch.clamp(smoothed_probs, min=min_prob)
        
        # 归一化
        self.node_probs /= self.node_probs.sum()
        
        # 定期重置极端概率（防止某些节点概率过低）
        if current_epoch % 50 == 0:
            self._reset_extreme_probs(reset_threshold=0.001)
    def _reset_extreme_probs(self, reset_threshold=0.001):
        """重置概率过低的节点"""
        reset_mask = self.node_probs < reset_threshold
        if torch.any(reset_mask):
            num_reset = torch.sum(reset_mask).item()
            avg_prob = torch.mean(self.node_probs[~reset_mask]).item() if torch.any(~reset_mask) else 1.0/len(self.node_probs)
            
            # 将过低概率重置为平均值
            self.node_probs[reset_mask] = avg_prob * 0.5  # 重置为平均值的一半，给予机会但不过度
            
            # 重新归一化
            self.node_probs /= self.node_probs.sum()
            print(f"第{num_reset}个概率过低的节点已被重置")



    """根据选择的节点调整边权重
        作用：1、调整后的边权重作为GNN消息传递的调制因子，影响邻居节点间的信息聚合；
              2、每轮训练根据节点选择策略更新权重，实现训练过程的自适应优化
              3、策略反馈：基于节点选择效果调整边权重，形成"动作-奖励-状态更新"的完整循环
        预期提升的性能指标：
              1、少数类召回率：通过增强少数类相关边的权重，显著提升模型对少数类样本的识别能力
              2、F1分数平衡：在保持整体准确率的同时，改善少数类的F1分数，实现更均衡的性能。
              3、训练稳定性：动态权重调整有助于防止模型过早收敛到多数类主导的次优解
    """    
    def adjust_edge_weights_based_on_selection(self, selected_indices):
        # 1、获取选择的节点标签
        labels = getattr(self.graph[self.target_node_type], self.target_label)[selected_indices]
        
        # 2、计算选择的节点类别分布
        unique, counts = torch.unique(labels, return_counts=True)
        class_counts = {cls.item(): count.item() for cls, count in zip(unique, counts)}
        total = len(labels)
        class_freq = {cls: count/total for cls, count in class_counts.items()}
        
        # 3、确定少数类和多数类
        if len(class_freq) > 1:
            minority_class = min(class_freq.items(), key=lambda x: x[1])[0]
            majority_class = max(class_freq.items(), key=lambda x: x[1])[0]
        else:
            minority_class = majority_class = next(iter(class_freq.keys()))
        
        # 4、
        minority_freq = class_freq[minority_class]
        majority_freq = class_freq[majority_class]
        
        # 4、计算少数类和多数类的权重（频率的倒数）_少数类获得更高权重（频率越低权重越高），多数类获得较低权重。
        minority_weight = min(1.0 / minority_freq, 5.0)
        majority_weight = max(1.0 / majority_freq, 0.5)
                
        # 5、遍历所有边类型，对每种类型的边计算权重
        for edge_type in self.graph.edge_types:
            src_type, rel_type, dst_type = edge_type
            
            # 6、只调整与目标节点类型（如'paper'）相连的边。为连接到目标节点的边分配权重
            if src_type == self.target_node_type or dst_type == self.target_node_type:
                # 确定目标节点在边中的位置
                if src_type == self.target_node_type:
                    target_indices = self.graph[edge_type].edge_index[0]
                else:
                    target_indices = self.graph[edge_type].edge_index[1]
                
                # 确保索引在有效范围内
                if target_indices.max() >= len(getattr(self.graph[self.target_node_type], self.target_label)):
                    print(f"警告: 边类型 {edge_type} 的索引超出范围")
                    continue
                
                # 获取目标节点的标签
                edge_labels = getattr(self.graph[self.target_node_type], self.target_label)[target_indices]
                
                # 为每条边分配权重
                weights = torch.ones_like(edge_labels, dtype=torch.float32)
                
                # 6.1、根据边两端节点的类别标签分配不同的权重值
                if len(class_freq) > 1:
                    weights[edge_labels == minority_class] = minority_weight
                    weights[edge_labels == majority_class] = majority_weight
                
                # 存储权重
                self.edge_weights[edge_type] = weights
                # print(f"调整边权重: {edge_type}, 权重均值: {weights.mean().item():.4f}")
        
        return self.edge_weights
    
    def get_current_edge_weights(self):
        """获取当前边权重"""
        return self.edge_weights