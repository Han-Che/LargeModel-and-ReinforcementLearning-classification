# 训练模型并评估分类性能；
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '300'  # 增加超时时间
import numpy as np
import torch
from show import classification_report, print_probability_stats
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import copy
from datetime import datetime
from torch.optim.lr_scheduler import ReduceLROnPlateau



def add_feature_noise(x, noise_level=0.05):
    """向特征添加随机噪声"""
    if noise_level > 0:
        noise = torch.randn_like(x) * noise_level
        return x + noise
    return x

# 注意：​​patience >= 40 → 完美性能， patience <= 38 → 性能下降
# 如何给该函数加一个ReduceLROnPlateau调度器
def train_dynamic(model, graph, epochs=100, lr=0.001, patience=5, noise_level=0.03, log_freq=10, k=0.2):
    """使用动态GraphCBAL训练模型 (含早停和数据增强) """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    model = model.to(device)
    graph = graph.to(device)
    
    # 创建验证集掩码(从训练集中再抽取20%用于验证集)
    train_indices = torch.where(graph['paper'].train_mask)[0].cpu().numpy()
    np.random.shuffle(train_indices)
    split_idx = int(0.8 * len(train_indices))
    # 修复：明确分离训练集和验证集索引
    train_indices_tensor = torch.tensor(train_indices[:split_idx], device=device)  # 训练集索引
    val_indices_tensor = torch.tensor(train_indices[split_idx:], device=device)    # 验证集索引
    # 创建掩码
    train_mask = torch.zeros_like(graph['paper'].train_mask)
    val_mask = torch.zeros_like(graph['paper'].train_mask)
    train_mask[train_indices_tensor] = True
    val_mask[val_indices_tensor] = True
    
    # 初始化GraphCBAL时传入训练集索引，限制选择范围
    from graph_cbal import GraphCBAL
    cbal = GraphCBAL(graph, target_node_type='paper', target_label='y', 
                    allowed_indices=train_indices_tensor)  # 新增参数
    
    # 初始化优化器和损失函数 ——》使用带权重的交叉熵损失
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.9, patience=20, min_lr=1e-6)

    train_y = graph['paper'].y[train_mask].cpu().numpy()
    class_counts = np.bincount(train_y)
    class_weights = 1. / class_counts
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)#嵌入特征信息后，在>=20000数据集时，效果好

    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1_minority': [],
        'val_recall_minority': [],  # 新增少数类召回率跟踪
        "val_precision_minority": [],
        'best_epoch': 0
    }
    
    # 早停机制变量
    best_score = -float('inf') 
    # best_score = float('inf') 
    best_model_state = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        epoch_start_time = datetime.now()
        
        #1、Action选择动作 
        selected_indices = cbal.select_nodes(k, model=model, current_epoch=epoch)  # 选择的节点

        train_indices = torch.where(graph['paper'].train_mask)[0]
        selected_indices = selected_indices[torch.isin(selected_indices, train_indices)]
        print(f"本轮实际选择 {len(selected_indices)} 个训练节点")
        
        current_train_mask = torch.zeros_like(train_mask)
        current_train_mask[selected_indices] = True
        model.train()
        optimizer.zero_grad()

        #对目标节点添加噪声数据增强
        noisy_x_dict = copy.deepcopy(graph.x_dict) 
        for node_type in noisy_x_dict:
            if node_type == 'paper':
                # 创建掩码：仅对选中的训练节点添加噪声
                node_mask = torch.zeros(graph[node_type].num_nodes, dtype=torch.bool) 
                node_mask[selected_indices] = True
                noisy_x_dict[node_type][node_mask] = add_feature_noise( # 添加噪声
                    noisy_x_dict[node_type][node_mask], 
                    noise_level
                )
            else:
                noisy_x_dict[node_type] = add_feature_noise( # 对其他节点添加较小噪声
                    noisy_x_dict[node_type], 
                    noise_level * 0.3
                )

        # 获取边权重——作用是什么？？
        edge_weights_dict = cbal.get_current_edge_weights()

        # 3、前向传播（使用增强特征和调整后的边权重）
        out = model(x_dict=noisy_x_dict, edge_index_dict=graph.edge_index_dict, edge_weights_dict=edge_weights_dict)
        # 4、损失函数
        loss = criterion(out[current_train_mask], graph['paper'].y[current_train_mask])
        loss.backward()
        # 5、优化器迭代
        optimizer.step()
        history['train_loss'].append(loss.item())
        
        # 6. 在验证集上评估模型性能，达到最佳时则停止训练（不使用增强特征）
        model.eval()
        with torch.no_grad():
            out = model(graph.x_dict, graph.edge_index_dict, cbal.get_current_edge_weights())
            val_loss = criterion(out[val_mask], graph['paper'].y[val_mask])
            val_pred = out[val_mask].argmax(dim=1)
            val_true = graph['paper'].y[val_mask]
            val_acc = (val_pred == val_true).float().mean().item()
            
            val_true_np = val_true.cpu().numpy()
            val_pred_np = val_pred.cpu().numpy()
            
            class_f1 = f1_score(val_true_np, val_pred_np, average=None, zero_division=0)  # 计算F1分数
            class_recall = recall_score(val_true_np, val_pred_np, average=None, zero_division=0) # 计算召回率
            class_precision = precision_score(val_true_np, val_pred_np, average=None, zero_division=0) # 精确率计算
            
            minority_class = 1 if len(class_f1) > 1 else 0 # type: ignore 获取少数类F1分数和召回率（假设类别1是少数类）
            minority_f1 = class_f1[minority_class] # type: ignore
            minority_recall = class_recall[minority_class] # type: ignore
            minority_precision = class_precision[minority_class] # type: ignore
            
            history['val_loss'].append(val_loss.item())  # 存储验证指标
            history['val_acc'].append(val_acc)
            history['val_f1_minority'].append(minority_f1)
            history['val_recall_minority'].append(minority_recall)
            history['val_precision_minority'].append(minority_precision)
            # 训练集评估（新增）
            out_train = model(graph.x_dict, graph.edge_index_dict, cbal.get_current_edge_weights())
            train_acc = (out_train[train_mask].argmax(dim=1) == graph['paper'].y[train_mask]).float().mean().item()

            # 更新最佳模型：
            weighted_score = 0.1 * (1 - val_loss.item()) + 0.2*minority_f1 + 0.2 * val_acc  + 0.1 * minority_precision + 0.3 * minority_recall 

            print(f"val_loss={val_loss}, val_acc={val_acc}, minority_recall={minority_recall}, minority_precision={minority_precision}")
            
            if weighted_score > best_score:
                k = min(0.5, k + 0.001)  # 缓慢增加探索
                print(f"k= {k}")
                best_score = weighted_score
                best_model_state = copy.deepcopy(model.state_dict())
                history['best_epoch'] = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        
        # 下面5、6、7三个方法是不是重合？——都是计算节点选择概率？？？——没有重合
        # 1、calculate_reward：评估动作效果，计算上一步选择节点的好坏，作为奖励函数 (Reward Function)
        # 2、update_node_probs：优化选择策略，根据奖励更新节点被选中的概率，策略更新 (Policy Update)
        # 3、adjust_edge_weights_based_on_selection：调整环境状态，根据已选节点重新加权图中的边，环境动态 (Environment Dynamics)

        # scheduler.step(val_loss)  # 根据验证损失调整学习率
        # 5. 计算奖励Reward——计算奖励并更新节点选择概率（强化学习反馈）：这个奖励值越高，意味着上一轮选择的节点对模型训练，特别是提升少数类性能越有效
        reward = cbal.calculate_reward(
            selected_indices, 
            model_performance=val_acc, 
            class_f1_scores=dict(enumerate(np.atleast_1d(class_f1).tolist())), 
            class_recall_scores=dict(enumerate(np.atleast_1d(class_recall))),  # 新增召回率 
            class_precision_scores=dict(enumerate(np.atleast_1d(class_precision))),  
            model=model,
            graph=graph,
            train_performance=train_acc,  # 新增训练性能
            current_epoch=epoch           # 当前轮次
        )
        cbal.current_reward = reward
        # 6、更新策略Policy Update——更新节点选择概率，正向反馈：如果奖励高，说明这些被选中的节点“质量好”，那么下一轮训练时，这些节点及其“相似”的节点被选中的概率就会相应提高。
        cbal.update_node_probs(
            selected_original_indices=selected_indices,
            reward=reward,
            model=model,
            graph=graph,
            current_epoch=epoch,
            penalty_factor=0.3,  # 降低惩罚系数
            exploration_decay=0.97,  # 适中的探索衰减
            uncertainty_weight=0.4   # 增加不确定性权重
        )

        # 7、调整环境—调整边权重——它根据当前已选节点的类别分布来调整图中边的权重
        cbal.adjust_edge_weights_based_on_selection(selected_indices)
        
        if hasattr(selected_indices, 'numel') and selected_indices.numel() > 0:
            cbal._previous_selected_features = graph['paper'].x[selected_indices].detach().clone()

        epoch_time = (datetime.now() - epoch_start_time).total_seconds()
        if epoch % log_freq == 0 or epoch == epochs - 1:
            print(f"\n===== 第 {epoch+1}/{epochs} 轮训练 [耗时: {epoch_time:.2f}s] =====")
            print(f"训练损失: {loss.item():.4f} | 验证损失: {val_loss.item():.4f} | 训练准确率: {train_acc:.4f} | 验证准确率: {val_acc:.4f} |少数类F1: {minority_f1:.4f} | 少数类召回率: {minority_recall:.4f} | 学习率：{optimizer.param_groups[0]['lr']:.6f}")
            print(f"早停计数器: {epochs_no_improve}/{patience}")
            print_probability_stats(epoch, 10)
        if epochs_no_improve >= patience:
            print(f"\n早停在第 {epoch+1} 轮: 加权分数连续 {patience} 轮未改善")
            break
    
    # 恢复最佳模型
    if best_model_state:
        model.load_state_dict(best_model_state)
        print(f"恢复第 {history['best_epoch']+1} 轮的最佳模型")
    
    # 最终测试评估
    edge_weights = cbal.get_current_edge_weights()
    # test_performance = evaluate(model, graph, cbal.get_current_edge_weights())
    
    return model, history, edge_weights

def evaluate_dynamic(model, graph, edge_weights=None, save_plot=True):
    """评估模型性能"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    graph = graph.to(device)
    
    model.eval()
    with torch.no_grad():
        out = model(graph.x_dict, graph.edge_index_dict, edge_weights)
        pred = out.argmax(dim=1)
    
    # 提取测试数据
    test_mask = graph['paper'].test_mask
    y_true = graph['paper'].y[test_mask].cpu().numpy()
    y_pred = pred[test_mask].cpu().numpy()
    
    # 计算评估指标
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print("\n评估结果:")
    print(f"准确率: {accuracy:.4f}")
    print(f"精确率: {precision:.4f}")
    print(f"召回率: {recall:.4f}")
    print(f"F1分数: {f1:.4f}")
    
    # 计算各类别性能
    class_names = ['Non-AI', 'AI']
    class_report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    # 绘制混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    if save_plot:
        plt.figure(figsize=(10, 8))
        
        # 混淆矩阵
        plt.subplot(2, 1, 1)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, 
                    yticklabels=class_names)
        plt.xlabel('predicted label')
        plt.ylabel('true label')
        plt.title('confusion matrix')
        
        # 类别性能对比
        plt.subplot(2, 1, 2)
        metrics = ['precision', 'recall', 'f1-score']

        # 提前打印查看分类报告结构
        print("分类报告结构:", class_report.keys()) # type: ignore
        if "classes" in class_report:
            print("包含的类别:", class_report["classes"].keys()) # type: ignore


        class_data = {}
        for name in class_names:
            if name in class_report["classes"]: # type: ignore
                class_data[name] = [class_report["classes"][name][metric] for metric in metrics] # type: ignore
            else:
                print(f"警告: 类别 '{name}' 未在分类报告中找到")
                class_data[name] = [0.0] * len(metrics)  # 使用默认值
        
        x = np.arange(len(metrics))
        width = 0.35
        
        fig, ax = plt.subplots()
        rects1 = ax.bar(x - width/2, class_data[class_names[0]], width, label=class_names[0])
        rects2 = ax.bar(x + width/2, class_data[class_names[1]], width, label=class_names[1])
        
        ax.set_ylabel('scores')
        ax.set_title('Performance comparison of various categories')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()
        
        plt.tight_layout()
        plt.savefig('evaluation_results.png')
        print("评估结果图表已保存为 evaluation_results.png")
    
    # 返回所有性能指标
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'classification_report': class_report
    }




