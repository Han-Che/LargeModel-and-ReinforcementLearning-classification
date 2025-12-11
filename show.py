import numpy as np
import matplotlib.pyplot as plt
import numpy as np
from regex import F
import torch



def classification_report(y_true, y_pred, target_names=None, output_dict=False):
    """生成分类报告"""
    from sklearn.metrics import precision_recall_fscore_support
    
    # 计算各类别的precision, recall, f1-score
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    # 计算宏平均和加权平均
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)
    
    weighted_precision = np.sum(precision * support) / np.sum(support) # type: ignore
    weighted_recall = np.sum(recall * support) / np.sum(support) # type: ignore
    weighted_f1 = np.sum(f1 * support) / np.sum(support) # type: ignore
    
    # 构建报告
    report = {
        "classes": {},
        "macro_avg": {
            "precision": macro_precision,
            "recall": macro_recall,
            "f1-score": macro_f1,
            "support": np.sum(support) # type: ignore
        },
        "weighted_avg": {
            "precision": weighted_precision,
            "recall": weighted_recall,
            "f1-score": weighted_f1,
            "support": np.sum(support) # type: ignore
        }
    }
    
    if target_names is None:
        target_names = [f"classes {i}" for i in range(len(precision))] # type: ignore
    
    for i, name in enumerate(target_names):
        report["classes"][name] = {
            "precision": precision[i], # type: ignore
            "recall": recall[i], # type: ignore
            "f1-score": f1[i], # type: ignore
            "support": support[i] # type: ignore
        }
    
    if not output_dict:
        # 格式化为文本报告
        max_name_len = max(len(name) for name in target_names)
        header = f"{'':<{max_name_len}}  {'precision':<10} {'recall':<10} {'f1-score':<10} {'support':<10}"
        lines = [header]
        
        for name in target_names:
            stats = report["classes"][name]
            line = f"{name:<{max_name_len}}  {stats['precision']:>10.4f} {stats['recall']:>10.4f} {stats['f1-score']:>10.4f} {stats['support']:>10}"
            lines.append(line)
        
        # 添加平均行
        lines.append(f"\n{'宏平均':<{max_name_len}}  {report['macro_avg']['precision']:>10.4f} {report['macro_avg']['recall']:>10.4f} {report['macro_avg']['f1-score']:>10.4f} {report['macro_avg']['support']:>10}")
        lines.append(f"{'加权平均':<{max_name_len}}  {report['weighted_avg']['precision']:>10.4f} {report['weighted_avg']['recall']:>10.4f} {report['weighted_avg']['f1-score']:>10.4f} {report['weighted_avg']['support']:>10}")
        
        return "\n".join(lines)
    
    return report

def plot_training_history(history, save_plot=True):
    """绘制训练历史图表"""
    if not history['train_loss']:
        print("No training history data available for plotting !")
        return
    
    plt.figure(figsize=(14, 10))
    
    # 绘制训练和验证损失
    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], label='train loss')
    plt.plot(history['val_loss'], label='varify loss')
    plt.xlabel('epoches')
    plt.ylabel('loss')
    plt.title('train and verify loss')
    plt.axvline(x=history['best_epoch'], color='r', linestyle='--', label=f'best epoch ({history["best_epoch"]+1})')
    plt.legend()
    
    # 绘制验证准确率
    plt.subplot(2, 2, 2)
    plt.plot(history['val_acc'], label='varify accuracy', color='green')
    plt.xlabel('epoches')
    plt.ylabel('accuracy')
    plt.title('varify accuracy')
    plt.axvline(x=history['best_epoch'], color='r', linestyle='--')
    plt.legend()
    
    # 绘制少数类F1分数
    plt.subplot(2, 2, 3)
    plt.plot(history['val_f1_minority'], label='miniority class F1', color='red')
    plt.xlabel('epoches')
    plt.ylabel('F1 scores')
    plt.title('miniority class F1 scores')
    plt.axvline(x=history['best_epoch'], color='r', linestyle='--')
    plt.legend()
    
    # 绘制学习曲线对比
    plt.subplot(2, 2, 4)
    epochs = range(1, len(history['train_loss']) + 1)
    plt.semilogy(epochs, history['train_loss'], 'b-', label='train loss')
    plt.semilogy(epochs, history['val_loss'], 'r-', label='varify loss')
    plt.title('learning curve (logarithmic coordinates)')
    plt.xlabel('epoches')
    plt.ylabel('loss (log)')
    plt.axvline(x=history['best_epoch']+1, color='g', linestyle='--', label=f'best epoch ({history["best_epoch"]+1})')
    plt.legend()
    
    if save_plot:
        plt.tight_layout()
        plt.savefig('training_history.png')
        print("训练历史图表已保存为 training_history.png")


def plot_class_distribution(train_labels, test_labels):
    """可视化训练集和测试集的类别分布"""
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    
    # 训练集分布
    train_counts = [np.sum(train_labels == 0), np.sum(train_labels == 1)]
    ax[0].pie(train_counts, labels=['Non-AI', 'AI'], autopct='%1.1f%%', colors=['#66b3ff','#ff9999'])
    ax[0].set_title('train classes show')
    
    # 测试集分布
    test_counts = [np.sum(test_labels == 0), np.sum(test_labels == 1)]
    ax[1].pie(test_counts, labels=['Non-AI', 'AI'], autopct='%1.1f%%', colors=['#66b3ff','#ff9999'])
    ax[1].set_title('test classes show')
    
    plt.tight_layout()
    plt.savefig('class_distribution.png')
    print("train、test have stored class_distribution.png")

def print_probability_stats(self, epoch, top_k=10):
    """打印概率分布统计信息（用于调试）"""
    if epoch % 20 == 0:  # 每20轮打印一次
        print(f"\n=== 第{epoch}轮概率分布统计 ===")
        
        # 最高概率的节点
        top_probs, top_indices = torch.topk(self.node_probs, min(top_k, len(self.node_probs)))
        print(f"Top-{top_k}节点概率: {top_probs.cpu().numpy()}")
        
        # 选择历史统计
        if hasattr(self, 'selection_history'):
            avg_selections = torch.mean(self.selection_history.float())
            max_selections = torch.max(self.selection_history)
            print(f"平均选择次数: {avg_selections:.2f}, 最大选择次数: {max_selections}")
        
        # 概率分布熵（衡量探索程度）
        prob_entropy = -torch.sum(self.node_probs * torch.log(self.node_probs + 1e-10))
        print(f"概率分布熵: {prob_entropy:.4f} (越高表示探索性越强)")

# class FocalLoss(torch.nn.Module):
#     def __init__(self, alpha=1, gamma=2, class_weights=None, reduction='mean'):
#         super(FocalLoss, self).__init__()
#         self.alpha = alpha  # 平衡类别权重
#         self.gamma = gamma  # 聚焦难分样本
#         self.class_weights = class_weights  # 可选：额外类别权重
#         self.reduction = reduction

#     def forward(self, inputs, targets):
#         # inputs: (batch_size, num_classes), targets: (batch_size,)
#         ce_loss = F.cross_entropy(inputs, targets, weight=self.class_weights, reduction='none')
#         pt = torch.exp(-ce_loss)  # 预测正确的概率
#         focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

#         if self.reduction == 'mean':
#             return focal_loss.mean()
#         elif self.reduction == 'sum':
#             return focal_loss.sum()
#         else:
#             return focal_loss