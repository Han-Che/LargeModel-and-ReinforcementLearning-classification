import numpy as np
import torch
from show import classification_report, plot_training_history, plot_class_distribution
import numpy as np
import random
from train_evaluate_gdal_dynamic import train_dynamic, evaluate_dynamic
from llm_augmenter import LLMFeatureAugmenter


def main():
    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    set_seed(42)  # 固定随机种子，让每次训练效果相同
    # 1. 加载数据
    from data_loader import DBLPDataReader
    loader = DBLPDataReader()
    nodes, edges = loader.load_data()
    print(f"--------加载数据完成--------")

    # 2. 创建异构图
    # ——更改成用Bert等模型对文本特征进行嵌入
    from hetero_graph import DBLPHeteroGraph
    hetero_graph = DBLPHeteroGraph(nodes, edges)
    graph = hetero_graph.get_graph()
    print(f"--------异构图创建完成--------")
    # hetero_graph.validate_embeddings()

    # 添加统计代码
    print("\n===== 数据集分布统计 =====")
    # 获取所有paper节点的标签
    all_labels = graph['paper'].y.cpu().numpy()
    train_mask = graph['paper'].train_mask.cpu().numpy()
    test_mask = graph['paper'].test_mask.cpu().numpy()

    # 整体统计
    total_ai = np.sum(all_labels == 1)
    total_non_ai = np.sum(all_labels == 0)
    print(f"总论文数: {len(all_labels)}")
    print(f"AI论文总数: {total_ai} ({total_ai/len(all_labels)*100:.2f}%)")
    print(f"非AI论文总数: {total_non_ai} ({total_non_ai/len(all_labels)*100:.2f}%)")
    # 训练集统计
    train_labels = all_labels[train_mask]
    train_ai = np.sum(train_labels == 1)
    train_non_ai = np.sum(train_labels == 0)
    print(f"\n训练集论文数: {len(train_labels)}")
    print(f"训练集AI论文数: {train_ai} ({train_ai/len(train_labels)*100:.2f}%)")
    print(f"训练集非AI论文数: {train_non_ai} ({train_non_ai/len(train_labels)*100:.2f}%)")
    # 测试集统计
    test_labels = all_labels[test_mask]
    test_ai = np.sum(test_labels == 1)
    test_non_ai = np.sum(test_labels == 0)
    print(f"\n测试集论文数: {len(test_labels)}")
    print(f"测试集AI论文数: {test_ai} ({test_ai/len(test_labels)*100:.2f}%)")
    print(f"测试集非AI论文数: {test_non_ai} ({test_non_ai/len(test_labels)*100:.2f}%)")
    # 展示训练集、测试集类别数量分布图
    plot_class_distribution(train_labels, test_labels)
    
    # 3. LLM特征增强
    print(f"================LLM特征增强===================")
    # 目标：让训练集中的少数类数量达到多数类的一半
    train_minority_count = train_ai
    train_majority_count = train_non_ai
    num_new_nodes = int((train_majority_count * 0.1) - train_minority_count)
    if num_new_nodes > 0:
        augmenter = LLMFeatureAugmenter(connection_threshold=0.85) # 可以调整阈值
        # 注意：augment_graph方法在您的文件中可能叫augment_paper_features，请根据实际情况修改
        # 同时，需要传入包含论文信息的DataFrame，即 nodes['papers']
        graph = augmenter.augment_graph(graph, nodes['papers'], num_new_nodes)
        print(f"增强后，图包含 {graph['paper'].num_nodes} 个paper节点。") # type: ignore
    else:
        print("训练集已相对平衡，跳过LLM增强。")



    print(f"================GraphCBAl===================")
# GraphCBAl待做提升：如何引用赏罚机制，动态选择节点并调整权重；————1、需要集成到训练过程中，不是像静态调整可单独；（OK ）
                                                #  2、需要在加载数据时，训练集分离一部分作为验证集；  （OK） 
        # 强化学习动态选择节点思路：使用当前的节点选择概率来选择一部分节点（用于本次训练）
                                # 使用选择的节点训练模型（一个轮次）
                                # 评估模型在验证集上的性能（特别是少数类的F1分数）
                                # 根据验证性能计算奖励，并更新节点选择概率
                                # 根据选择的节点调整边权重（用于下一次训练）   
    # 初始化图神经网络模型
    from gnn_model import HeteroGNN
    # 定义模型参数
    hidden_channels = 64
    out_channels = 2  # 二分类任务
    
    # 初始化模型
    model = HeteroGNN(
        graph=graph,
        hidden_channels=hidden_channels,
        out_channels=out_channels
    )
    print("图神经网络模型初始化完成")
    
    # 5. 使用动态GraphCBAL训练模型（含数据增强和早停）
    # ————修改：每一轮应该是从未标注中选择一些节点——》传给标注函数进行获取真实标签——》将选择节点加入标注集——》进行新一轮训练（直到收敛或者标注数量预算耗尽）
    print("\n开始动态训练...")
    trained_model, history, edge_weights = train_dynamic(
        model, 
        graph, 
        epochs=1000, 
        lr=0.001,
        patience=100,  # 连续验证损失不改善则停止
        noise_level=0.0002,  # 特征噪声水平
        log_freq=10  # 每10轮打印一次日志
    )
    
    # 6. 绘制训练历史
    plot_training_history(history)
    
    # 7. 最终测试评估
    print("\n最终测试评估:")
    evaluate_dynamic(trained_model, graph, edge_weights)
    
    # 8. 保存模型
    model_path = "best_model.pth"
    torch.save({
        'model_state_dict': trained_model.state_dict(),
        'history': history,
        # 'test_performance': test_performance
    }, model_path)
    print(f"模型已保存至 {model_path}")

if __name__ == "__main__":
    main()