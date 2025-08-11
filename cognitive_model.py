import numpy as np
import os
import json
import pandas as pd
import networkx as nx
from hmmlearn import hmm
from skimage.measure import regionprops
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle, Patch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import matplotlib.gridspec as gridspec
from scipy.stats import entropy

class CognitiveAnalyzer:
    """认知分析器，实现HMM和PageRank等认知模型"""
    
    def __init__(self):
        """初始化认知分析器"""
        # 配置中文字体
        plt.rcParams["font.family"] = ["SimHei", "Arial"]
        plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号
        
        # 模型参数
        self.transition_matrix = None
        self.hmm_model = None
        self.graph = None
        self.pagerank = None
        
        # 结果存储
        self.s_i = None  # 主要认知顺序
        self.p_i = None  # 注视概率
        self.r_i = None  # 认知优先级（PageRank结果）
        
        # 中间过程数据
        self.hmm_training_data = None
        self.pagerank_iterations = None

    # 修正：将convert_uint8改为静态方法
    @staticmethod
    def convert_uint8(obj):
        """递归将所有uint8类型转换为普通整数，特别处理字典键"""
        # 处理字典 - 重点确保键不是uint8类型
        if isinstance(obj, dict):
            # 先转换键，再转换值
            converted_dict = {}
            for k, v in obj.items():
                # 确保键是JSON支持的类型
                if isinstance(k, np.uint8):
                    converted_key = int(k)
                elif not isinstance(k, (str, int, float, bool, type(None))):
                    # 对于其他不支持的键类型，转换为字符串
                    converted_key = str(k)
                else:
                    converted_key = k
                # 递归转换值
                converted_dict[converted_key] = CognitiveAnalyzer.convert_uint8(v)
            return converted_dict
        # 处理列表
        elif isinstance(obj, list):
            return [CognitiveAnalyzer.convert_uint8(v) for v in obj]
        # 处理NumPy数组
        elif isinstance(obj, np.ndarray):
            return CognitiveAnalyzer.convert_uint8(obj.tolist())
        # 处理uint8标量
        elif isinstance(obj, np.uint8):
            return int(obj)
        # 其他类型直接返回
        else:
            return obj
        
    def train_hmm(self, aoi_result, eye_data, n_components=None, visualize=True, save_dir=None):
        """
        训练HMM模型并获取主要认知顺序S_i
        
        参数:
            aoi_result: AOI区域矩阵
            eye_data: 眼动数据
            n_components: HMM组件数量，None则自动确定
            visualize: 是否可视化结果
            save_dir: 可视化结果保存目录
        
        返回:
            s_i: 主要认知顺序字典
        """
        # 映射眼动数据到AOI序列
        img_h, img_w = aoi_result.shape
        aoi_sequence = []
        
        for point in eye_data:
            x, y = int(point['gaze_x']), int(point['gaze_y'])
            if 0 <= y < img_h and 0 <= x < img_w:
                aoi_id = aoi_result[y, x]
                if aoi_id != 0:
                    # 确保AOI ID从一开始就是整数类型
                    aoi_sequence.append(int(aoi_id))  # 这里添加转换
        
        if len(aoi_sequence) < 2:
            raise ValueError("眼动数据不足，无法训练HMM模型")

        # 可视化1：AOI转移序列时间线
        if visualize and save_dir:
            plt.figure(figsize=(12, 6))
            plt.plot(range(len(aoi_sequence)), aoi_sequence, 'o-', markersize=4, linewidth=1, color='darkblue')
            plt.title('AOI注视序列时间线（按时间顺序）')
            plt.xlabel('时间步')
            plt.ylabel('AOI编号')
            plt.grid(alpha=0.3)
            plt.tight_layout()
            
            save_path = os.path.join(save_dir, 'aoi_sequence_timeline.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        # 编码AOI序列用于HMM
        unique_aois = list(np.unique(aoi_sequence))
        # 确保唯一AOI ID是整数类型
        unique_aois = [int(aoi) for aoi in unique_aois]
        num_unique = len(unique_aois)
        aoi_to_idx = {aoi: i for i, aoi in enumerate(unique_aois)}
        encoded_sequence = np.array([aoi_to_idx[aoi] for aoi in aoi_sequence]).reshape(-1, 1)

        # 确定HMM组件数量
        if n_components is None:
            n_components = min(5, num_unique)  # 最多5个组件
        
        # 初始化HMM模型
        self.hmm_model = hmm.CategoricalHMM(
            n_components=n_components, 
            random_state=42, 
            tol=1e-6,
            init_params=''  # 不自动初始化任何参数，消除警告
        )
        
        # 记录训练过程的变量
        transition_matrices = []
        start_probs = []
        emission_probs = []
        log_likelihoods = []
        
        # 手动迭代训练，以记录中间过程
        max_iter = 100
        prev_log_prob = -np.inf
        
        for i in range(max_iter):
            try:
                # 每次迭代一步
                self.hmm_model.fit(encoded_sequence)
                
                # 记录当前状态
                transition_matrices.append(self.hmm_model.transmat_.copy())
                start_probs.append(self.hmm_model.startprob_.copy())
                emission_probs.append(self.hmm_model.emissionprob_.copy())
                
                # 计算当前似然值
                current_log_prob = self.hmm_model.score(encoded_sequence)
                log_likelihoods.append(current_log_prob)
                
                # 检查收敛
                if abs(current_log_prob - prev_log_prob) < self.hmm_model.tol:
                    break
                    
                prev_log_prob = current_log_prob
            except Exception as e:
                print(f"HMM训练迭代{i+1}出错: {e}")
                break
        
        # 保存HMM训练过程数据
        self.hmm_training_data = {
            "transition_matrices": transition_matrices,
            "start_probs": start_probs,
            "emission_probs": emission_probs,
            "log_likelihoods": log_likelihoods,
            "aoi_list": unique_aois,
            "aoi_to_idx": aoi_to_idx
        }
        
        # 可视化HMM训练过程
        if visualize and save_dir and self.hmm_training_data:
            self.visualize_hmm_training(save_dir)
        
        # 获取转移矩阵并归一化
        self.transition_matrix = self.hmm_model.transmat_
        self.transition_matrix = self.transition_matrix / self.transition_matrix.sum(axis=1, keepdims=True)

        # 可视化2：HMM状态转移概率矩阵热图
        if visualize and save_dir:
            plt.figure(figsize=(10, 8))
            transmat = self.transition_matrix
            im = plt.imshow(transmat, cmap='YlOrRd', interpolation='nearest')
            plt.colorbar(im, label='转移概率')
            plt.title('HMM状态转移概率矩阵')
            plt.xlabel('下一个状态')
            plt.ylabel('当前状态')
            plt.xticks(range(n_components), [f'状态{i}' for i in range(n_components)], rotation=45)
            plt.yticks(range(n_components), [f'状态{i}' for i in range(n_components)])
            
            # 标注概率值
            for i in range(n_components):
                for j in range(n_components):
                    plt.text(j, i, f'{transmat[i, j]:.2f}', ha='center', va='center', color='black')
            
            plt.tight_layout()
            save_path = os.path.join(save_dir, 'hmm_transition_matrix.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        # 确定主要认知顺序S_i
        self.s_i = {}
        transmat = self.transition_matrix  # 获取转移矩阵
        
        for aoi in unique_aois:
            current_idx = aoi_to_idx[aoi]
            max_prob = -1
            next_aoi = "NULL"
            
            for next_idx, prob in enumerate(transmat[current_idx]):
                if prob > max_prob and next_idx != current_idx:
                    max_prob = prob
                    next_aoi = unique_aois[next_idx] if next_idx < len(unique_aois) else "NULL"
            
            self.s_i[aoi] = {
                "next_aoi": next_aoi,
                "probability": float(max_prob)
            }

        # 可视化3：主要认知顺序（转移路径图）
        if visualize and self.s_i and save_dir:
            plt.figure(figsize=(10, 8))
            # 绘制节点（水平排列）
            node_pos = {aoi: (i*2, 0) for i, aoi in enumerate(unique_aois)}
            
            for aoi, (x, y) in node_pos.items():
                plt.scatter(x, y, s=600, c='lightblue', edgecolors='black', zorder=3)
                plt.text(x, y, f'AOI {aoi}', ha='center', va='center', fontsize=12)
            
            # 绘制转移箭头
            for aoi, transition in self.s_i.items():
                next_aoi = transition["next_aoi"]
                prob = transition["probability"]
                
                if next_aoi != "NULL" and next_aoi in node_pos:
                    x1, y1 = node_pos[aoi]
                    x2, y2 = node_pos[next_aoi]
                    plt.arrow(
                        x1, y1, x2 - x1, y2 - y1,
                        head_width=0.2, head_length=0.15, 
                        fc='red', ec='red', zorder=2, linewidth=2
                    )
                    # 标注概率
                    mid_x = (x1 + x2) / 2
                    mid_y = (y1 + y2) / 2 + 0.3
                    plt.text(mid_x, mid_y, f'{prob:.2f}', ha='center', color='darkred', fontweight='bold')
            
            plt.title('主要认知顺序（S_i）及转移概率')
            plt.ylim(-1, 1)
            plt.xticks([])
            plt.yticks([])
            
            save_path = os.path.join(save_dir, 'cognitive_transition_paths.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        # 保存S_i为JSON文件
        if save_dir:
            s_i_path = os.path.join(save_dir, "cognitive_sequence_s_i.json")
            # 转换所有uint8类型，特别是字典键
            s_i_converted = CognitiveAnalyzer.convert_uint8(self.s_i)
            with open(s_i_path, 'w', encoding='utf-8') as f:
                json.dump(s_i_converted, f, ensure_ascii=False, indent=2)

        return self.s_i
    
    def visualize_hmm_training(self, output_dir):
        """可视化HMM训练的中间过程"""
        # 创建HMM过程子文件夹
        hmm_dir = os.path.join(output_dir, "HMM训练过程")
        os.makedirs(hmm_dir, exist_ok=True)
        
        transition_matrices = self.hmm_training_data["transition_matrices"]
        start_probs = self.hmm_training_data["start_probs"]
        emission_probs = self.hmm_training_data.get("emission_probs", [])
        log_likelihoods = self.hmm_training_data["log_likelihoods"]
        aoi_list = self.hmm_training_data["aoi_list"]
        num_aois = len(aoi_list)
        n_components = transition_matrices[0].shape[0] if transition_matrices else 0
        
        if not transition_matrices:
            print("没有HMM训练过程数据可可视化")
            return
        
        # 设置科研风格的图表参数
        plt.style.use('default')
        plt.rcParams.update({
            "font.family": ["SimHei", "Arial"],
            "font.size": 8,
            "axes.labelsize": 10,
            "axes.titlesize": 12,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelpad": 6,
            "axes.titlepad": 8
        })
        
        # 1. 可视化似然值随迭代的变化
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(range(1, len(log_likelihoods)+1), log_likelihoods, 'k-', linewidth=1.5, 
                marker='o', markersize=4, markeredgewidth=0.5, markerfacecolor='white')
        
        ax.set_title("训练过程中的对数似然值", pad=10)
        ax.set_xlabel("迭代次数")
        ax.set_ylabel("对数似然值")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, linestyle='--', alpha=0.5, linewidth=0.5)
        
        plt.tight_layout()
        plt.savefig(os.path.join(hmm_dir, "log_likelihood.pdf"), dpi=600, bbox_inches='tight')
        plt.savefig(os.path.join(hmm_dir, "log_likelihood.png"), dpi=600, bbox_inches='tight')
        plt.close()
        
        # 2. 可视化初始概率分布随迭代的变化
        fig, ax = plt.subplots(figsize=(7, 5))
        markers = ['o', 's', '^', 'D', '*', 'P', 'X', 'd']
        
        for i in range(n_components):
            probs = [sp[i] for sp in start_probs]
            marker = markers[i % len(markers)]
            ax.plot(range(1, len(probs)+1), probs, label=f"状态{i}", 
                    linewidth=1.5, marker=marker, markersize=4, markevery=max(1, len(probs)//10),
                    markeredgewidth=0.5, markerfacecolor='white')
        
        ax.set_title("初始概率分布变化", pad=10)
        ax.set_xlabel("迭代次数")
        ax.set_ylabel("概率")
        ax.set_ylim(-0.05, 1.05)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, linestyle='--', alpha=0.5, linewidth=0.5)
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
        
        plt.tight_layout()
        plt.savefig(os.path.join(hmm_dir, "initial_probabilities.pdf"), dpi=600, bbox_inches='tight')
        plt.savefig(os.path.join(hmm_dir, "initial_probabilities.png"), dpi=600, bbox_inches='tight')
        plt.close()
        
        # 3. 选择关键迭代步骤的转移矩阵进行可视化
        steps_to_plot = [0]
        if len(transition_matrices) > 5:
            steps_to_plot.extend([len(transition_matrices)//4, len(transition_matrices)//2, 
                                 3*len(transition_matrices)//4])
        steps_to_plot.append(len(transition_matrices)-1)
        steps_to_plot = list(sorted(set(steps_to_plot)))
        
        for step in steps_to_plot:
            fig, ax = plt.subplots(figsize=(7, 6))
            mat = transition_matrices[step]
            
            # 绘制热图
            im = ax.imshow(mat, cmap='viridis', vmin=0, vmax=1, aspect='equal')
            
            # 设置标题
            ax.set_title(f"转移矩阵（迭代 {step+1}）", pad=10)
            
            # 坐标轴设置
            ax.set_xticks(range(n_components))
            ax.set_xticklabels([f'状态{i}' for i in range(n_components)], rotation=45, ha='right', rotation_mode='anchor')
            ax.set_yticks(range(n_components))
            ax.set_yticklabels([f'状态{i}' for i in range(n_components)])
            
            # 添加清晰的网格线
            ax.set_xticks(np.arange(-0.5, n_components, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, n_components, 1), minor=True)
            ax.grid(which='minor', color='white', linestyle='-', linewidth=1.5)
            
            # 添加数值标签
            for i in range(n_components):
                for j in range(n_components):
                    text_color = 'white' if mat[i, j] > 0.5 else 'black'
                    plt.text(j, i, f"{mat[i, j]:.2f}", 
                            ha='center', va='center', 
                            color=text_color, 
                            fontsize=7)
            
            # 颜色条设置
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label('转移概率', rotation=270, labelpad=12)
            
            plt.tight_layout()
            plt.savefig(os.path.join(hmm_dir, f"transition_matrix_iter{step+1}.pdf"), 
                       dpi=600, bbox_inches='tight')
            plt.savefig(os.path.join(hmm_dir, f"transition_matrix_iter{step+1}.png"), 
                       dpi=600, bbox_inches='tight')
            plt.close()
    
    def build_cognitive_graph(self, aoi_result, p_i=None, s_i=None):
        """
        构建认知有向图
        
        参数:
            aoi_result: AOI区域矩阵
            p_i: 注视概率字典，如不提供则使用内部存储的结果
            s_i: 主要认知顺序字典，如不提供则使用内部存储的结果
        
        返回:
            G: 构建的有向图
        """
        if p_i is not None:
            self.p_i = p_i
        if s_i is not None:
            self.s_i = s_i
            
        if self.p_i is None or self.s_i is None:
            raise ValueError("请先计算注视概率P_i和主要认知顺序S_i")
        
        # 获取AOI区域属性
        regions = regionprops(aoi_result)
        aoi_labels = [r.label for r in regions if r.label != 0]
        
        # 创建有向图
        G = nx.DiGraph()
        
        # 添加节点，包含属性信息
        for aoi_id in aoi_labels:
            if aoi_id in self.p_i:
                G.add_node(
                    aoi_id, 
                    p_i=self.p_i[aoi_id],
                    # 查找区域质心
                    centroid=[r.centroid for r in regions if r.label == aoi_id][0]
                )
        
        # 添加边，表示认知顺序转移，并包含转移概率
        for aoi_id, transition in self.s_i.items():
            next_aoi = transition["next_aoi"]
            prob = transition["probability"]
            
            if next_aoi != "NULL" and next_aoi in G.nodes():
                G.add_edge(aoi_id, next_aoi, weight=prob)
        
        # 检查并修复孤立节点
        isolates = list(nx.isolates(G))
        if len(isolates) > 0:
            for node in isolates:
                possible_targets = [n for n in G.nodes() if n != node]
                if possible_targets:
                    target = possible_targets[0]  # 连接到第一个可能的目标
                    G.add_edge(node, target, weight=0.1)  # 分配一个小概率
        
        self.graph = G
        return G
    
    def calculate_pagerank(self, max_iter=50, tol=1e-6, visualize=True, save_dir=None):
        """
        计算PageRank认知优先级
        
        参数:
            max_iter: 最大迭代次数
            tol: 收敛阈值
            visualize: 是否可视化结果
            save_dir: 可视化结果保存目录
        
        返回:
            pagerank: PageRank值字典
        """
        if self.graph is None:
            raise ValueError("请先构建认知有向图")
        
        # 自定义实现PageRank算法，记录中间迭代过程
        n = self.graph.number_of_nodes()
        nodes = list(self.graph.nodes())
        alpha = 0.85  # 阻尼因子
        
        # 计算出度
        out_degree = dict(self.graph.out_degree())
        
        # 初始化PageRank值
        pr = {node: 1.0 / n for node in nodes}
        iterations = [pr.copy()]  # 记录迭代过程
        
        # 迭代计算PageRank
        for _ in range(max_iter):
            new_pr = {}
            for node in nodes:
                # 阻尼项
                new_pr[node] = (1 - alpha) / n
                
                # 累加来自入边的贡献
                for predecessor in self.graph.predecessors(node):
                    if out_degree[predecessor] > 0:
                        edge_weight = self.graph[predecessor][node]['weight'] if 'weight' in self.graph[predecessor][node] else 1.0
                        new_pr[node] += alpha * pr[predecessor] * edge_weight / out_degree[predecessor]
            
            # 检查收敛性
            max_diff = max(abs(new_pr[node] - pr[node]) for node in nodes)
            pr = new_pr.copy()
            iterations.append(pr.copy())
            
            if max_diff < tol:
                break
        
        # 归一化结果
        total = sum(pr.values())
        if total == 0:
            self.pagerank = {k: 1.0 / n for k in pr.keys()}
        else:
            self.pagerank = {k: round(v / total, 4) for k, v in pr.items()}
        
        self.r_i = self.pagerank
        self.pagerank_iterations = iterations
        
        # 可视化PageRank迭代过程
        if visualize and save_dir:
            self.visualize_pagerank_iterations(save_dir)
        
        return self.pagerank
    
    def visualize_pagerank_iterations(self, output_dir):
        """可视化PageRank算法的迭代过程"""
        # 创建迭代过程子文件夹
        iter_dir = os.path.join(output_dir, "PageRank迭代过程")
        os.makedirs(iter_dir, exist_ok=True)
        
        if self.pagerank_iterations is None:
            print("没有PageRank迭代过程数据可可视化")
            return
        
        # 1. 创建每个节点的PageRank值随迭代变化的折线图
        plt.figure(figsize=(12, 8))
        nodes = list(self.pagerank_iterations[0].keys())
        
        for node in nodes:
            values = [it[node] for it in self.pagerank_iterations]
            plt.plot(range(len(self.pagerank_iterations)), values, label=f'AOI {node}', linewidth=2)
        
        plt.title("各节点PageRank值随迭代的变化", fontsize=14)
        plt.xlabel("迭代次数", fontsize=12)
        plt.ylabel("PageRank值", fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(iter_dir, "PageRank值迭代变化折线图.png"), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. 创建热图展示迭代过程
        node_list = list(self.pagerank_iterations[0].keys())
        data = []
        for it in self.pagerank_iterations:
            row = [it[node] for node in node_list]
            data.append(row)
        
        plt.figure(figsize=(12, 8))
        im = plt.imshow(data, aspect='auto', cmap='viridis', interpolation='nearest')
        
        plt.title("PageRank值迭代过程热图", fontsize=14)
        plt.xlabel("节点", fontsize=12)
        plt.ylabel("迭代次数", fontsize=12)
        plt.xticks(range(len(node_list)), [f'AOI {n}' for n in node_list], rotation=45, ha='right')
        plt.colorbar(im, label='PageRank值')
        plt.tight_layout()
        plt.savefig(os.path.join(iter_dir, "PageRank迭代过程热图.png"), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. 保存迭代数值结果
        iter_data = []
        for i, it in enumerate(self.pagerank_iterations):
            for node, value in it.items():
                iter_data.append({
                    "迭代次数": i,
                    "节点ID": node,
                    "PageRank值": value
                })
        
        iter_df = pd.DataFrame(iter_data)
        iter_df.to_csv(os.path.join(iter_dir, "PageRank迭代数值结果.csv"), index=False, encoding='utf-8-sig')
    
    def save_cognitive_features(self, result_dir):
        """
        保存所有认知特征结果
        
        参数:
            result_dir: 结果保存目录
        
        返回:
            保存的综合结果DataFrame
        """
        os.makedirs(result_dir, exist_ok=True)
        
        # 保存综合结果到CSV
        results = []
        for aoi_id in self.p_i.keys():
            transition = self.s_i.get(aoi_id, {"next_aoi": "NULL", "probability": 0})
            results.append({
                "AOI_ID": aoi_id,
                "注视概率(P_i)": round(self.p_i[aoi_id], 4),
                "主要认知顺序(S_i)": transition["next_aoi"],
                "转移概率": round(transition["probability"], 4),
                "认知优先级(R_i)": round(self.r_i.get(aoi_id, 0), 4)
            })
        
        df = pd.DataFrame(results)
        csv_path = os.path.join(result_dir, "cognitive_features.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8")
        
        # 保存转移矩阵
        if self.transition_matrix is not None and hasattr(self, 'hmm_training_data'):
            aoi_list = self.hmm_training_data["aoi_list"]
            transition_df = pd.DataFrame(self.transition_matrix, 
                                        index=[f'状态{i}' for i in range(self.transition_matrix.shape[0])],
                                        columns=[f'状态{i}' for i in range(self.transition_matrix.shape[1])])
            transition_df.to_csv(os.path.join(result_dir, "HMM转移概率矩阵.csv"), index=True, encoding='utf-8-sig')
        
        # 保存PageRank结果
        if self.r_i is not None:
            pr_df = pd.DataFrame(list(self.r_i.items()), columns=["AOI_ID", "认知优先级(R_i)"])
            pr_df = pr_df.sort_values(by="认知优先级(R_i)", ascending=False)
            pr_df.to_csv(os.path.join(result_dir, "PageRank认知优先级结果.csv"), index=False, encoding='utf-8-sig')
        
        return df
