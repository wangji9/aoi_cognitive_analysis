import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from skimage.measure import regionprops, find_contours
from matplotlib.patches import Rectangle, Patch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
from mpl_toolkits.axes_grid1 import make_axes_locatable  # 新增的导入
import matplotlib.patches as mpatches  # 确认这行存在

class Visualizer:
    """可视化工具类，提供各种科研风格的可视化功能"""
    
    def __init__(self):
        """初始化可视化工具"""
        # 配置中文字体和科研风格
        plt.rcParams["font.family"] = ["SimHei", "Arial"]
        plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号
        plt.rcParams.update({
            "font.size": 10,
            "axes.labelsize": 12,
            "axes.titlesize": 14,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.linewidth": 1.0,
            "lines.linewidth": 2.0,
            "figure.figsize": (10, 8),
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42
        })
        
        # 存储图像和结果
        self.original_image = None
        self.aoi_result = None
        self.eye_data = None
        self.graph = None
    
    def set_data(self, original_image=None, aoi_result=None, eye_data=None, graph=None):
        """
        设置可视化所需数据
        
        参数:
            original_image: 原始图像
            aoi_result: AOI区域矩阵
            eye_data: 眼动数据
            graph: 认知有向图
        """
        if original_image is not None:
            self.original_image = original_image
        if aoi_result is not None:
            self.aoi_result = aoi_result
        if eye_data is not None:
            self.eye_data = eye_data
        if graph is not None:
            self.graph = graph
    
    def plot_all_masks(self, mask_visualization, result_dir):
        """
        绘制所有mask的可视化图像
        
        参数:
            mask_visualization: 所有mask的可视化图像
            result_dir: 结果保存目录
        """
        os.makedirs(result_dir, exist_ok=True)
        
        plt.figure(figsize=(8, 8))
        plt.imshow(cv2.cvtColor(mask_visualization, cv2.COLOR_BGR2RGB))
        plt.title('所有Mask叠加显示')
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(result_dir, "all_masks_visualization.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_largest_mask(self, largest_mask, result_dir):
        """
        绘制最大mask的可视化图像
        
        参数:
            largest_mask: 最大的mask
            result_dir: 结果保存目录
        """
        if self.original_image is None:
            raise ValueError("未设置原始图像")
            
        os.makedirs(result_dir, exist_ok=True)
        
        largest_mask_vis = self.original_image.copy()
        mask_array = largest_mask['segmentation'] > 0
        roi = largest_mask_vis[mask_array]
        color_array = np.full_like(roi, [0, 255, 0], dtype=np.uint8)  # 绿色
        blended_roi = cv2.addWeighted(roi, 0.5, color_array, 0.5, 0)
        largest_mask_vis[mask_array] = blended_roi
        
        plt.figure(figsize=(8, 8))
        plt.imshow(cv2.cvtColor(largest_mask_vis, cv2.COLOR_BGR2RGB))
        plt.title('最大Mask区域（绿色）')
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(result_dir, "largest_mask_visualization.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_final_aoi(self, aoi_result, result_dir, colors=None):
        """
        绘制最终AOI分割结果
        
        参数:
            aoi_result: AOI区域矩阵
            result_dir: 结果保存目录
            colors: 自定义颜色数组
        
        返回:
            保存的图像路径
        """
        os.makedirs(result_dir, exist_ok=True)
        
        if aoi_result is not None:
            self.aoi_result = aoi_result
            
        if self.aoi_result is None:
            raise ValueError("未设置AOI结果")
            
        # 生成颜色
        num_regions = np.max(self.aoi_result)
        if colors is None:
            palette = sns.color_palette('tab20', num_regions+1)
            colors = np.array([np.array([int(c[0]*255), int(c[1]*255), int(c[2]*255)]) for c in palette], dtype=np.uint8)
            colors[0] = [0, 0, 0]  # 背景色
        
        colored_aoi = colors[self.aoi_result]
        plt.figure(figsize=(12, 10))
        plt.imshow(colored_aoi)
        
        regions = regionprops(self.aoi_result)
        unique_labels = sorted([region.label for region in regions if region.label != 0])
        label_map = {old: new+1 for new, old in enumerate(unique_labels)}
        min_vis_area = 10.0
        legend_patches = []
        
        for region in regions:
            if region.label == 0 or region.area < min_vis_area:
                continue
                
            show_id = label_map[region.label]
            mask = (self.aoi_result == region.label).astype(np.float32)
            mask_smooth = gaussian_filter(mask, sigma=1)
            contours = find_contours(mask_smooth, 0.5)
            
            # 使用与区域完全相同的颜色
            rgb = tuple(colors[show_id]/255)
            for contour in contours:
                plt.fill(contour[:, 1], contour[:, 0], color=rgb, alpha=0.5)
                plt.plot(contour[:, 1], contour[:, 0], color='black', linewidth=2)
            
            y, x = region.centroid
            plt.text(x, y, f"AOI {show_id}", fontsize=10, ha='center', color='black', weight='bold')
            
            # 图例使用与区域完全相同的颜色
            legend_patches.append(Rectangle((0,0),1,1,fc=rgb, label=f'AOI {show_id}'))
        
        plt.title('最终AOI分割结果')
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        plt.legend(handles=legend_patches, bbox_to_anchor=(1.05, 1), loc='upper left', title='AOI区域')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(result_dir, "final_aoi_result.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_aoi_overlay(self, aoi_result, result_dir, colors=None):
        """
        绘制AOI与原图叠加显示
        
        参数:
            aoi_result: AOI区域矩阵
            result_dir: 结果保存目录
            colors: 自定义颜色数组
        
        返回:
            保存的图像路径
        """
        if self.original_image is None:
            raise ValueError("未设置原始图像")
            
        if aoi_result is not None:
            self.aoi_result = aoi_result
            
        if self.aoi_result is None:
            raise ValueError("未设置AOI结果")
            
        os.makedirs(result_dir, exist_ok=True)
        
        # 生成颜色
        num_regions = np.max(self.aoi_result)
        if colors is None:
            palette = sns.color_palette('tab20', num_regions+1)
            colors = np.array([np.array([int(c[0]*255), int(c[1]*255), int(c[2]*255)]) for c in palette], dtype=np.uint8)
            colors[0] = [0, 0, 0]  # 背景色
        
        # 创建AOI与原图的叠加
        overlay_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB).copy()
        alpha = 0.3  # 透明度
        
        for i in range(1, num_regions+1):
            mask = (self.aoi_result == i)
            color = colors[i]
            overlay_image[mask] = overlay_image[mask] * (1 - alpha) + color * alpha
        
        plt.figure(figsize=(12, 10))
        plt.imshow(overlay_image.astype(np.uint8))
        
        # 添加AOI区域轮廓和标签
        regions = regionprops(self.aoi_result)
        unique_labels = sorted([region.label for region in regions if region.label != 0])
        label_map = {old: new+1 for new, old in enumerate(unique_labels)}
        min_vis_area = 10.0
        legend_patches = []
        
        for region in regions:
            if region.label == 0 or region.area < min_vis_area:
                continue
                
            show_id = label_map[region.label]
            mask = (self.aoi_result == region.label).astype(np.float32)
            mask_smooth = gaussian_filter(mask, sigma=1)
            contours = find_contours(mask_smooth, 0.5)
            
            # 使用与区域完全相同的颜色
            rgb = tuple(colors[show_id]/255)
            for contour in contours:
                plt.plot(contour[:, 1], contour[:, 0], color='black', linewidth=2)
            
            y, x = region.centroid
            plt.text(x, y, f"AOI {show_id}", fontsize=10, ha='center', color='black', weight='bold',
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='black', boxstyle='round,pad=0.3'))
            
            # 图例
            legend_patches.append(Rectangle((0,0),1,1,fc=rgb, label=f'AOI {show_id}'))
        
        plt.title('AOI区域与原图叠加显示')
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        plt.legend(handles=legend_patches, bbox_to_anchor=(1.05, 1), loc='upper left', title='AOI区域')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(result_dir, "aoi_overlay.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_original_image(self, result_dir):
        """
        绘制原始图像
        
        参数:
            result_dir: 结果保存目录
        
        返回:
            保存的图像路径
        """
        if self.original_image is None:
            raise ValueError("未设置原始图像")
            
        os.makedirs(result_dir, exist_ok=True)
        
        plt.figure(figsize=(8, 8))
        plt.imshow(cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB))
        plt.title('原始图像')
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(result_dir, "original_image.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def visualize_eye_data(self, result_dir):
        """
        可视化眼动数据
        
        参数:
            result_dir: 结果保存目录
        
        返回:
            保存的图像路径列表
        """
        if self.original_image is None:
            raise ValueError("未设置原始图像")
            
        if self.eye_data is None:
            raise ValueError("未设置眼动数据")
            
        os.makedirs(result_dir, exist_ok=True)
        save_paths = []
        
        # 1. 眼动注视点叠加显示
        img_h, img_w = self.original_image.shape[:2]
        plt.figure(figsize=(12, 10))
        plt.imshow(cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB))
        
        xs = np.array([d['gaze_x'] for d in self.eye_data])
        ys = np.array([d['gaze_y'] for d in self.eye_data])
        durations = np.array([d['duration'] for d in self.eye_data])
        
        # 过滤超出图像范围的点
        mask = (xs >= 0) & (xs < img_w) & (ys >= 0) & (ys < img_h)
        xs = xs[mask]
        ys = ys[mask]
        durations = durations[mask]
        
        scatter = sns.scatterplot(x=xs, y=ys, hue=durations, size=durations, 
                                 sizes=(20, 200), palette='viridis', legend='brief', 
                                 edgecolor='black', alpha=0.7)
        
        plt.xlim(0, img_w)
        plt.ylim(img_h, 0)  # 翻转y轴以匹配图像坐标
        plt.title('眼动注视点分布')
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        plt.grid(True, linestyle='--', alpha=0.3)
        
        handles, labels = scatter.get_legend_handles_labels()
        plt.legend(handles=handles, labels=labels, title='注视时长 (s)', 
                  loc='lower right', frameon=True)
        
        plt.tight_layout()
        save_path = os.path.join(result_dir, "eye_points_overlay.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        save_paths.append(save_path)
        
        # 2. 眼动热图
        plt.figure(figsize=(12, 10))
        plt.imshow(cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB))
        
        sns.kdeplot(x=xs, y=ys, cmap="Reds", fill=True, alpha=0.5, 
                   bw_adjust=0.5, levels=100, thresh=0.05, 
                   clip=((0, img_w), (0, img_h)))
        
        plt.xlim(0, img_w)
        plt.ylim(img_h, 0)
        plt.title('眼动热图')
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        plt.grid(True, linestyle='--', alpha=0.3)
        
        legend_patch = [Patch(facecolor='red', edgecolor='red', label='注视密度')]
        plt.legend(handles=legend_patch, loc='lower right', frameon=True)
        
        plt.tight_layout()
        save_path = os.path.join(result_dir, "eye_gaze_heatmap.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        save_paths.append(save_path)
        
        # 3. 眼动轨迹
        plt.figure(figsize=(12, 10))
        plt.imshow(cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB))
        
        # 绘制轨迹箭头
        for i in range(len(xs)-1):
            arrow = FancyArrowPatch((xs[i], ys[i]), (xs[i+1], ys[i+1]), 
                                   arrowstyle='->', color='blue', linewidth=1.5, 
                                   mutation_scale=10, alpha=0.7)
            plt.gca().add_patch(arrow)
        
        plt.scatter(xs, ys, color='orange', s=20, alpha=0.6, label='注视点')
        
        plt.xlim(0, img_w)
        plt.ylim(img_h, 0)
        plt.title('眼动轨迹')
        plt.xlabel('X坐标')
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        
        legend_patches = [Patch(facecolor='blue', edgecolor='blue', label='轨迹'), 
                         Patch(facecolor='orange', edgecolor='orange', label='注视点')]
        plt.legend(handles=legend_patches, loc='lower right', frameon=True)
        
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        save_path = os.path.join(result_dir, "eye_gaze_trajectory.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        save_paths.append(save_path)
        
        return save_paths
    
    def plot_aoi_gaze_mapping(self, aoi_result, eye_data, result_dir, colors=None):
        """
        绘制AOI与注视点映射
        
        参数:
            aoi_result: AOI区域矩阵
            eye_data: 眼动数据
            result_dir: 结果保存目录
            colors: 自定义颜色数组
        
        返回:
            保存的图像路径
        """
        if self.original_image is None:
            raise ValueError("未设置原始图像")
            
        os.makedirs(result_dir, exist_ok=True)
        
        if aoi_result is not None:
            self.aoi_result = aoi_result
            
        if eye_data is not None:
            self.eye_data = eye_data
            
        if self.aoi_result is None:
            raise ValueError("未设置AOI结果")
            
        if self.eye_data is None:
            raise ValueError("未设置眼动数据")
        
        # 生成颜色
        num_regions = np.max(self.aoi_result)
        if colors is None:
            palette = sns.color_palette('tab20', num_regions+1)
            colors = np.array([np.array([int(c[0]*255), int(c[1]*255), int(c[2]*255)]) for c in palette], dtype=np.uint8)
            colors[0] = [0, 0, 0]  # 背景色
        
        # 绘制AOI overlay底图
        overlay_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB).copy()
        alpha = 0.3  # 透明度
        
        for i in range(1, num_regions+1):
            mask = (self.aoi_result == i)
            color = colors[i]
            overlay_image[mask] = overlay_image[mask] * (1 - alpha) + color * alpha
        
        plt.figure(figsize=(12, 10))
        plt.imshow(overlay_image.astype(np.uint8))
        
        # 获取区域属性
        regions = regionprops(self.aoi_result)
        unique_labels = sorted([region.label for region in regions if region.label != 0])
        label_map = {old: new+1 for new, old in enumerate(unique_labels)}
        min_vis_area = 10.0
        
        # 注视点映射到AOI
        aoi_gaze_dict = {}
        for point in self.eye_data:
            x, y = int(point['gaze_x']), int(point['gaze_y'])
            if 0 <= y < self.aoi_result.shape[0] and 0 <= x < self.aoi_result.shape[1]:
                aoi_id = self.aoi_result[y, x]
                if aoi_id != 0:
                    aoi_gaze_dict.setdefault(aoi_id, []).append((x, y, point['duration']))
        
        # 绘制区域轮廓和标签
        legend_patches = []
        for region in regions:
            if region.label == 0 or region.area < min_vis_area:
                continue
                
            show_id = label_map[region.label]
            mask = (self.aoi_result == region.label).astype(np.float32)
            mask_smooth = gaussian_filter(mask, sigma=1)
            contours = find_contours(mask_smooth, 0.5)
            
            # 使用与区域完全相同的颜色
            rgb = tuple(colors[show_id]/255)
            for contour in contours:
                plt.plot(contour[:, 1], contour[:, 0], color='black', linewidth=2)
            
            y, x = region.centroid
            plt.text(x, y, f"AOI {show_id}", fontsize=10, ha='center', color='black', weight='bold',
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='black', boxstyle='round,pad=0.3'))
            
            # 绘制注视点
            if region.label in aoi_gaze_dict:
                gaze_points = aoi_gaze_dict[region.label]
                xs = [p[0] for p in gaze_points]
                ys = [p[1] for p in gaze_points]
                durations = [p[2] for p in gaze_points]
                sizes = [30 + 300 * d for d in durations]
                plt.scatter(xs, ys, s=sizes, c=[rgb], edgecolors='black', alpha=0.8)
            
            # 图例
            count = len(aoi_gaze_dict.get(region.label, []))
            legend_patches.append(Patch(facecolor=rgb, label=f'AOI {show_id}: {count}个注视点'))
        
        plt.title('AOI区域与注视点映射')
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        plt.legend(handles=legend_patches, bbox_to_anchor=(1.05, 1), loc='upper left', title='AOI区域')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(result_dir, "aoi_gaze_mapping.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def visualize_cognitive_graph(self, result_dir, pagerank=None, edge_labels=None):
        """
        可视化认知有向图（AOI认知顺序有向图），与历史可视化逻辑保持一致
        
        参数:
            result_dir: 结果保存目录
            pagerank: PageRank值字典，用于节点着色和大小
            edge_labels: 边标签字典，显示转移概率
        
        返回:
            保存的图像路径
        """
        if self.graph is None:
            raise ValueError("未设置认知有向图")
            
        os.makedirs(result_dir, exist_ok=True)
        
        # 创建图形（使用更大尺寸确保元素清晰）
        fig, ax = plt.subplots(figsize=(18, 14))
        np.random.seed(42)  # 固定随机种子确保布局一致性
        
        # 获取节点值（用于计算节点大小和颜色）
        if pagerank is not None:
            node_values = [pagerank[node] for node in self.graph.nodes()]
            value_name = "认知优先级 (R_i)"
        else:
            # 尝试多种可能的节点概率属性名，增加兼容性
            node_values = []
            for node in self.graph.nodes():
                if "p_i" in self.graph.nodes[node]:
                    node_values.append(self.graph.nodes[node]["p_i"])
                elif "probability" in self.graph.nodes[node]:
                    node_values.append(self.graph.nodes[node]["probability"])
                else:
                    node_values.append(0.5)  # 默认值
            value_name = "注视概率 (P_i)"
        
        max_val = max(node_values)
        min_val = min(node_values)
        
        # 节点大小计算（与历史代码保持一致的缩放逻辑）
        if max_val == min_val:
            node_sizes = [1500 for _ in node_values]
        else:
            base_size = 1500
            size_range = 2500
            node_sizes = [base_size + size_range * (v - min_val) / (max_val - min_val) for v in node_values]
        
        # 计算节点半径用于间距调整
        node_radii = [np.sqrt(size / np.pi) * 0.008 for size in node_sizes]
        node_radius_map = {node: node_radii[i] for i, node in enumerate(self.graph.nodes())}
        
        # 节点布局（与历史代码一致的布局选择逻辑）
        num_nodes = len(self.graph.nodes())
        if num_nodes <= 6:
            pos = nx.circular_layout(self.graph, scale=5.0)
        elif num_nodes <= 10:
            pos = nx.spring_layout(self.graph, k=10.0, iterations=300, seed=42, scale=5.0)
        else:
            pos = nx.kamada_kawai_layout(self.graph, scale=8.0)
        
        # 增强节点位置调整（避免重叠，与历史代码逻辑一致）
        pos_adjusted = pos.copy()
        nodes_list = list(self.graph.nodes())
        iterations = 5  # 位置调整迭代次数
        min_distance = 1.2  # 节点间最小距离
        
        for _ in range(iterations):
            for i, node in enumerate(nodes_list):
                current_radius = node_radius_map[node]
                for j, other_node in enumerate(nodes_list):
                    if i == j:
                        continue
                    
                    other_radius = node_radius_map[other_node]
                    required_distance = current_radius + other_radius + min_distance
                    current_distance = np.linalg.norm(pos_adjusted[node] - pos_adjusted[other_node])
                    
                    if current_distance < required_distance:
                        direction = pos_adjusted[node] - pos_adjusted[other_node]
                        if np.linalg.norm(direction) == 0:
                            direction = np.random.rand(2) - 0.5
                        direction = direction / np.linalg.norm(direction)
                        
                        move_distance = (required_distance - current_distance) * 0.5
                        pos_adjusted[node] += direction * move_distance
                        pos_adjusted[other_node] -= direction * move_distance
        
        pos = pos_adjusted
        
        # 预计算边标签信息（角度和位置）
        edge_label_info = []
        if edge_labels:
            for edge, label in edge_labels.items():
                source, target = edge
                mid_x = (pos[source][0] + pos[target][0]) / 2
                mid_y = (pos[source][1] + pos[target][1]) / 2
                edge_vec = np.array([pos[target][0] - pos[source][0], pos[target][1] - pos[source][1]])
                edge_length = np.linalg.norm(edge_vec)
                if edge_length > 0:
                    angle = np.arctan2(edge_vec[1], edge_vec[0]) * 180 / np.pi
                    if angle > 90:
                        angle -= 180
                    elif angle < -90:
                        angle += 180
                    edge_label_info.append({"pos": (mid_x, mid_y), "angle": angle})
        
        # 节点颜色映射（使用历史代码中的渐变色）
        colors = [(0.7, 0.8, 0.9), (0.1, 0.3, 0.6)]
        cmap = LinearSegmentedColormap.from_list("nature_blue", colors)
        if max_val == min_val:
            node_colors = [cmap(0.5) for _ in node_values]
        else:
            node_colors = [cmap((v - min_val) / (max_val - min_val)) for v in node_values]
        
        # 绘制节点
        nodes = nx.draw_networkx_nodes(
            self.graph, pos, 
            node_size=node_sizes, 
            node_color=node_colors,
            alpha=0.9,
            edgecolors='black',
            linewidths=1.0,
            ax=ax
        )
        
        # 绘制边
        nx.draw_networkx_edges(
            self.graph, pos, 
            edgelist=self.graph.edges(), 
            arrowstyle='->', 
            arrowsize=30,
            edge_color='black',
            width=2.5,
            alpha=1.0,
            ax=ax
        )
        
        # 节点标签（包含AOI编号和值，确保水平显示）
        node_labels = {}
        for node in self.graph.nodes():
            # 确保节点转换为字符串后再处理，修复int类型节点问题
            node_str = str(node)
            aoi_num = node_str.split("_")[-1] if "_" in node_str else node_str
            if pagerank is not None:
                val = pagerank[node]
            else:
                # 兼容多种可能的概率属性名
                if "p_i" in self.graph.nodes[node]:
                    val = self.graph.nodes[node]["p_i"]
                elif "probability" in self.graph.nodes[node]:
                    val = self.graph.nodes[node]["probability"]
                else:
                    val = 0.5  # 默认值
            node_labels[node] = f"AoI {aoi_num}\n{val:.2f}"
        
        # 手动绘制节点标签（确保水平）
        for node, label in node_labels.items():
            x, y = pos[node]
            ax.text(
                x, y, label,
                fontsize=10,
                fontfamily="SimHei",
                fontweight='bold',
                color='black',
                ha='center', va='center',
                rotation=0  # 强制水平显示
            )
        
        # 区域标签处理（修复label属性缺失问题，增加容错机制）
        all_labels = []
        label_property_names = ["label", "region_label", "area_label"]  # 可能的标签属性名列表
        for node in self.graph.nodes():
            node_attrs = self.graph.nodes[node]
            # 尝试多种可能的标签属性名
            node_label = None
            for prop_name in label_property_names:
                if prop_name in node_attrs:
                    node_label = node_attrs[prop_name]
                    break
            # 如果所有属性名都不存在，使用默认标签
            if node_label is None:
                node_label = f"区域_{str(node).split('_')[-1]}"
            all_labels.append(node_label)
        all_labels = list(set(all_labels))  # 去重
        label_colors = plt.cm.tab20(np.linspace(0, 1, len(all_labels)))
        label_color_map = {label: label_colors[i] for i, label in enumerate(all_labels)}
        label_offset = 0.8  # 标签偏移量
        
        for node in self.graph.nodes():
            x, y = pos[node]
            radius = node_radius_map[node]
            
            # 获取节点标签，使用容错机制
            node_attrs = self.graph.nodes[node]
            label_text = None
            for prop_name in label_property_names:
                if prop_name in node_attrs:
                    label_text = node_attrs[prop_name]
                    break
            if label_text is None:
                label_text = f"区域_{str(node).split('_')[-1]}"
            
            # 计算标签放置位置（避免与边重叠）
            connected_edges = [(u, v) for u, v in self.graph.edges() if u == node or v == node]
            edge_angles = []
            for (u, v) in connected_edges:
                edge_vec = np.array([pos[v][0] - pos[u][0], pos[v][1] - pos[u][1]])
                edge_length = np.linalg.norm(edge_vec)
                if edge_length > 0:
                    angle = np.arctan2(edge_vec[1], edge_vec[0]) * 180 / np.pi
                    edge_angles.append(angle)
            
            # 候选方向（边的垂直方向）
            opposite_directions = []
            if edge_angles:
                for angle in edge_angles:
                    angle1 = (angle + 90) % 360
                    angle2 = (angle - 90) % 360
                    rad1 = np.radians(angle1)
                    rad2 = np.radians(angle2)
                    opposite_directions.append((np.cos(rad1), np.sin(rad1)))
                    opposite_directions.append((np.cos(rad2), np.sin(rad2)))
            else:
                opposite_directions = [(label_offset, 0), (-label_offset, 0), 
                                    (0, label_offset), (0, -label_offset)]
            
            # 选择最佳标签位置
            label_pos = None
            best_score = -1
            for dx, dy in opposite_directions:
                candidate_x = x + dx * 1.2
                candidate_y = y + dy * 1.2
                
                # 检查与其他节点距离
                too_close = False
                for other_node in self.graph.nodes():
                    if other_node == node:
                        continue
                    ox, oy = pos[other_node]
                    other_radius = node_radius_map[other_node]
                    if np.linalg.norm([candidate_x - ox, candidate_y - oy]) < (other_radius + 0.5):
                        too_close = True
                        break
                if too_close:
                    continue
                
                # 检查与边标签距离
                edge_overlap = False
                min_edge_dist = float('inf')
                for eli in edge_label_info:
                    el_x, el_y = eli["pos"]
                    dist = np.linalg.norm([candidate_x - el_x, candidate_y - el_y])
                    min_edge_dist = min(min_edge_dist, dist)
                    if dist < 0.8:
                        edge_overlap = True
                        break
                if edge_overlap:
                    continue
                
                if min_edge_dist > best_score:
                    best_score = min_edge_dist
                    label_pos = (candidate_x, candidate_y)
            
            if label_pos is None:
                label_pos = (x + opposite_directions[0][0] * 1.5, y + opposite_directions[0][1] * 1.5)
            
            # 绘制标签箭头
            dir_vec = np.array([label_pos[0] - x, label_pos[1] - y])
            dir_vec_normalized = dir_vec / np.linalg.norm(dir_vec) if np.linalg.norm(dir_vec) > 0 else (1, 0)
            arrow_start = (x + dir_vec_normalized[0] * radius, y + dir_vec_normalized[1] * radius)
            ax.annotate('', xy=label_pos, xytext=arrow_start,
                    arrowprops=dict(arrowstyle='->', color='gray', linewidth=1))
            
            # 绘制标签文本框
            box_color = label_color_map[label_text]
            ax.text(
                label_pos[0], label_pos[1], label_text,
                fontsize=12, fontfamily="SimHei",
                ha='center', va='center', rotation=0,
                bbox=dict(boxstyle="round,pad=0.3", edgecolor=box_color, 
                        facecolor="white", alpha=0.95)
            )
        
        # 边标签（转移概率，带角度调整）
        if edge_labels:
            for (source, target), label in edge_labels.items():
                mid_x = (pos[source][0] + pos[target][0]) / 2
                mid_y = (pos[source][1] + pos[target][1]) / 2
                edge_vec = np.array([pos[target][0] - pos[source][0], 
                                pos[target][1] - pos[source][1]])
                edge_length = np.linalg.norm(edge_vec)
                
                if edge_length > 0:
                    angle = np.arctan2(edge_vec[1], edge_vec[0]) * 180 / np.pi
                    if angle > 90:
                        angle -= 180
                    elif angle < -90:
                        angle += 180
                    
                    ax.text(
                        mid_x, mid_y, label, 
                        fontsize=10, fontfamily="SimHei", fontweight='bold',
                        color='black', ha='center', va='center',
                        bbox=dict(boxstyle="round,pad=0.5", edgecolor="lightgray", 
                                facecolor="white", alpha=0.95),
                        rotation=angle
                    )
        
        # 颜色条（与历史代码一致的位置和样式）
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="2%", pad=0.1)
        cbar = fig.colorbar(nodes, cax=cax)
        cbar.set_label(value_name, rotation=270, labelpad=15, fontsize=10)
        cbar.set_ticks(np.linspace(0, 1, 6))
        cbar.ax.tick_params(labelsize=8)
        
        # 图例（包含区域标签和说明，与历史代码一致）
        # 1. 区域标签图例
        label_legend = [
            mpatches.Patch(facecolor='white', edgecolor=label_color_map[label], 
                        label=label, linewidth=1.5) 
            for label in all_labels
        ]
        
        # 2. 其他说明图例
        other_legend = [
            plt.Line2D([0], [0], color='black', lw=2.5, label='认知转移路径'),
            plt.Line2D([0], [0], color='w', marker='o', 
                    markerfacecolor=colors[0], markeredgecolor='black', 
                    markersize=8, label=f'节点大小与{value_name}正相关'),
            plt.Line2D([0], [0], color='w', marker='s', 
                    markerfacecolor='white', markeredgecolor='gray', 
                    markersize=6, label='边标签显示转移概率'),
            plt.Line2D([0], [0], color='w', marker='s', 
                    markerfacecolor='white', markeredgecolor='black', 
                    markersize=6, label='主要认知顺序表示为(AOI->AOI;概率)')
        ]
        
        if pagerank is not None:
            other_legend.append(
                plt.Line2D([0], [0], color='w', marker='o', 
                        markerfacecolor=colors[1], markeredgecolor='black', 
                        markersize=8, label=f'节点颜色越深表示{value_name}越高')
            )
        
        # 图例位置调整
        x_coords = [pos[node][0] for node in self.graph.nodes()]
        y_coords = [pos[node][1] for node in self.graph.nodes()]
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        if y_min > -3.0:
            legend_loc1, legend_loc2 = 'lower left', 'upper left'
        elif x_max < 3.0:
            legend_loc1, legend_loc2 = 'upper right', 'lower right'
        else:
            legend_loc1, legend_loc2 = 'upper left', 'lower left'
        
        ax.legend(handles=other_legend, loc=legend_loc1, fontsize=9, 
                frameon=True, framealpha=0.9, edgecolor='lightgray')
        ax.legend(handles=label_legend, loc=legend_loc2, fontsize=8, 
                frameon=True, framealpha=0.9, edgecolor='lightgray',
                title="区域标签", title_fontsize=9)
        
        # 标题和边界调整
        title = f"AOI认知顺序与{value_name}分布"
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        margin = 2.0
        ax.set_xlim(min(x_coords) - margin, max(x_coords) + margin)
        ax.set_ylim(min(y_coords) - margin, max(y_coords) + margin)
        ax.axis('off')
        
        plt.tight_layout()
        
        # 保存图像
        save_path = os.path.join(result_dir, "cognitive_graph.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
