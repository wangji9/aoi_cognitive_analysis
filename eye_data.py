import numpy as np
import cv2
import os
import json
import pandas as pd
from skimage.measure import regionprops
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

class EyeDataProcessor:
    """眼动数据处理器，负责生成、加载和分析眼动数据"""
    
    def __init__(self):
        """初始化眼动数据处理器"""
        # 配置中文字体
        plt.rcParams["font.family"] = ["SimHei", "Arial"]
        plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号
        
        self.eye_data = None
        self.image = None
        self.image_shape = None
    
    def set_image(self, image):
        """
        设置图像用于眼动数据处理
        
        参数:
            image: 图像数组
        """
        self.image = image
        self.image_shape = image.shape[:2]
    
    def generate_eye_data(self, n_points=1000, seed=42):
        """
        生成模拟眼动数据
        
        参数:
            n_points: 生成的注视点数量
            seed: 随机种子，保证结果可复现
        
        返回:
            eye_data: 生成的眼动数据列表
        """
        if self.image_shape is None:
            raise ValueError("未设置图像，请先调用set_image方法")
            
        img_height, img_width = self.image_shape
        rng = np.random.default_rng(seed)
        
        # 生成时间戳
        timestamps = [i * 10 for i in range(n_points)]
        
        # 生成视线坐标（稍微集中在中心区域）
        center_x, center_y = img_width // 2, img_height // 2
        xs = np.clip(
            rng.normal(loc=center_x, scale=img_width/6, size=n_points),
            0, img_width - 1
        ).astype(int)
        
        ys = np.clip(
            rng.normal(loc=center_y, scale=img_height/6, size=n_points),
            0, img_height - 1
        ).astype(int)
        
        # 生成注视时长（0-2秒）
        durations = list(rng.uniform(0, 2, size=n_points))
        
        # 组合数据
        eye_data = []
        for i in range(n_points):
            eye_data.append({
                "timestamp": timestamps[i],
                "gaze_x": int(xs[i]),
                "gaze_y": int(ys[i]),
                "duration": round(durations[i], 3)
            })
        
        self.eye_data = eye_data
        return eye_data
    
    def load_eye_data(self, file_path):
        """
        从文件加载眼动数据
        
        参数:
            file_path: 眼动数据文件路径（JSON或CSV）
        
        返回:
            eye_data: 加载的眼动数据
        """
        if file_path.endswith('.json'):
            with open(file_path, 'r', encoding='utf-8') as f:
                self.eye_data = json.load(f)
        elif file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
            self.eye_data = df.to_dict('records')
        else:
            raise ValueError("不支持的文件格式，仅支持JSON和CSV")
            
        return self.eye_data
    
    def save_eye_data(self, result_dir, filename="eye_data.json"):
        """
        保存眼动数据
        
        参数:
            result_dir: 保存目录
            filename: 文件名，支持.json和.csv格式
        
        返回:
            保存的文件路径
        """
        if self.eye_data is None:
            raise ValueError("没有眼动数据可保存，请先生成或加载数据")
            
        os.makedirs(result_dir, exist_ok=True)
        file_path = os.path.join(result_dir, filename)
        
        if filename.endswith('.json'):
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(self.eye_data, f, ensure_ascii=False, indent=2)
        elif filename.endswith('.csv'):
            df = pd.DataFrame(self.eye_data)
            df.to_csv(file_path, index=False)
        else:
            raise ValueError("不支持的文件格式，仅支持JSON和CSV")
            
        return file_path
    
    def calculate_gaze_probability(self, aoi_result, visualize=True, save_dir=None):
        """
        计算各AOI区域的注视概率P_i
        
        参数:
            aoi_result: AOI区域矩阵
            visualize: 是否可视化结果
            save_dir: 可视化结果保存目录
        
        返回:
            p_i: 各AOI的注视概率字典
        """
        if self.eye_data is None:
            raise ValueError("没有眼动数据，请先生成或加载数据")
            
        # 获取AOI区域属性
        regions = regionprops(aoi_result)
        aoi_areas = {r.label: r.area for r in regions if r.label != 0}
        aoi_gaze_count = {label: 0 for label in aoi_areas.keys()}
        aoi_total_duration = {label: 0.0 for label in aoi_areas.keys()}
        
        # 统计每个AOI的注视点数量和总时长
        img_h, img_w = aoi_result.shape
        valid_gaze = []  # 有效注视点坐标
        
        for point in self.eye_data:
            x, y = int(point['gaze_x']), int(point['gaze_y'])
            if 0 <= y < img_h and 0 <= x < img_w:
                valid_gaze.append((x, y))
                aoi_id = aoi_result[y, x]
                if aoi_id in aoi_gaze_count:
                    aoi_gaze_count[aoi_id] += 1
                    aoi_total_duration[aoi_id] += point['duration']

        # 可视化1：AOI分割结果矩阵与注视点分布
        if visualize and save_dir:
            plt.figure(figsize=(10, 8))
            # 创建自定义颜色映射
            num_aois = len(aoi_areas)
            colors = [(0, 0, 0)] + [(i/num_aois, 0.5, 1-i/num_aois) for i in range(num_aois)]
            cmap = LinearSegmentedColormap.from_list('aoi_cmap', colors, N=num_aois+1)
            
            plt.imshow(aoi_result, cmap=cmap, vmin=0, vmax=num_aois)
            plt.colorbar(label='AOI编号')
            plt.scatter([p[0] for p in valid_gaze], [p[1] for p in valid_gaze], 
                       c='yellow', s=15, alpha=0.7, label='注视点')
            plt.title('AOI分割结果与注视点分布')
            plt.xlabel('X坐标')
            plt.ylabel('Y坐标')
            plt.legend()
            
            # 保存图片
            save_path = os.path.join(save_dir, 'aoi_with_gaze_points.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        # 可视化2：各AOI的注视点数量和总时长统计
        if visualize and aoi_areas and save_dir:
            aoi_ids = list(aoi_areas.keys())
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
            
            # 注视点数量柱状图
            ax1.bar(aoi_ids, [aoi_gaze_count[id] for id in aoi_ids], color='skyblue', edgecolor='black')
            ax1.set_title('各AOI的注视点数量统计')
            ax1.set_xlabel('AOI编号')
            ax1.set_ylabel('注视点数量')
            ax1.grid(axis='y', alpha=0.3)
            
            # 总注视时长柱状图
            ax2.bar(aoi_ids, [aoi_total_duration[id] for id in aoi_ids], color='lightgreen', edgecolor='black')
            ax2.set_title('各AOI的总注视时长统计')
            ax2.set_xlabel('AOI编号')
            ax2.set_ylabel('总时长（单位：s）')
            ax2.grid(axis='y', alpha=0.3)
            
            plt.tight_layout()
            save_path = os.path.join(save_dir, 'aoi_gaze_stats.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        # 计算注视概率P_i
        p_i = {}
        for aoi_id in aoi_areas:
            density = aoi_gaze_count[aoi_id] / aoi_areas[aoi_id] if aoi_areas[aoi_id] > 0 else 0
            duration = aoi_total_duration[aoi_id]
            p_i[aoi_id] = (density + duration) / 2  # 简单加权
            
        total = sum(p_i.values())
        if total > 0:
            p_i = {k: v / total for k, v in p_i.items()}

        # 可视化3：注视概率P_i饼图
        if visualize and p_i and save_dir:
            plt.figure(figsize=(8, 8))
            wedges, texts, autotexts = plt.pie(
                p_i.values(), 
                labels=[f'AOI {k}' for k in p_i.keys()], 
                autopct='%1.1f%%', 
                colors=plt.cm.Set3.colors[:len(p_i)],
                textprops={'fontsize': 10}
            )
            for autotext in autotexts:
                autotext.set_color('black')
            plt.title('各AOI的注视概率分布（P_i）')
            
            save_path = os.path.join(save_dir, 'aoi_gaze_probability.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        # 保存P_i为JSON文件
        if save_dir:
            p_i_path = os.path.join(save_dir, "gaze_probability_p_i.json")
            with open(p_i_path, "w", encoding="utf-8") as f:
                json.dump(p_i, f, ensure_ascii=False, indent=2)

        return p_i
