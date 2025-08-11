import numpy as np
import cv2
from ultralytics import SAM
from sklearn.cluster import HDBSCAN
from skimage.measure import regionprops, find_contours
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter

class AoiSegmenter:
    """AOI区域分割器，使用SAM模型进行图像分割并生成AOI区域"""
    
    def __init__(self, model_name="mobile_sam.pt", use_gpu=True):
        """
        初始化AOI分割器
        
        参数:
            model_name: SAM模型名称或路径
            use_gpu: 是否使用GPU加速
        """
        # 配置中文字体
        plt.rcParams["font.family"] = ["SimHei", "Arial"]
        plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号
        
        # 初始化SAM模型
        self.model = SAM(model_name)
        if use_gpu:
            self.model.to('cuda')
        else:
            self.model.to('cpu')
            
        # 图像和结果存储
        self.original_image = None
        self.image_shape = None
        self.aoi_result = None
        
        # 分割参数
        self.seg_params = {
            "imgsz": 640,
            "conf": 0.5,
            "iou": 0.7,
            "show": False,
            "save": False
        }
    
    def load_image(self, image_path):
        """
        加载图像
        
        参数:
            image_path: 图像路径
        """
        self.original_image = cv2.imread(image_path)
        if self.original_image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        self.image_shape = self.original_image.shape
        return self.original_image
    
    def generate_masks(self, image_path=None):
        """
        生成图像的所有mask
        
        参数:
            image_path: 图像路径，如果已加载图像则可不传
        
        返回:
            masks_sorted: 按面积排序的mask列表
            mask_visualization: 可视化所有mask的图像
        """
        if image_path:
            self.load_image(image_path)
        
        if self.original_image is None:
            raise ValueError("未加载图像，请先调用load_image或传入image_path")
        
        # 生成mask
        results = self.model(self.original_image, **self.seg_params)
        
        # 提取所有mask并计算面积
        masks = []
        for result in results:
            if result.masks is not None:
                for mask in result.masks.data.cpu().numpy():
                    # 调整mask大小以匹配原始图像
                    mask_resized = cv2.resize(mask.astype(np.uint8), 
                                            (self.image_shape[1], self.image_shape[0]),
                                            interpolation=cv2.INTER_NEAREST)
                    mask_area = np.sum(mask_resized)
                    masks.append({
                        'segmentation': mask_resized,
                        'area': mask_area,
                        'bbox': self.get_bbox(mask_resized)
                    })
        
        # 按面积排序
        masks_sorted = sorted(masks, key=lambda x: x['area'], reverse=True)
        
        # 创建所有mask的可视化图像
        mask_visualization = self.original_image.copy()
        for mask in masks_sorted:
            # 为每个mask生成随机颜色
            color = np.random.randint(0, 255, size=3, dtype=np.uint8)
            mask_array = mask['segmentation'] > 0
            # 提取mask覆盖的区域
            roi = mask_visualization[mask_array]
            # 为该区域创建相同尺寸的颜色数组
            color_array = np.full_like(roi, color, dtype=np.uint8)
            # 应用加权叠加
            blended_roi = cv2.addWeighted(roi, 0.5, color_array, 0.5, 0)
            # 将混合后的区域放回原图
            mask_visualization[mask_array] = blended_roi
        
        return masks_sorted, mask_visualization
    
    def get_bbox(self, mask):
        """
        从mask获取边界框
        
        参数:
            mask: 二值化的mask数组
        
        返回:
            (rmin, cmin, rmax, cmax): 边界框坐标
        """
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        return (rmin, cmin, rmax, cmax)
    
    def segment_aoi(self, image_path=None):
        """
        完整的AOI划分流程
        
        参数:
            image_path: 图像路径，如果已加载图像则可不传
        
        返回:
            final_aoi: 最终的AOI区域矩阵
            mask_visualization: 所有mask的可视化图像
            largest_mask: 最大的mask
        """
        # 生成所有mask
        masks_sorted, mask_visualization = self.generate_masks(image_path)
        if not masks_sorted:
            raise ValueError("未能生成任何mask")
        
        # 去除面积最大的mask
        remaining_masks, largest_mask = self.remove_largest_mask(masks_sorted)
        
        # 处理剩余mask
        aoi_map, next_id = self.process_remaining_masks(remaining_masks)
        
        # 提取特征
        features, regions = self.extract_features(aoi_map)
        
        # 聚类区域
        clustered_aoi = self.cluster_regions(aoi_map, features, regions)
        
        # 将最大mask加回来
        final_aoi = self.add_largest_mask_back(clustered_aoi, largest_mask, next_id)
        
        # 调整边界
        final_aoi = self.adjust_boundaries(final_aoi)
        
        self.aoi_result = final_aoi
        return final_aoi, mask_visualization, largest_mask
    
    def remove_largest_mask(self, masks_sorted):
        """
        去除面积最大的mask
        
        参数:
            masks_sorted: 按面积排序的mask列表
        
        返回:
            remaining_masks: 剩余的mask列表
            largest_mask: 面积最大的mask
        """
        if len(masks_sorted) == 0:
            return [], None
        
        # 分离最大的mask
        largest_mask = masks_sorted[0]
        remaining_masks = masks_sorted[1:]
        
        return remaining_masks, largest_mask
    
    def process_remaining_masks(self, remaining_masks):
        """
        处理剩余mask，创建初始区域图
        
        参数:
            remaining_masks: 剩余的mask列表
        
        返回:
            aoi_map: 初始AOI区域图
            next_id: 下一个可用的AOI编号
        """
        aoi_map = np.zeros((self.image_shape[0], self.image_shape[1]), dtype=np.int32)
        current_id = 1
        
        for mask in remaining_masks:
            mask_array = mask['segmentation'] > 0
            # 只分配未被占用的区域
            new_region = mask_array & (aoi_map == 0)
            if np.any(new_region):
                aoi_map[new_region] = current_id
                current_id += 1
        
        return aoi_map, current_id
    
    def extract_features(self, aoi_map):
        """
        提取每个区域的特征用于聚类
        
        参数:
            aoi_map: AOI区域图
        
        返回:
            features: 特征数组
            regions: 区域属性列表
        """
        regions = regionprops(aoi_map)
        features = []
        
        for region in regions:
            # 几何特征
            centroid = region.centroid  # 质心坐标
            area = region.area
            aspect_ratio = region.major_axis_length / region.minor_axis_length if region.minor_axis_length > 0 else 0
            
            # 颜色特征（区域内的平均颜色）
            min_row, min_col, max_row, max_col = region.bbox
            region_patch = self.original_image[min_row:max_row, min_col:max_col]
            region_mask = (aoi_map[min_row:max_row, min_col:max_col] == region.label)
            
            # 计算区域内的平均颜色
            if np.sum(region_mask) > 0:
                mean_color = np.mean(region_patch[region_mask], axis=0)
            else:
                mean_color = [0, 0, 0]
            
            # 合并所有特征
            feature = [
                centroid[0] / self.image_shape[0],  # 归一化行坐标
                centroid[1] / self.image_shape[1],  # 归一化列坐标
                area / (self.image_shape[0] * self.image_shape[1]),  # 归一化面积
                aspect_ratio,
                mean_color[0] / 255,  # 归一化B通道
                mean_color[1] / 255,  # 归一化G通道
                mean_color[2] / 255   # 归一化R通道
            ]
            
            features.append(feature)
        
        return np.array(features), regions
    
    def cluster_regions(self, aoi_map, features, regions):
        """
        使用HDBSCAN聚类合并相似区域
        
        参数:
            aoi_map: AOI区域图
            features: 特征数组
            regions: 区域属性列表
        
        返回:
            clustered_aoi: 聚类后的AOI区域图
        """
        if len(features) <= 1:
            return aoi_map

        # HDBSCAN聚类
        clustering = HDBSCAN(min_cluster_size=2, metric='euclidean')
        clustering.fit(features)
        labels = clustering.labels_

        # 获取所有有效聚类标签（去除-1），并分配连续新编号
        unique_labels = [l for l in np.unique(labels) if l != -1]
        label_map = {old: new+1 for new, old in enumerate(unique_labels)}  # 新编号从1开始
        next_id = len(label_map) + 1

        # -1噪声单独编号，放在最后
        label_map[-1] = next_id

        # 创建新的AOI映射
        clustered_aoi = np.zeros_like(aoi_map)
        for i, region in enumerate(regions):
            region_label = region.label
            cluster_label = labels[i]
            new_id = label_map[cluster_label]
            clustered_aoi[aoi_map == region_label] = new_id

        # 保证AOI编号连续（如1,2,...,N），重新映射编号
        unique_ids = [i for i in np.unique(clustered_aoi) if i != 0]
        id_map = {old: new+1 for new, old in enumerate(unique_ids)}
        clustered_aoi_continuous = np.zeros_like(clustered_aoi)
        for old_id, new_id in id_map.items():
            clustered_aoi_continuous[clustered_aoi == old_id] = new_id

        return clustered_aoi_continuous
    
    def add_largest_mask_back(self, clustered_aoi, largest_mask, next_id):
        """
        将之前移除的最大mask加回来作为单独的AOI区域
        
        参数:
            clustered_aoi: 聚类后的AOI区域图
            largest_mask: 最大的mask
            next_id: 下一个可用的AOI编号
        
        返回:
            加入最大mask后的AOI区域图
        """
        if largest_mask is None:
            return clustered_aoi
        
        # 确保最大mask区域不与现有区域重叠
        mask_array = largest_mask['segmentation'] > 0
        new_region = mask_array & (clustered_aoi == 0)
        clustered_aoi[new_region] = next_id
        
        # 检查是否有未覆盖区域
        unassigned = clustered_aoi == 0
        if np.any(unassigned):
            clustered_aoi[unassigned] = next_id + 1
        
        return clustered_aoi
    
    def adjust_boundaries(self, aoi_map):
        """
        调整区域边界，确保平滑过渡
        
        参数:
            aoi_map: AOI区域图
        
        返回:
            adjusted: 边界调整后的AOI区域图
        """
        kernel = np.ones((3, 3), np.uint8)
        adjusted = aoi_map.copy().astype(np.uint8)
        
        # 处理小区域
        regions = regionprops(adjusted)
        for region in regions:
            if region.area < 50:  # 太小的区域合并到相邻区域
                neighbors = set()
                for coord in region.coords:
                    for dx in [-1, 0, 1]:
                        for dy in [-1, 0, 1]:
                            if dx == 0 and dy == 0:
                                continue
                            x = coord[0] + dx
                            y = coord[1] + dy
                            if 0 <= x < adjusted.shape[0] and 0 <= y < adjusted.shape[1]:
                                val = adjusted[x, y]
                                if val != region.label and val != 0:
                                    neighbors.add(val)
                
                if neighbors:
                    largest_neighbor = max(neighbors, key=lambda x: np.sum(adjusted == x))
                    adjusted[adjusted == region.label] = largest_neighbor
        
        return adjusted
    
    def save_aoi_info(self, result_dir, aoi_result=None):
        """
        保存AOI区域信息
        
        参数:
            result_dir: 结果保存目录
            aoi_result: AOI区域图，如果为None则使用内部存储的结果
        """
        if aoi_result is None:
            aoi_result = self.aoi_result
            
        if aoi_result is None:
            raise ValueError("未生成AOI结果，请先调用segment_aoi")
        
        # 创建保存目录
        os.makedirs(result_dir, exist_ok=True)
        
        # 保存为JSON
        regions = regionprops(aoi_result)
        unique_labels = sorted([region.label for region in regions if region.label != 0])
        label_map = {old: new+1 for new, old in enumerate(unique_labels)}
        min_vis_area = 10.0
        aoi_list = []
        
        for region in regions:
            if region.label == 0 or region.area < min_vis_area:
                continue
                
            show_id = label_map[region.label]
            y, x = region.centroid
            mask = (aoi_result == region.label).astype(np.float32)
            mask_smooth = gaussian_filter(mask, sigma=1)
            contours = find_contours(mask_smooth, 0.5)
            contour_coords = []
            
            for contour in contours:
                n = len(contour)
                if n == 0:
                    continue
                # 均匀采样10个点
                idxs = np.linspace(0, n-1, min(10, n), dtype=int)
                sampled = [[float(contour[i][1]), float(contour[i][0])] for i in idxs]
                contour_coords.append(sampled)
                
            aoi_info = {
                "aoi_id": show_id,
                "centroid": [float(x), float(y)],
                "area": int(region.area),
                "contours": contour_coords,
                "bbox": list(region.bbox)
            }
            aoi_list.append(aoi_info)
        
        json_path = os.path.join(result_dir, "aoi_info.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(aoi_list, f, ensure_ascii=False, indent=2)
        
        return json_path
