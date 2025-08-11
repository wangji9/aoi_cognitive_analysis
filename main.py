import os
import cv2
import time
import numpy as np
from datetime import datetime
import pandas as pd

from aoi_segmentation import AoiSegmenter
from eye_data import EyeDataProcessor
from cognitive_model import CognitiveAnalyzer
from visualization import Visualizer

def main(image_path, output_root="aoi_cognitive_results", use_gpu=True, n_eye_points=1000):
    """
    AOI认知分析主程序
    
    参数:
        image_path: 输入图像路径
        output_root: 结果保存根目录
        use_gpu: 是否使用GPU加速
        n_eye_points: 生成的眼动数据点数量
    
    返回:
        result_dir: 结果保存目录
    """
    # 记录开始时间
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 创建结果保存目录
    img_name = os.path.splitext(os.path.basename(image_path))[0]
    result_dir = os.path.join(output_root, f"{img_name}_{timestamp}")
    os.makedirs(result_dir, exist_ok=True)
    print(f"所有结果将保存至: {result_dir}")
    
    # 初始化各模块
    print("初始化分析模块...")
    segmenter = AoiSegmenter(use_gpu=use_gpu)
    eye_processor = EyeDataProcessor()
    cognitive_analyzer = CognitiveAnalyzer()
    visualizer = Visualizer()
    
    try:
        # 步骤1: AOI区域分割
        print("开始AOI区域分割...")
        aoi_result, mask_visualization, largest_mask = segmenter.segment_aoi(image_path)
        num_regions = np.max(aoi_result)
        print(f"AOI区域分割完成，共生成 {num_regions} 个区域")
        
        # 保存AOI信息
        aoi_info_path = segmenter.save_aoi_info(result_dir)
        print(f"AOI信息已保存至: {aoi_info_path}")
        
        # 生成颜色方案
        palette = list(np.array([
            [31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40],
            [148, 103, 189], [140, 86, 75], [227, 119, 194], [127, 127, 127],
            [188, 189, 34], [23, 190, 207], [174, 199, 232], [255, 187, 120],
            [152, 223, 138], [255, 152, 150], [197, 176, 213], [196, 156, 148],
            [247, 182, 210], [199, 199, 199], [219, 219, 141], [158, 218, 229]
        ], dtype=np.uint8))
        colors = np.array([[0, 0, 0]] + palette[:num_regions], dtype=np.uint8)
        
        # 步骤2: 可视化AOI分割结果
        print("可视化AOI分割结果...")
        visualizer.set_data(original_image=segmenter.original_image, aoi_result=aoi_result)
        visualizer.plot_original_image(result_dir)
        visualizer.plot_all_masks(mask_visualization, result_dir)
        
        if largest_mask is not None:
            visualizer.plot_largest_mask(largest_mask, result_dir)
            
        visualizer.plot_final_aoi(aoi_result, result_dir, colors)
        visualizer.plot_aoi_overlay(aoi_result, result_dir, colors)
        
        # 步骤3: 生成和处理眼动数据
        print("生成眼动数据...")
        eye_processor.set_image(segmenter.original_image)
        eye_data = eye_processor.generate_eye_data(n_points=n_eye_points)
        
        # 保存眼动数据
        eye_processor.save_eye_data(result_dir, "eye_data.json")
        eye_processor.save_eye_data(result_dir, "eye_data.csv")
        
        # 可视化眼动数据
        visualizer.set_data(original_image=segmenter.original_image, eye_data=eye_data)
        visualizer.visualize_eye_data(result_dir)
        visualizer.plot_aoi_gaze_mapping(aoi_result, eye_data, result_dir, colors)
        
        # 步骤4: 计算注视概率P_i
        print("计算注视概率P_i...")
        p_i = eye_processor.calculate_gaze_probability(aoi_result, visualize=True, save_dir=result_dir)
        
        # 步骤5: 训练HMM模型，获取主要认知顺序S_i
        print("训练HMM模型，分析主要认知顺序...")
        s_i = cognitive_analyzer.train_hmm(aoi_result, eye_data, visualize=True, save_dir=result_dir)
        
        # 步骤6: 构建认知有向图
        print("构建认知有向图...")
        graph = cognitive_analyzer.build_cognitive_graph(aoi_result, p_i, s_i)
        visualizer.set_data(graph=graph)
        
        # 步骤7: 计算PageRank认知优先级
        print("计算PageRank认知优先级...")
        pagerank = cognitive_analyzer.calculate_pagerank(visualize=True, save_dir=result_dir)
        
        # 可视化认知有向图
        edge_labels = {}
        for u, v, data in graph.edges(data=True):
            edge_labels[(u, v)] = f"{data['weight']:.2f}"
        
        visualizer.visualize_cognitive_graph(result_dir, pagerank, edge_labels)
        
        # 步骤8: 保存所有认知特征结果
        print("保存所有分析结果...")
        cognitive_df = cognitive_analyzer.save_cognitive_features(result_dir)
        
        # 输出认知优先级最高的5个AOI
        print("\n认知优先级最高的5个AOI:")
        top_5 = cognitive_df.sort_values(by="认知优先级(R_i)", ascending=False).head(5)
        print(top_5.to_string(index=False))
        
        # 记录结束时间并计算耗时
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"\n分析完成！总耗时: {elapsed_time:.2f}秒")
        print(f"所有结果已保存至: {result_dir}")
        
        # 保存运行信息
        with open(os.path.join(result_dir, "run_info.txt"), "w", encoding="utf-8") as f:
            f.write(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"输入图像: {image_path}\n")
            f.write(f"AOI区域数量: {num_regions}\n")
            f.write(f"眼动数据点数量: {n_eye_points}\n")
            f.write(f"总耗时: {elapsed_time:.2f}秒\n")
        
        return result_dir
        
    except Exception as e:
        print(f"分析过程中发生错误: {str(e)}")
        # 保存错误信息
        with open(os.path.join(result_dir, "error.log"), "w", encoding="utf-8") as f:
            f.write(f"错误时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"错误信息: {str(e)}\n")
        raise

if __name__ == "__main__":
    import argparse
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='AOI认知分析系统')
    parser.add_argument('--image', type=str, required=True, help='输入图像路径')
    parser.add_argument('--output', type=str, default="aoi_cognitive_results", help='结果保存根目录')
    parser.add_argument('--no-gpu', action='store_true', help='不使用GPU加速')
    parser.add_argument('--eye-points', type=int, default=1000, help='生成的眼动数据点数量')
    
    args = parser.parse_args()
    
    # 调用主函数
    main(
        image_path=args.image,
        output_root=args.output,
        use_gpu=not args.no_gpu,
        n_eye_points=args.eye_points
    )
