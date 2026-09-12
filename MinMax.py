# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# ========== 修复中文显示问题 ==========
try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi']
    plt.rcParams['axes.unicode_minus'] = False
    print(" 中文字体设置完成")
except:
    print(" 中文显示可能有问题，将使用英文标签")

print(" Min-Max归一化处理器")

class MinMaxNormalizer:
    def __init__(self, random_state=42):
        """
        初始化Min-Max归一化处理器
        
        参数:
        random_state: 随机种子
        """
        self.random_state = random_state
        self.data = None
        self.feature_names = None
        self.molecule_names = None
        self.features_normalized = None
        self.scaler = MinMaxScaler()
        self.output_dir = None
        
        print(f"🔧 配置: 归一化方法=MinMax")
    
    def create_output_directory(self):
        """创建输出目录"""
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = f"MinMax_Normalization_Results_{timestamp}"
        os.makedirs(self.output_dir, exist_ok=True)
        print(f" 创建输出目录: {self.output_dir}")
        return self.output_dir
    
    def load_data(self, file_path):
        """加载数据"""
        print(" 正在加载数据...")
        
        try:
            # 读取数据
            if file_path.endswith('.xlsx'):
                self.data = pd.read_excel(file_path)
            else:
                self.data = pd.read_csv(file_path)
            print(f" 成功读取数据，原始形状: {self.data.shape}")
            
            # 删除缺失值
            original_shape = self.data.shape
            self.data = self.data.dropna()
            print(f" 清理后数据形状: {self.data.shape} (删除了 {original_shape[0] - self.data.shape[0]} 行)")
            
            # 提取各列信息
            self.molecule_names = self.data.iloc[:, 0]      # 第一列：分子名称
            self.features_original = self.data.iloc[:, 1:]  # 第二列开始：所有特征（原始）
            
            
            # 获取特征名称
            self.feature_names = self.features_original.columns.tolist()
            
            print(f"   样本数量: {len(self.molecule_names)}")
            print(f"   特征数量: {self.features_original.shape[1]}")
            print(f"   特征名称示例: {', '.join(self.feature_names[:5])}{'...' if len(self.feature_names) > 5 else ''}")
            
            return True
            
        except Exception as e:
            print(f" 数据加载失败: {e}")
            return False
    
    def apply_minmax_normalization(self):
        """应用Min-Max归一化"""
        print("\n 正在进行Min-Max归一化...")
        
        try:
            # 检查数据
            if self.features_original is None:
                print(" 错误: 未加载数据")
                return False
            
            # 转换为numpy数组
            feature_array = self.features_original.values.copy()
            
            # 检查并处理NaN和无穷大值
            if np.any(np.isnan(feature_array)) or np.any(np.isinf(feature_array)):
                print(" ⚠️ 警告: 数据包含NaN或无穷大值，进行清理...")
                feature_array = np.nan_to_num(feature_array)
            
            # 应用Min-Max归一化
            self.features_normalized = self.scaler.fit_transform(feature_array)
            
            # 确保所有值在[0,1]范围内
            self.features_normalized = np.clip(self.features_normalized, 0, 1)
            
            print(f" Min-Max归一化完成，形状: {self.features_normalized.shape}")
            
            # 验证归一化结果
            min_vals = np.min(self.features_normalized, axis=0)
            max_vals = np.max(self.features_normalized, axis=0)
            
            print(f" 归一化后统计:")
            print(f"   最小值范围: [{min_vals.min():.6f}, {min_vals.max():.6f}]")
            print(f"   最大值范围: [{max_vals.min():.6f}, {max_vals.max():.6f}]")
            
            # 检查是否有超出范围的值
            out_of_range = (self.features_normalized < 0) | (self.features_normalized > 1)
            n_outliers = np.sum(out_of_range)
            if n_outliers == 0:
                print(" ✓ 所有值均在[0,1]范围内")
            else:
                print(f" ⚠️ 警告: 发现 {n_outliers} 个超出[0,1]范围的值")
            
            return True
            
        except Exception as e:
            print(f" Min-Max归一化失败: {e}")
            return False
    
    def _save_normalization_stats(self):
        """保存归一化统计信息"""
        try:
            # 保存归一化前后的统计信息
            original_stats = pd.DataFrame({
                '原始_最小值': self.features_original.min(),
                '原始_最大值': self.features_original.max(),
                '原始_均值': self.features_original.mean(),
                '原始_标准差': self.features_original.std()
            })
            
            normalized_df = pd.DataFrame(self.features_normalized, columns=self.feature_names)
            normalized_stats = pd.DataFrame({
                '归一化_最小值': normalized_df.min(),
                '归一化_最大值': normalized_df.max(),
                '归一化_均值': normalized_df.mean(),
                '归一化_标准差': normalized_df.std()
            })
            
            stats_comparison = pd.concat([original_stats, normalized_stats], axis=1)
            stats_comparison.to_csv(f'{self.output_dir}/特征归一化统计对比.csv', 
                                  encoding='utf-8-sig')
            print(f" 保存特征归一化统计对比: {self.output_dir}/特征归一化统计对比.csv")
            
            # 保存归一化参数
            if hasattr(self.scaler, 'data_min_') and hasattr(self.scaler, 'data_range_'):
                scaler_params = pd.DataFrame({
                    '特征名称': self.feature_names,
                    '原始最小值': self.scaler.data_min_,
                    '原始最大值': self.scaler.data_min_ + self.scaler.data_range_,
                    '数据范围': self.scaler.data_range_
                })
                scaler_params.to_csv(f'{self.output_dir}/MinMax归一化参数.csv', index=False, encoding='utf-8-sig')
                print(f" 保存归一化参数: {self.output_dir}/MinMax归一化参数.csv")
            
        except Exception as e:
            print(f" 保存归一化统计信息失败: {e}")
    
    def _save_normalized_data(self):
        """保存归一化后的数据"""
        try:
            # 创建只包含归一化特征的数据
            normalized_data = pd.DataFrame(self.features_normalized, columns=self.feature_names)
            normalized_data.insert(0, 'Molecule', self.molecule_names)
            
            # 使用指定的文件名
            normalized_data.to_csv(f'{self.output_dir}/Min-Maxdate.csv', index=False, encoding='utf-8-sig')
            print(f" 保存归一化后数据: {self.output_dir}/Min-Maxdate.csv")
            
        except Exception as e:
            print(f" 保存归一化后数据失败: {e}")
    
    def run_normalization(self, file_path):
        """
        运行完整的Min-Max归一化流程
        
        参数:
        file_path: 数据文件路径
        """
        print("=" * 70)
        print(" Min-Max归一化处理")
        print("=" * 70)
        
        # 创建输出目录
        self.create_output_directory()
        
        # 1. 加载数据
        if not self.load_data(file_path):
            return None
        
        # 2. Min-Max归一化
        if not self.apply_minmax_normalization():
            return None
        
        # 3. 保存所有结果
        self._save_normalization_stats()
        self._save_normalized_data()
        
        print("\n" + "=" * 70)
        print(" 归一化处理完成!")
        print(f" 所有结果已保存到: {self.output_dir}")
        print("=" * 70)
        
        return {
            'molecule_names': self.molecule_names,
            'features_normalized': self.features_normalized,
            'output_dir': self.output_dir
        }


# 使用示例
if __name__ == "__main__": 
    # 创建归一化处理器
    normalizer = MinMaxNormalizer(
        random_state=42          # 随机种子
    )
    
    # 运行归一化处理
    file_path = r"C:\Users\25053\Desktop\Uni-Mol聚类所用数据.xlsx"# 请修改为您的文件路径
    results = normalizer.run_normalization(file_path=file_path)
    
    # 验证结果
    if results is not None:
        print("\n" + "=" * 50)
        print(" 归一化结果验证:")
        print("=" * 50)
        print(f" 分子数量: {len(results['molecule_names'])}")
        print(f" 归一化特征形状: {results['features_normalized'].shape}")
        print(f" 归一化数据范围: [{results['features_normalized'].min():.6f}, {results['features_normalized'].max():.6f}]")
        print(f" 输出目录: {results['output_dir']}")