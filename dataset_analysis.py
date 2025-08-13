#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集图片分析脚本
多模态应急减灾智能体系统 - 基于真实图片内容分析
"""

import os
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from PIL import Image, ImageStat
from collections import defaultdict, Counter
from enum import Enum
from dataclasses import dataclass, asdict
from llm_interface import get_llm_manager

# 灾害类型枚举
class DisasterType(Enum):
    EARTHQUAKE = "earthquake"
    FLOOD = "flood"
    FIRE = "fire"
    LANDSLIDE = "landslide"
    TYPHOON = "typhoon"
    DROUGHT = "drought"
    UNKNOWN = "unknown"
    NORMAL = "normal"

# 灾害等级枚举
class DisasterLevel(Enum):
    LEVEL_1 = 1  # 轻微
    LEVEL_2 = 2  # 一般
    LEVEL_3 = 3  # 较重
    LEVEL_4 = 4  # 严重
    LEVEL_5 = 5  # 特别严重

# 分析结果数据类
class DisasterAnalysisResult:
    def __init__(self, disaster_probability: float, is_affected: bool, warning_level: str,
                 data_credibility: float, confidence_level: str, evidence_sources: List[str],
                 disaster_type: DisasterType, disaster_level: DisasterLevel,
                 severity_description: str, location: str, terrain_type: str,
                 affected_area_km2: float, road_damage_status: str,
                 analysis_timestamp: str, image_features: Dict[str, Any]):
        self.disaster_probability = disaster_probability
        self.is_affected = is_affected
        self.warning_level = warning_level
        self.data_credibility = data_credibility
        self.confidence_level = confidence_level
        self.evidence_sources = evidence_sources
        self.disaster_type = disaster_type
        self.disaster_level = disaster_level
        self.severity_description = severity_description
        self.location = location
        self.terrain_type = terrain_type
        self.affected_area_km2 = affected_area_km2
        self.road_damage_status = road_damage_status
        self.analysis_timestamp = analysis_timestamp
        self.image_features = image_features

class RealImageAnalysisAgent:
    """基于真实图片特征的分析智能体"""
    
    def __init__(self):
        self.agent_id = "RealImageAnalyzer"
        print(f"[{self.agent_id}] 初始化基于真实图片分析的智能体")
        self.llm_manager = get_llm_manager()
    
    def analyze_image_colors(self, image: Image.Image) -> Dict[str, float]:
        """分析图片颜色特征"""
        # 转换为RGB模式
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # 计算颜色统计
        stat = ImageStat.Stat(image)
        
        # 获取RGB均值
        r_mean, g_mean, b_mean = stat.mean
        
        # 计算颜色特征
        features = {
            'red_intensity': r_mean / 255.0,
            'green_intensity': g_mean / 255.0,
            'blue_intensity': b_mean / 255.0,
            'brightness': (r_mean + g_mean + b_mean) / (3 * 255.0),
            'red_dominance': r_mean / (r_mean + g_mean + b_mean + 1e-6),
            'green_dominance': g_mean / (r_mean + g_mean + b_mean + 1e-6),
            'blue_dominance': b_mean / (r_mean + g_mean + b_mean + 1e-6)
        }
        
        return features
    
    def analyze_image_texture(self, image: Image.Image) -> Dict[str, float]:
        """分析图片纹理特征"""
        # 转换为灰度图
        gray_image = image.convert('L')
        img_array = np.array(gray_image)
        
        # 计算纹理特征
        # 标准差 - 反映纹理复杂度
        texture_std = np.std(img_array)
        
        # 边缘检测 - 简单的梯度计算
        grad_x = np.abs(np.diff(img_array, axis=1))
        grad_y = np.abs(np.diff(img_array, axis=0))
        edge_intensity = np.mean(grad_x) + np.mean(grad_y)
        
        # 局部方差 - 反映纹理变化
        kernel_size = 5
        local_vars = []
        h, w = img_array.shape
        for i in range(0, h-kernel_size, kernel_size):
            for j in range(0, w-kernel_size, kernel_size):
                patch = img_array[i:i+kernel_size, j:j+kernel_size]
                local_vars.append(np.var(patch))
        
        local_variance = np.mean(local_vars) if local_vars else 0
        
        return {
            'texture_complexity': texture_std / 255.0,
            'edge_intensity': edge_intensity / 255.0,
            'local_variance': local_variance / (255.0 * 255.0),
            'smoothness': 1.0 / (1.0 + texture_std / 255.0)
        }
    
    def detect_disaster_from_features(self, color_features: Dict[str, float], 
                                    texture_features: Dict[str, float]) -> Tuple[DisasterType, float, Dict[str, Any]]:
        """基于图片特征检测灾害类型"""
        
        evidence = {
            'color_analysis': color_features,
            'texture_analysis': texture_features,
            'detection_rules': []
        }
        
        # 火灾检测 - 红色和橙色占主导，高亮度
        fire_score = 0.0
        if color_features['red_dominance'] > 0.32 and color_features['brightness'] > 0.45:
            fire_score += 0.5
            evidence['detection_rules'].append('High red dominance and brightness detected')
        
        if color_features['red_intensity'] > 0.45 and color_features['green_intensity'] > 0.45:
            fire_score += 0.4
            evidence['detection_rules'].append('Balanced red and green indicates fire/smoke')
        
        if texture_features['texture_complexity'] > 0.11:  # 烟雾和火焰的复杂纹理
            fire_score += 0.4
            evidence['detection_rules'].append('Complex texture patterns suggest smoke/flames')
        
        # 额外的火灾特征检测
        if (color_features['red_intensity'] > 0.4 and 
            color_features['green_intensity'] > 0.4 and 
            color_features['blue_intensity'] > 0.4):  # 烟雾的灰色特征
            fire_score += 0.3
            evidence['detection_rules'].append('Smoke-like gray tones detected')
        
        # 洪水检测 - 蓝色占主导，相对平滑的纹理
        flood_score = 0.0
        if color_features['blue_dominance'] > 0.35 and color_features['blue_intensity'] > 0.3:
            flood_score += 0.5
            evidence['detection_rules'].append('High blue dominance indicates water presence')
        
        if texture_features['smoothness'] > 0.85:  # 水面相对平滑
            flood_score += 0.4
            evidence['detection_rules'].append('Very smooth texture suggests water surface')
        
        if color_features['brightness'] < 0.35:  # 洪水场景通常较暗
            flood_score += 0.3
            evidence['detection_rules'].append('Low brightness consistent with flood conditions')
        
        # 地震检测 - 极高纹理复杂度，灰尘（低饱和度）
        earthquake_score = 0.0
        if texture_features['edge_intensity'] > 0.95:  # 建筑物倒塌产生极大量边缘
            earthquake_score += 0.5
            evidence['detection_rules'].append('Extremely high edge intensity suggests structural damage')
        
        color_variance = np.var([color_features['red_intensity'], 
                               color_features['green_intensity'], 
                               color_features['blue_intensity']])
        if color_variance < 0.005:  # 灰尘导致颜色趋于灰色
            earthquake_score += 0.4
            evidence['detection_rules'].append('Very low color variance suggests dust/debris')
        
        if texture_features['local_variance'] > 0.005:  # 碎石和废墟的不规则纹理
            earthquake_score += 0.3
            evidence['detection_rules'].append('High local variance indicates debris/rubble')
        
        # 滑坡检测 - 棕色/土色占主导，不规则纹理
        landslide_score = 0.0
        # 棕色检测：红色和绿色相近，蓝色较低
        if (abs(color_features['red_intensity'] - color_features['green_intensity']) < 0.15 and 
            color_features['blue_intensity'] < color_features['red_intensity'] * 0.7):
            landslide_score += 0.5
            evidence['detection_rules'].append('Brown/earth tones detected')
        
        if texture_features['texture_complexity'] > 0.2 and texture_features['edge_intensity'] > 0.7:
            landslide_score += 0.4
            evidence['detection_rules'].append('Irregular terrain texture patterns')
        
        if color_features['brightness'] < 0.4:  # 土石流通常较暗
            landslide_score += 0.3
            evidence['detection_rules'].append('Moderate to low brightness')
        
        # 正常场景检测 - 绿色占主导，适中的纹理复杂度
        normal_score = 0.0
        if color_features['green_dominance'] > 0.38 and color_features['green_intensity'] > 0.4:
            normal_score += 0.6
            evidence['detection_rules'].append('High green dominance suggests vegetation')
        
        if 0.08 < texture_features['texture_complexity'] < 0.2:  # 适中的纹理复杂度
            normal_score += 0.4
            evidence['detection_rules'].append('Moderate texture complexity')
        
        if 0.35 < color_features['brightness'] < 0.7:  # 正常的亮度范围
            normal_score += 0.3
            evidence['detection_rules'].append('Normal brightness levels')
        
        # 确定最高得分的灾害类型
        scores = {
            DisasterType.FIRE: fire_score,
            DisasterType.FLOOD: flood_score,
            DisasterType.EARTHQUAKE: earthquake_score,
            DisasterType.LANDSLIDE: landslide_score,
            DisasterType.NORMAL: normal_score
        }
        
        best_type = max(scores.keys(), key=lambda k: scores[k])
        best_score = scores[best_type]
        
        # 如果所有得分都很低，标记为未知
        if best_score < 0.3:
            best_type = DisasterType.UNKNOWN
            best_score = 0.2
        
        evidence['disaster_scores'] = {k.value: v for k, v in scores.items()}
        evidence['selected_type'] = best_type.value
        evidence['confidence_score'] = best_score
        
        return best_type, best_score, evidence
    
    def calculate_affected_area(self, disaster_type: DisasterType, confidence: float, 
                              image_features: Dict[str, Any]) -> float:
        """基于灾害类型和置信度计算受影响面积"""
        
        # 基础面积计算
        base_areas = {
            DisasterType.FIRE: 25.0,
            DisasterType.FLOOD: 18.0,
            DisasterType.EARTHQUAKE: 12.0,
            DisasterType.LANDSLIDE: 8.0,
            DisasterType.TYPHOON: 50.0,
            DisasterType.DROUGHT: 100.0,
            DisasterType.NORMAL: 0.5,
            DisasterType.UNKNOWN: 2.0
        }
        
        base_area = base_areas.get(disaster_type, 5.0)
        
        # 根据置信度调整面积
        confidence_multiplier = 0.5 + (confidence * 1.5)  # 0.5 到 2.0 的范围
        
        # 根据图像特征进一步调整
        feature_multiplier = 1.0
        
        if 'color_analysis' in image_features:
            color_features = image_features['color_analysis']
            
            # 高亮度可能表示更严重的火灾
            if disaster_type == DisasterType.FIRE and color_features['brightness'] > 0.8:
                feature_multiplier *= 1.5
            
            # 低亮度的洪水可能影响更大区域
            if disaster_type == DisasterType.FLOOD and color_features['brightness'] < 0.3:
                feature_multiplier *= 1.3
        
        if 'texture_analysis' in image_features:
            texture_features = image_features['texture_analysis']
            
            # 高纹理复杂度可能表示更严重的破坏
            if texture_features['texture_complexity'] > 0.7:
                feature_multiplier *= 1.2
        
        final_area = base_area * confidence_multiplier * feature_multiplier
        
        # 确保面积在合理范围内
        return max(0.1, min(final_area, 500.0))
    
    def _generate_severity_description(self, disaster_type: DisasterType, confidence: float, 
                                     color_features: Dict[str, float], texture_features: Dict[str, float],
                                     evidence: Dict[str, Any]) -> str:
        """使用LLM生成严重程度描述"""
        try:
            # 构建提示词
            prompt = f"""基于图像分析结果，生成灾害严重程度描述。

灾害类型: {disaster_type.value}
置信度: {confidence:.1%}

颜色特征:
- 红色强度: {color_features['red_intensity']:.2f}
- 绿色强度: {color_features['green_intensity']:.2f}
- 蓝色强度: {color_features['blue_intensity']:.2f}
- 亮度: {color_features['brightness']:.2f}

纹理特征:
- 纹理复杂度: {texture_features['texture_complexity']:.2f}
- 边缘强度: {texture_features['edge_intensity']:.2f}
- 平滑度: {texture_features['smoothness']:.2f}

检测规则: {', '.join(evidence.get('detection_rules', []))}

请生成一个简洁的中文描述，说明检测到的灾害类型和严重程度。"""
            
            # 构建上下文信息
            context = {
                "disaster_type": disaster_type.value,
                "confidence": confidence,
                "color_features": color_features,
                "texture_features": texture_features,
                "evidence": evidence
            }
            
            response = self.llm_manager.generate_analysis_summary(context)
            return response.strip() if response else f"{disaster_type.value.title()}检测，置信度{confidence:.1%}"
            
        except Exception as e:
            print(f"LLM生成描述失败: {e}")
            return f"{disaster_type.value.title()}检测，置信度{confidence:.1%}，基于视觉分析"
    
    def analyze_disaster_from_image(self, image_path: str) -> DisasterAnalysisResult:
        """从图片文件分析灾害情况"""
        try:
            # 加载图片
            with Image.open(image_path) as img:
                # 分析颜色特征
                color_features = self.analyze_image_colors(img)
                
                # 分析纹理特征
                texture_features = self.analyze_image_texture(img)
                
                # 检测灾害类型
                disaster_type, confidence, evidence = self.detect_disaster_from_features(
                    color_features, texture_features
                )
                
                # 计算受影响面积
                affected_area = self.calculate_affected_area(
                    disaster_type, confidence, {
                        'color_analysis': color_features,
                        'texture_analysis': texture_features
                    }
                )
                
                # 确定灾害等级和预警级别
                if confidence >= 0.8:
                    disaster_level = DisasterLevel.LEVEL_5 if disaster_type != DisasterType.NORMAL else DisasterLevel.LEVEL_1
                    warning_level = "red" if disaster_type != DisasterType.NORMAL else "green"
                elif confidence >= 0.6:
                    disaster_level = DisasterLevel.LEVEL_4 if disaster_type != DisasterType.NORMAL else DisasterLevel.LEVEL_1
                    warning_level = "orange" if disaster_type != DisasterType.NORMAL else "green"
                elif confidence >= 0.4:
                    disaster_level = DisasterLevel.LEVEL_3 if disaster_type != DisasterType.NORMAL else DisasterLevel.LEVEL_1
                    warning_level = "yellow" if disaster_type != DisasterType.NORMAL else "green"
                else:
                    disaster_level = DisasterLevel.LEVEL_2 if disaster_type != DisasterType.NORMAL else DisasterLevel.LEVEL_1
                    warning_level = "yellow" if disaster_type != DisasterType.NORMAL else "green"
                
                # 数据可信度基于分析方法的可靠性
                data_credibility = 0.7 + (confidence * 0.25)  # 0.7 到 0.95 的范围
                
                # 置信水平
                confidence_level = "high" if confidence > 0.7 else "medium" if confidence > 0.4 else "low"
                
                # 证据来源
                evidence_sources = [
                    "Real image color analysis",
                    "Texture pattern recognition", 
                    "Computer vision feature extraction"
                ]
                
                # 使用LLM生成严重程度描述
                severity_description = self._generate_severity_description(
                    disaster_type, confidence, color_features, texture_features, evidence
                )
                
                # 道路损坏状态
                if disaster_type in [DisasterType.EARTHQUAKE, DisasterType.LANDSLIDE] and confidence > 0.6:
                    road_damage_status = "severely_damaged"
                elif disaster_type == DisasterType.FLOOD and confidence > 0.5:
                    road_damage_status = "partially_damaged"
                elif disaster_type == DisasterType.FIRE and confidence > 0.7:
                    road_damage_status = "impassable"
                else:
                    road_damage_status = "intact"
                
                return DisasterAnalysisResult(
                    disaster_probability=confidence,
                    is_affected=disaster_type != DisasterType.NORMAL and confidence > 0.3,
                    warning_level=warning_level,
                    data_credibility=data_credibility,
                    confidence_level=confidence_level,
                    evidence_sources=evidence_sources,
                    disaster_type=disaster_type,
                    disaster_level=disaster_level,
                    severity_description=severity_description,
                    location=f"Location extracted from {os.path.basename(image_path)}",
                    terrain_type="Analyzed from image content",
                    affected_area_km2=affected_area,
                    road_damage_status=road_damage_status,
                    analysis_timestamp=datetime.now().isoformat(),
                    image_features=evidence
                )
                
        except Exception as e:
            print(f"分析图片时出错 {image_path}: {e}")
            # 返回默认的未知结果
            return DisasterAnalysisResult(
                disaster_probability=0.0,
                is_affected=False,
                warning_level="green",
                data_credibility=0.1,
                confidence_level="low",
                evidence_sources=["Analysis failed"],
                disaster_type=DisasterType.UNKNOWN,
                disaster_level=DisasterLevel.LEVEL_1,
                severity_description="Analysis failed due to technical error",
                location="Unknown",
                terrain_type="Unknown",
                affected_area_km2=0.0,
                road_damage_status="unknown",
                analysis_timestamp=datetime.now().isoformat(),
                image_features={'error': str(e)}
            )