#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data Analysis Agent
Disaster analysis agent based on real image content
"""

import os
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional
from enum import Enum
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
from llm_interface import get_llm_manager

# 定义灾害类型和分析结果类
from enum import Enum
from dataclasses import dataclass
from PIL import Image, ImageStat
import numpy as np
from collections import defaultdict, Counter

class DisasterType(Enum):
    """Disaster type enumeration"""
    EARTHQUAKE = "earthquake"
    FLOOD = "flood"
    FIRE = "fire"
    LANDSLIDE = "landslide"
    TYPHOON = "typhoon"
    DROUGHT = "drought"
    UNKNOWN = "unknown"
    NORMAL = "normal"

class DisasterLevel(Enum):
    """Disaster level enumeration"""
    LEVEL_1 = 1
    LEVEL_2 = 2
    LEVEL_3 = 3
    LEVEL_4 = 4
    LEVEL_5 = 5

@dataclass
class DisasterAnalysisResult:
    """Disaster analysis result data class"""
    disaster_probability: float
    is_affected: bool
    warning_level: str
    data_credibility: float
    confidence_level: float
    evidence_sources: List[str]
    disaster_type: DisasterType
    disaster_level: DisasterLevel
    severity_description: str
    location: str
    terrain_type: str
    affected_area_km2: float
    road_damage_status: str
    analysis_timestamp: str
    image_features: Dict[str, Any]

class RealImageAnalysisAgent:
    """Real image analysis agent based on image features"""
    
    def __init__(self):
        self.agent_id = "RealImageAnalyzer"
        print(f"[{self.agent_id}] Initializing real image analysis agent")
        self.llm_manager = get_llm_manager()
    
    def analyze_image_colors(self, image) -> Dict[str, Any]:
        """Analyze image color features"""
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        stat = ImageStat.Stat(image)
        r_mean, g_mean, b_mean = stat.mean
        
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
    
    def analyze_image_texture(self, image) -> Dict[str, Any]:
        """Analyze image texture features"""
        gray_image = image.convert('L')
        img_array = np.array(gray_image)
        
        texture_std = np.std(img_array)
        grad_x = np.abs(np.diff(img_array, axis=1))
        grad_y = np.abs(np.diff(img_array, axis=0))
        edge_intensity = np.mean(grad_x) + np.mean(grad_y)
        
        kernel_size = 5
        local_vars = []
        h, w = img_array.shape
        for i in range(0, h-kernel_size, kernel_size):
            for j in range(0, w-kernel_size, kernel_size):
                patch = img_array[i:i+kernel_size, j:j+kernel_size]
                local_vars.append(np.var(patch))
        
        local_variance = np.mean(local_vars) if local_vars else 0
        
        features = {
            'texture_complexity': texture_std / 1000.0,
            'edge_intensity': edge_intensity,
            'local_variance': local_variance,
            'smoothness': 1.0 / (1.0 + texture_std / 1000.0)
        }
        
        return features
    
    def detect_disaster_from_features(self, color_features: Dict[str, Any], texture_features: Dict[str, Any]) -> Tuple[DisasterType, float, List[str]]:
        """Detect disaster type based on image features"""
        evidence = {'color_analysis': color_features, 'texture_analysis': texture_features, 'detection_rules': []}
        scores = {}
        
        # 火灾检测逻辑
        if color_features['red_dominance'] > 0.4 and color_features['brightness'] > 0.3:
            scores[DisasterType.FIRE] = scores.get(DisasterType.FIRE, 0.0) + 0.4
            evidence['detection_rules'].append("High red dominance and brightness detected")
        
        if color_features['red_dominance'] > 0.35 and color_features['green_dominance'] > 0.25:
            scores[DisasterType.FIRE] = scores.get(DisasterType.FIRE, 0.0) + 0.3
            evidence['detection_rules'].append("Balanced red and green indicates fire/smoke")
        
        if texture_features['texture_complexity'] > 0.6:
            scores[DisasterType.FIRE] = scores.get(DisasterType.FIRE, 0.0) + 0.25
            evidence['detection_rules'].append("Complex texture patterns suggest smoke/flames")
        
        # 洪水检测逻辑
        if color_features['blue_dominance'] > 0.4:
            scores[DisasterType.FLOOD] = scores.get(DisasterType.FLOOD, 0.0) + 0.5
            evidence['detection_rules'].append("High blue dominance indicates water presence")
        
        if texture_features['smoothness'] > 0.7:
            scores[DisasterType.FLOOD] = scores.get(DisasterType.FLOOD, 0.0) + 0.3
            evidence['detection_rules'].append("Very smooth texture suggests water surface")
        
        # 地震检测逻辑
        if texture_features['edge_intensity'] > 50.0:
            scores[DisasterType.EARTHQUAKE] = scores.get(DisasterType.EARTHQUAKE, 0.0) + 0.4
            evidence['detection_rules'].append("Extremely high edge intensity suggests structural damage")
        
        # 滑坡检测逻辑
        if color_features['red_dominance'] > 0.3 and color_features['green_dominance'] < 0.25:
            scores[DisasterType.LANDSLIDE] = scores.get(DisasterType.LANDSLIDE, 0.0) + 0.35
            evidence['detection_rules'].append("Brown/earth tones detected")
        
        # 正常场景检测
        if color_features['green_dominance'] > 0.4 and color_features['brightness'] > 0.4:
            scores[DisasterType.NORMAL] = scores.get(DisasterType.NORMAL, 0.0) + 0.6
            evidence['detection_rules'].append("High green dominance suggests vegetation")
        
        if not scores:
            return DisasterType.UNKNOWN, 0.0, evidence
        
        selected_type = max(scores.keys(), key=lambda k: scores[k])
        confidence_score = scores[selected_type]
        
        return selected_type, confidence_score, evidence
    
    def calculate_affected_area(self, disaster_type: DisasterType, confidence: float, color_features: Dict[str, Any], texture_features: Dict[str, Any]) -> float:
        """Calculate affected area"""
        base_area = 50.0  # Base area km?
        
        # Adjust based on disaster type
        type_multipliers = {
            DisasterType.FIRE: 1.5,
            DisasterType.FLOOD: 2.0,
            DisasterType.EARTHQUAKE: 1.2,
            DisasterType.LANDSLIDE: 0.8,
            DisasterType.NORMAL: 0.1
        }
        
        area = base_area * type_multipliers.get(disaster_type, 1.0)
        area *= confidence  # Confidence adjustment
        
        return max(area, 0.1)
    
    def _generate_severity_description(self, result: Dict[str, Any]) -> str:
        """Generate disaster severity description using LLM"""
        try:
            prompt = f"""Based on the following image analysis results, generate a concise disaster severity description:
            Disaster type: {result['disaster_type']}
            Disaster probability: {result['disaster_probability']:.2f}
            Confidence level: {result['confidence_level']:.2f}
            Affected area: {result['affected_area_km2']:.1f} km?
            
            Please describe the disaster severity and main characteristics in 1-2 sentences."""
            
            response = self.llm_manager.get_response(prompt)
            return response.strip() if response else "Disaster analysis result based on image features"
        except Exception as e:
            return f"Disaster severity analysis - {result['disaster_type']} (confidence: {result['confidence_level']:.2f})"
    
    def analyze_disaster_from_image(self, image_path: str) -> DisasterAnalysisResult:
        """Analyze disaster situation from image"""
        try:
            image = Image.open(image_path)
            
            # Extract features
            color_features = self.analyze_image_colors(image)
            texture_features = self.analyze_image_texture(image)
            
            # Detect disaster type
            disaster_type, confidence_score, evidence = self.detect_disaster_from_features(
                color_features, texture_features
            )
            
            # Calculate affected area
            affected_area = self.calculate_affected_area(
                disaster_type, confidence_score, color_features, texture_features
            )
            
            # Determine disaster level and warning level
            if confidence_score >= 0.8:
                disaster_level = DisasterLevel.LEVEL_5
                warning_level = "critical"
            elif confidence_score >= 0.6:
                disaster_level = DisasterLevel.LEVEL_4
                warning_level = "high"
            elif confidence_score >= 0.4:
                disaster_level = DisasterLevel.LEVEL_3
                warning_level = "medium"
            elif confidence_score >= 0.2:
                disaster_level = DisasterLevel.LEVEL_2
                warning_level = "low"
            else:
                disaster_level = DisasterLevel.LEVEL_1
                warning_level = "minimal"
            
            # Calculate other metrics
            data_credibility = min(0.9, 0.5 + confidence_score * 0.4)
            confidence_level = confidence_score
            evidence_sources = ["computer_vision_analysis", "color_pattern_detection", "texture_analysis"]
            
            # Build result dictionary for description generation
            result_dict = {
                'disaster_type': disaster_type.value,
                'disaster_probability': confidence_score,
                'confidence_level': confidence_level,
                'affected_area_km2': affected_area
            }
            
            # Generate severity description
            severity_description = self._generate_severity_description(result_dict)
            
            # Determine road damage status
            road_damage_status = "damaged" if disaster_type in [DisasterType.EARTHQUAKE, DisasterType.LANDSLIDE] and confidence_score > 0.5 else "unknown"
            
            return DisasterAnalysisResult(
                disaster_probability=confidence_score,
                is_affected=confidence_score > 0.3,
                warning_level=warning_level,
                data_credibility=data_credibility,
                confidence_level=confidence_level,
                evidence_sources=evidence_sources,
                disaster_type=disaster_type,
                disaster_level=disaster_level,
                severity_description=severity_description,
                location=image_path,
                terrain_type="unknown",
                affected_area_km2=affected_area,
                road_damage_status=road_damage_status,
                analysis_timestamp=datetime.now().isoformat(),
                image_features=evidence
            )
            
        except Exception as e:
            # Return error result
            return DisasterAnalysisResult(
                disaster_probability=0.0,
                is_affected=False,
                warning_level="error",
                data_credibility=0.0,
                confidence_level=0.0,
                evidence_sources=["error_analysis"],
                disaster_type=DisasterType.UNKNOWN,
                disaster_level=DisasterLevel.LEVEL_1,
                severity_description=f"Analysis failed: {str(e)}",
                location=image_path,
                terrain_type="unknown",
                affected_area_km2=0.0,
                road_damage_status="unknown",
                analysis_timestamp=datetime.now().isoformat(),
                image_features={}
            )

class MessageType(Enum):
    """Message types"""
    ANALYSIS_REQUEST = "analysis_request"
    ANALYSIS_RESULT = "analysis_result"
    BATCH_ANALYSIS_REQUEST = "batch_analysis_request"
    BATCH_ANALYSIS_RESULT = "batch_analysis_result"
    STATUS_REQUEST = "status_request"
    STATUS_RESPONSE = "status_response"
    ERROR = "error"

@dataclass
class AgentMessage:
    """Agent message"""
    sender_id: str
    receiver_id: str
    message_type: MessageType
    content: Dict[str, Any]
    timestamp: str
    message_id: str = None
    priority: int = 1
    
    def __post_init__(self):
        if self.message_id is None:
            self.message_id = f"{self.sender_id}_{int(time.time() * 1000)}"

class BaseAgent(ABC):
    """Base agent class"""
    
    def __init__(self, agent_id: str, agent_type: str):
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.status = "active"
        self.capabilities = []
        self.message_history = []
        
    @abstractmethod
    def process_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """Process message"""
        pass
    
    def send_message(self, receiver_id: str, message_type: MessageType, 
                    content: Dict[str, Any], priority: int = 1) -> AgentMessage:
        """Send message"""
        message = AgentMessage(
            sender_id=self.agent_id,
            receiver_id=receiver_id,
            message_type=message_type,
            content=content,
            timestamp=datetime.now().isoformat(),
            priority=priority
        )
        self.message_history.append(message)
        return message
    
    def get_status(self) -> Dict[str, Any]:
        """Get status"""
        return {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "status": self.status,
            "capabilities": self.capabilities,
            "message_count": len(self.message_history)
        }

class DataAnalysisAgent(BaseAgent):
    """Data analysis agent with enhanced computer vision capabilities"""
    
    def __init__(self, agent_id: str = "data_analysis_agent_001"):
        super().__init__(agent_id, "data_analysis")
        self.analysis_engine = RealImageAnalysisAgent()
        self.capabilities = [
            "single_image_analysis",
            "batch_image_analysis",
            "disaster_detection",
            "feature_extraction",
            "color_analysis",
            "texture_analysis",
            "severity_assessment",
            "area_calculation",
            "multi_modal_analysis"
        ]
        self.analysis_history = []
        self.performance_metrics = {
            "total_analyses": 0,
            "successful_analyses": 0,
            "average_processing_time": 0.0,
            "error_count": 0,
            "feature_extraction_count": 0,
            "cv_analysis_count": 0
        }
        
    def process_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """Process message"""
        try:
            if message.message_type == MessageType.ANALYSIS_REQUEST:
                return self._handle_single_analysis(message)
            elif message.message_type == MessageType.BATCH_ANALYSIS_REQUEST:
                return self._handle_batch_analysis(message)
            elif message.message_type == MessageType.STATUS_REQUEST:
                return self._handle_status_request(message)
            else:
                return self._create_error_response(message, "Unsupported message type")
        except Exception as e:
            self.performance_metrics["error_count"] += 1
            return self._create_error_response(message, str(e))
    
    def _handle_single_analysis(self, message: AgentMessage) -> AgentMessage:
        """Handle single image analysis request"""
        start_time = time.time()
        
        try:
            content = message.content
            image_path = content.get('image_path')
            request_id = content.get('request_id', 'unknown')
            
            if not image_path or not os.path.exists(image_path):
                return self._create_error_response(message, "Invalid or missing image path")
            
            # 执行分析
            analysis_result = self.analysis_engine.analyze_disaster_from_image(image_path)
            
            # 记录分析历史
            analysis_record = {
                "timestamp": datetime.now().isoformat(),
                "image_path": image_path,
                "request_id": request_id,
                "result": self._result_to_dict(analysis_result),
                "processing_time": time.time() - start_time
            }
            self.analysis_history.append(analysis_record)
            
            # 更新性能指标
            self._update_performance_metrics(time.time() - start_time, True, True)
            
            # 构建响应
            response_content = {
                "status": "success",
                "request_id": request_id,
                "analysis_result": self._result_to_dict(analysis_result),
                "processing_time": time.time() - start_time,
                "agent_id": self.agent_id
            }
            
            return self.send_message(
                message.sender_id,
                MessageType.ANALYSIS_RESULT,
                response_content,
                priority=message.priority
            )
            
        except Exception as e:
            self._update_performance_metrics(time.time() - start_time, False, False)
            return self._create_error_response(message, str(e))
    
    def _handle_batch_analysis(self, message: AgentMessage) -> AgentMessage:
        """Handle batch analysis request"""
        start_time = time.time()
        
        try:
            content = message.content
            image_paths = content.get('image_paths', [])
            request_id = content.get('request_id', 'batch_unknown')
            
            if not image_paths:
                return self._create_error_response(message, "No image paths provided")
            
            batch_results = []
            successful_count = 0
            
            for i, image_path in enumerate(image_paths):
                try:
                    if os.path.exists(image_path):
                        analysis_result = self.analysis_engine.analyze_disaster_from_image(image_path)
                        
                        result_record = {
                            "image_path": image_path,
                            "image_index": i,
                            "analysis_result": self._result_to_dict(analysis_result),
                            "status": "success"
                        }
                        batch_results.append(result_record)
                        successful_count += 1
                        
                        # 记录到历史
                        analysis_record = {
                            "timestamp": datetime.now().isoformat(),
                            "image_path": image_path,
                            "request_id": f"{request_id}_{i}",
                            "result": asdict(analysis_result),
                            "processing_time": 0  # 批量处理时单个时间不计算
                        }
                        self.analysis_history.append(analysis_record)
                    else:
                        batch_results.append({
                            "image_path": image_path,
                            "image_index": i,
                            "status": "error",
                            "error": "File not found"
                        })
                except Exception as e:
                    batch_results.append({
                        "image_path": image_path,
                        "image_index": i,
                        "status": "error",
                        "error": str(e)
                    })
            
            total_time = time.time() - start_time
            self._update_performance_metrics(total_time, successful_count > 0, True)
            
            # 构建响应
            response_content = {
                "status": "success",
                "request_id": request_id,
                "total_images": len(image_paths),
                "successful_analyses": successful_count,
                "failed_analyses": len(image_paths) - successful_count,
                "batch_results": batch_results,
                "total_processing_time": total_time,
                "agent_id": self.agent_id
            }
            
            return self.send_message(
                message.sender_id,
                MessageType.BATCH_ANALYSIS_RESULT,
                response_content,
                priority=message.priority
            )
            
        except Exception as e:
            self._update_performance_metrics(time.time() - start_time, False, False)
            return self._create_error_response(message, str(e))
    
    def _handle_status_request(self, message: AgentMessage) -> AgentMessage:
        """Handle status request"""
        status_info = self.get_status()
        status_info.update({
            "performance_metrics": self.performance_metrics,
            "recent_analyses": len([r for r in self.analysis_history 
                                  if (datetime.now() - datetime.fromisoformat(r['timestamp'])).seconds < 3600]),
            "analysis_history_size": len(self.analysis_history)
        })
        
        return self.send_message(
            message.sender_id,
            MessageType.STATUS_RESPONSE,
            status_info
        )
    
    def _result_to_dict(self, result: DisasterAnalysisResult) -> Dict[str, Any]:
        """Convert DisasterAnalysisResult to dictionary with enhanced feature data"""
        base_dict = {
            "disaster_probability": result.disaster_probability,
            "is_affected": result.is_affected,
            "warning_level": result.warning_level,
            "data_credibility": result.data_credibility,
            "confidence_level": result.confidence_level,
            "evidence_sources": result.evidence_sources,
            "disaster_type": result.disaster_type.value if hasattr(result.disaster_type, 'value') else str(result.disaster_type),
            "disaster_level": result.disaster_level.value if hasattr(result.disaster_level, 'value') else str(result.disaster_level),
            "severity_description": result.severity_description,
            "location": result.location,
            "terrain_type": result.terrain_type,
            "affected_area_km2": result.affected_area_km2,
            "road_damage_status": result.road_damage_status,
            "analysis_timestamp": result.analysis_timestamp,
            "image_features": result.image_features
        }
        
        # 添加增强的计算机视觉分析数据
        if hasattr(result, 'image_features') and result.image_features:
            features = result.image_features
            
            # 提取颜色分析数据
            if 'color_analysis' in features:
                base_dict['detailed_color_analysis'] = features['color_analysis']
            
            # 提取纹理分析数据
            if 'texture_analysis' in features:
                base_dict['detailed_texture_analysis'] = features['texture_analysis']
            
            # 提取检测规则和证据
            if 'detection_rules' in features:
                base_dict['detection_evidence'] = features['detection_rules']
            
            # 提取灾害得分分布
            if 'disaster_scores' in features:
                base_dict['disaster_type_scores'] = features['disaster_scores']
        
        # 添加分析方法标识
        base_dict['analysis_methods'] = [
            'computer_vision_features',
            'color_pattern_analysis', 
            'texture_pattern_analysis',
            'disaster_type_classification',
            'severity_assessment'
        ]
        
        return base_dict
    
    def _create_error_response(self, original_message: AgentMessage, error_msg: str) -> AgentMessage:
        """Create error response"""
        return self.send_message(
            original_message.sender_id,
            MessageType.ERROR,
            {
                "status": "error",
                "error_message": error_msg,
                "original_request_id": original_message.content.get('request_id', 'unknown'),
                "agent_id": self.agent_id
            },
            priority=3
        )
    
    def _update_performance_metrics(self, processing_time: float, success: bool, has_cv_analysis: bool = True):
        """Update performance metrics with enhanced CV tracking"""
        self.performance_metrics["total_analyses"] += 1
        if success:
            self.performance_metrics["successful_analyses"] += 1
        
        # 更新计算机视觉分析计数
        if has_cv_analysis:
            self.performance_metrics["cv_analysis_count"] += 1
            self.performance_metrics["feature_extraction_count"] += 1
        
        # 更新平均处理时间
        total_time = (self.performance_metrics["average_processing_time"] * 
                     (self.performance_metrics["total_analyses"] - 1) + processing_time)
        self.performance_metrics["average_processing_time"] = total_time / self.performance_metrics["total_analyses"]
        
        # 计算成功率
        self.performance_metrics["success_rate"] = (
            self.performance_metrics["successful_analyses"] / 
            self.performance_metrics["total_analyses"]
        ) if self.performance_metrics["total_analyses"] > 0 else 0.0
    
    def get_analysis_statistics(self) -> Dict[str, Any]:
        """Get analysis statistics"""
        if not self.analysis_history:
            return {"total_analyses": 0}
        
        # 统计灾害类型分布
        disaster_types = {}
        high_risk_count = 0
        total_affected_area = 0
        
        for record in self.analysis_history:
            result = record['result']
            disaster_type = result['disaster_type']
            disaster_types[disaster_type] = disaster_types.get(disaster_type, 0) + 1
            total_affected_area += result['affected_area_km2']
            
            if result['disaster_probability'] > 0.7:
                high_risk_count += 1
        
        return {
            "total_analyses": len(self.analysis_history),
            "disaster_type_distribution": disaster_types,
            "high_risk_detections": high_risk_count,
            "total_affected_area_km2": total_affected_area,
            "average_affected_area": total_affected_area / len(self.analysis_history),
            "performance_metrics": self.performance_metrics
        }
    
    def analyze_folder(self, folder_path: str, requester_id: str) -> AgentMessage:
        """Analyze all images in folder"""
        if not os.path.exists(folder_path):
            return self._create_error_response(
                AgentMessage(requester_id, self.agent_id, MessageType.BATCH_ANALYSIS_REQUEST, {}, 
                           datetime.now().isoformat()),
                "Folder not found"
            )
        
        # 获取文件夹中的所有图片
        image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
        image_paths = []
        
        for file in os.listdir(folder_path):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_paths.append(os.path.join(folder_path, file))
        
        if not image_paths:
            return self._create_error_response(
                AgentMessage(requester_id, self.agent_id, MessageType.BATCH_ANALYSIS_REQUEST, {}, 
                           datetime.now().isoformat()),
                "No images found in folder"
            )
        
        # 创建批量分析请求
        batch_request = AgentMessage(
            sender_id=requester_id,
            receiver_id=self.agent_id,
            message_type=MessageType.BATCH_ANALYSIS_REQUEST,
            content={
                "image_paths": image_paths,
                "request_id": f"folder_analysis_{int(time.time())}",
                "folder_path": folder_path
            },
            timestamp=datetime.now().isoformat()
        )
        
        return self.process_message(batch_request)
    
    def analyze_image_features(self, image_path: str) -> Dict[str, Any]:
        """Extract detailed image features using computer vision"""
        try:
            from PIL import Image
            
            with Image.open(image_path) as img:
                # 获取颜色特征
                color_features = self.analysis_engine.analyze_image_colors(img)
                
                # 获取纹理特征
                texture_features = self.analysis_engine.analyze_image_texture(img)
                
                # 检测灾害类型和置信度
                disaster_type, confidence, evidence = self.analysis_engine.detect_disaster_from_features(
                    color_features, texture_features
                )
                
                # 更新性能指标
                self.performance_metrics["feature_extraction_count"] += 1
                self.performance_metrics["cv_analysis_count"] += 1
                
                return {
                    "image_path": image_path,
                    "color_features": color_features,
                    "texture_features": texture_features,
                    "disaster_detection": {
                        "type": disaster_type.value,
                        "confidence": confidence,
                        "evidence": evidence
                    },
                    "analysis_timestamp": datetime.now().isoformat()
                }
                
        except Exception as e:
            self.performance_metrics["error_count"] += 1
            return {
                "image_path": image_path,
                "error": str(e),
                "analysis_timestamp": datetime.now().isoformat()
            }
    
    def compare_analysis_methods(self, image_path: str) -> Dict[str, Any]:
        """Compare different analysis methods for the same image"""
        try:
            # 完整的灾害分析
            full_analysis = self.analysis_engine.analyze_disaster_from_image(image_path)
            
            # 仅特征提取
            feature_analysis = self.analyze_image_features(image_path)
            
            return {
                "image_path": image_path,
                "full_disaster_analysis": self._result_to_dict(full_analysis),
                "feature_only_analysis": feature_analysis,
                "comparison_timestamp": datetime.now().isoformat(),
                "methods_compared": ["full_disaster_analysis", "computer_vision_features"]
            }
            
        except Exception as e:
            return {
                "image_path": image_path,
                "error": str(e),
                "comparison_timestamp": datetime.now().isoformat()
            }
    
    def get_enhanced_statistics(self) -> Dict[str, Any]:
        """Get enhanced statistics including computer vision metrics"""
        base_stats = self.get_analysis_statistics()
        
        # 添加计算机视觉相关统计
        cv_stats = {
            "computer_vision_analyses": self.performance_metrics.get("cv_analysis_count", 0),
            "feature_extractions": self.performance_metrics.get("feature_extraction_count", 0),
            "success_rate": (
                self.performance_metrics["successful_analyses"] / 
                max(self.performance_metrics["total_analyses"], 1)
            ) * 100,
            "error_rate": (
                self.performance_metrics["error_count"] / 
                max(self.performance_metrics["total_analyses"], 1)
            ) * 100
        }
        
        base_stats.update(cv_stats)
        return base_stats

if __name__ == "__main__":
    # Test data analysis agent
    print("=== Enhanced Data Analysis Agent Test ===")
    
    agent = DataAnalysisAgent()
    print(f"Agent initialized: {agent.agent_id}")
    print(f"Capabilities: {agent.capabilities}")
    
    # Display statistics
    print("\n=== Enhanced Analysis Statistics ===")
    stats = agent.get_enhanced_statistics()
    print(json.dumps(stats, indent=2, ensure_ascii=False))