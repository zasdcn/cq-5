#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据分析智能体
基于真实图片内容的灾害分析智能体
"""

import os
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from PIL import Image, ImageStat
from enum import Enum
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod

# 导入原有的分析功能
from dataset_analysis import RealImageAnalysisAgent, DisasterType, DisasterLevel, DisasterAnalysisResult

class MessageType(Enum):
    """消息类型"""
    ANALYSIS_REQUEST = "analysis_request"
    ANALYSIS_RESULT = "analysis_result"
    BATCH_ANALYSIS_REQUEST = "batch_analysis_request"
    BATCH_ANALYSIS_RESULT = "batch_analysis_result"
    STATUS_REQUEST = "status_request"
    STATUS_RESPONSE = "status_response"
    ERROR = "error"

@dataclass
class AgentMessage:
    """智能体消息"""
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
    """智能体基类"""
    
    def __init__(self, agent_id: str, agent_type: str):
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.status = "active"
        self.capabilities = []
        self.message_history = []
        
    @abstractmethod
    def process_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """处理消息"""
        pass
    
    def send_message(self, receiver_id: str, message_type: MessageType, 
                    content: Dict[str, Any], priority: int = 1) -> AgentMessage:
        """发送消息"""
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
        """获取状态"""
        return {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "status": self.status,
            "capabilities": self.capabilities,
            "message_count": len(self.message_history)
        }

class DataAnalysisAgent(BaseAgent):
    """数据分析智能体"""
    
    def __init__(self, agent_id: str = "data_analysis_agent_001"):
        super().__init__(agent_id, "data_analysis")
        self.analysis_engine = RealImageAnalysisAgent()
        self.capabilities = [
            "single_image_analysis",
            "batch_image_analysis",
            "disaster_detection",
            "feature_extraction"
        ]
        self.analysis_history = []
        self.performance_metrics = {
            "total_analyses": 0,
            "successful_analyses": 0,
            "average_processing_time": 0.0,
            "error_count": 0
        }
        
    def process_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """处理消息"""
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
        """处理单张图片分析请求"""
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
            self._update_performance_metrics(time.time() - start_time, True)
            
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
            self._update_performance_metrics(time.time() - start_time, False)
            return self._create_error_response(message, str(e))
    
    def _handle_batch_analysis(self, message: AgentMessage) -> AgentMessage:
        """处理批量分析请求"""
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
            self._update_performance_metrics(total_time, successful_count > 0)
            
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
            self._update_performance_metrics(time.time() - start_time, False)
            return self._create_error_response(message, str(e))
    
    def _handle_status_request(self, message: AgentMessage) -> AgentMessage:
        """处理状态请求"""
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
        """将DisasterAnalysisResult转换为字典"""
        return {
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
    
    def _create_error_response(self, original_message: AgentMessage, error_msg: str) -> AgentMessage:
        """创建错误响应"""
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
    
    def _update_performance_metrics(self, processing_time: float, success: bool):
        """更新性能指标"""
        self.performance_metrics["total_analyses"] += 1
        if success:
            self.performance_metrics["successful_analyses"] += 1
        
        # 更新平均处理时间
        total_time = (self.performance_metrics["average_processing_time"] * 
                     (self.performance_metrics["total_analyses"] - 1) + processing_time)
        self.performance_metrics["average_processing_time"] = total_time / self.performance_metrics["total_analyses"]
    
    def get_analysis_statistics(self) -> Dict[str, Any]:
        """获取分析统计信息"""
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
        """分析文件夹中的所有图片"""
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

if __name__ == "__main__":
    # 测试数据分析智能体
    print("=== 数据分析智能体测试 ===")
    
    agent = DataAnalysisAgent()
    
    # 测试单张图片分析
    test_image = "C:\\Users\\asder\\Desktop\\CQ-05\\数据集\\1\\1_19_18.png"
    
    if os.path.exists(test_image):
        print("\n测试单张图片分析...")
        
        request = AgentMessage(
            sender_id="test_client",
            receiver_id=agent.agent_id,
            message_type=MessageType.ANALYSIS_REQUEST,
            content={
                "image_path": test_image,
                "request_id": "test_001"
            },
            timestamp=datetime.now().isoformat()
        )
        
        response = agent.process_message(request)
        if response:
            print(f"分析结果: {response.content['status']}")
            if response.content['status'] == 'success':
                result = response.content['analysis_result']
                print(f"灾害类型: {result['disaster_type']}")
                print(f"概率: {result['disaster_probability']:.2f}")
                print(f"影响面积: {result['affected_area_km2']:.1f} km²")
    
    # 测试文件夹分析
    test_folder = "C:\\Users\\asder\\Desktop\\CQ-05\\数据集\\1"
    if os.path.exists(test_folder):
        print("\n测试文件夹分析...")
        folder_response = agent.analyze_folder(test_folder, "test_client")
        if folder_response and folder_response.content['status'] == 'success':
            print(f"文件夹分析完成: {folder_response.content['successful_analyses']} 张图片")
    
    # 显示统计信息
    print("\n=== 分析统计 ===")
    stats = agent.get_analysis_statistics()
    print(json.dumps(stats, indent=2, ensure_ascii=False))