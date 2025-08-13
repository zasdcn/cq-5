#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据融合智能体
负责汇总和融合同一文件夹中的图片分析结果
"""

import os
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from collections import defaultdict, Counter
from dataclasses import dataclass, asdict
from enum import Enum

# 导入智能体基础类
from data_analysis_agent import BaseAgent, AgentMessage, MessageType
from llm_interface import get_llm_manager

class FusionType(Enum):
    """融合类型"""
    FOLDER_SUMMARY = "folder_summary"
    REGIONAL_ANALYSIS = "regional_analysis"
    TEMPORAL_ANALYSIS = "temporal_analysis"
    RISK_ASSESSMENT = "risk_assessment"

@dataclass
class FusionResult:
    """融合结果"""
    fusion_id: str
    fusion_type: FusionType
    source_folder: str
    total_images: int
    analyzed_images: int
    fusion_timestamp: str
    
    # 灾害统计
    disaster_distribution: Dict[str, int]
    high_risk_images: int
    total_affected_area: float
    average_disaster_probability: float
    
    # 区域风险评估
    overall_risk_level: str
    dominant_disaster_type: str
    risk_score: float
    
    # 详细分析
    image_analysis_summary: List[Dict[str, Any]]
    spatial_distribution: Dict[str, Any]
    recommendations: List[str]
    
    # 融合质量指标
    data_completeness: float
    confidence_score: float
    fusion_quality: str

class DataFusionAgent(BaseAgent):
    """数据融合智能体"""
    
    def __init__(self, agent_id: str = "data_fusion_agent_001"):
        super().__init__(agent_id, "data_fusion")
        self.capabilities = [
            "folder_data_fusion",
            "risk_assessment",
            "spatial_analysis",
            "trend_analysis",
            "report_generation"
        ]
        self.fusion_history = []
        self.fusion_rules = self._initialize_fusion_rules()
        self.risk_thresholds = {
            "low": 0.3,
            "medium": 0.6,
            "high": 0.8,
            "critical": 0.9
        }
        
    def _initialize_fusion_rules(self) -> Dict[str, Any]:
        """初始化融合规则"""
        return {
            "disaster_priority": {
                "fire": 5,
                "flood": 4,
                "earthquake": 5,
                "landslide": 3,
                "normal": 1
            },
            "area_weight": 0.3,
            "probability_weight": 0.4,
            "frequency_weight": 0.3,
            "min_confidence_threshold": 0.5
        }
    
    def process_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """处理消息"""
        try:
            if message.message_type == MessageType.BATCH_ANALYSIS_RESULT:
                return self._handle_batch_fusion(message)
            elif message.message_type == MessageType.STATUS_REQUEST:
                return self._handle_status_request(message)
            else:
                return self._create_error_response(message, "Unsupported message type")
        except Exception as e:
            return self._create_error_response(message, str(e))
    
    def _handle_batch_fusion(self, message: AgentMessage) -> AgentMessage:
        """处理批量分析结果的融合"""
        start_time = time.time()
        
        try:
            content = message.content
            batch_results = content.get('batch_results', [])
            request_id = content.get('request_id', 'unknown')
            folder_path = content.get('folder_path', 'unknown')
            
            if not batch_results:
                return self._create_error_response(message, "No batch results to fuse")
            
            # 执行数据融合
            fusion_result = self._perform_data_fusion(batch_results, folder_path, request_id)
            
            # 记录融合历史
            fusion_record = {
                "timestamp": datetime.now().isoformat(),
                "request_id": request_id,
                "folder_path": folder_path,
                "fusion_result": asdict(fusion_result),
                "processing_time": time.time() - start_time
            }
            self.fusion_history.append(fusion_record)
            
            # 构建响应
            response_content = {
                "status": "success",
                "request_id": request_id,
                "fusion_result": asdict(fusion_result),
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
            return self._create_error_response(message, str(e))
    
    def _perform_data_fusion(self, batch_results: List[Dict], folder_path: str, request_id: str) -> FusionResult:
        """执行数据融合 - 仅负责数据汇总"""
        # 过滤成功的分析结果
        successful_results = [r for r in batch_results if r.get('status') == 'success']
        
        if not successful_results:
            raise ValueError("No successful analysis results to fuse")
        
        # 提取分析数据
        analysis_data = [r['analysis_result'] for r in successful_results]
        
        # 统计灾害类型分布
        disaster_types = [data['disaster_type'] for data in analysis_data]
        disaster_distribution = dict(Counter(disaster_types))
        
        # 计算基础统计指标
        probabilities = [data['disaster_probability'] for data in analysis_data]
        affected_areas = [data['affected_area_km2'] for data in analysis_data]
        
        high_risk_count = sum(1 for p in probabilities if p > self.risk_thresholds['high'])
        total_affected_area = sum(affected_areas)
        avg_probability = np.mean(probabilities)
        
        # 确定主导灾害类型
        dominant_disaster = max(disaster_distribution.items(), key=lambda x: x[1])[0]
        
        # 计算数据质量指标
        data_completeness = len(successful_results) / len(batch_results)
        confidence_score = self._calculate_confidence_score(analysis_data)
        fusion_quality = self._assess_fusion_quality(data_completeness, confidence_score)
        
        # 创建融合结果 - 仅包含数据汇总，不包含风险评估
        fusion_result = FusionResult(
            fusion_id=f"fusion_{request_id}_{int(time.time())}",
            fusion_type=FusionType.FOLDER_SUMMARY,
            source_folder=folder_path,
            total_images=len(batch_results),
            analyzed_images=len(successful_results),
            fusion_timestamp=datetime.now().isoformat(),
            
            disaster_distribution=disaster_distribution,
            high_risk_images=high_risk_count,
            total_affected_area=total_affected_area,
            average_disaster_probability=avg_probability,
            
            # 移除风险评估相关字段，仅保留基础统计
            overall_risk_level="pending_assessment",  # 标记为待评估
            dominant_disaster_type=dominant_disaster,
            risk_score=0.0,  # 不计算风险评分
            
            image_analysis_summary=self._create_analysis_summary(successful_results),
            spatial_distribution={},  # 简化空间分布
            recommendations=[],  # 不生成建议
            
            data_completeness=data_completeness,
            confidence_score=confidence_score,
            fusion_quality=fusion_quality
        )
        
        return fusion_result
    
    def _calculate_risk_score(self, analysis_data: List[Dict], disaster_distribution: Dict[str, int]) -> float:
        """计算风险评分"""
        total_score = 0.0
        total_weight = 0.0
        
        for data in analysis_data:
            disaster_type = data['disaster_type']
            probability = data['disaster_probability']
            area = data['affected_area_km2']
            
            # 获取灾害优先级权重
            priority_weight = self.fusion_rules['disaster_priority'].get(disaster_type, 1)
            
            # 计算单个图片的风险评分
            image_score = (
                probability * self.fusion_rules['probability_weight'] +
                min(area / 100, 1.0) * self.fusion_rules['area_weight'] +
                priority_weight / 5.0 * 0.3
            )
            
            total_score += image_score * priority_weight
            total_weight += priority_weight
        
        return total_score / total_weight if total_weight > 0 else 0.0
    
    def _determine_risk_level(self, risk_score: float) -> str:
        """确定风险等级"""
        if risk_score >= self.risk_thresholds['critical']:
            return "critical"
        elif risk_score >= self.risk_thresholds['high']:
            return "high"
        elif risk_score >= self.risk_thresholds['medium']:
            return "medium"
        else:
            return "low"
    
    def _analyze_spatial_distribution(self, successful_results: List[Dict]) -> Dict[str, Any]:
        """分析空间分布"""
        # 简化的空间分析，基于文件名模式
        spatial_data = {
            "total_locations": len(successful_results),
            "disaster_hotspots": [],
            "coverage_analysis": {}
        }
        
        # 按灾害类型分组分析
        disaster_locations = defaultdict(list)
        for result in successful_results:
            analysis = result['analysis_result']
            if analysis['disaster_probability'] > 0.5:
                disaster_locations[analysis['disaster_type']].append({
                    "image_path": result['image_path'],
                    "probability": analysis['disaster_probability'],
                    "area": analysis['affected_area_km2']
                })
        
        # 识别热点区域
        for disaster_type, locations in disaster_locations.items():
            if len(locations) >= 2:  # 至少2个位置才算热点
                hotspot = {
                    "disaster_type": disaster_type,
                    "location_count": len(locations),
                    "average_probability": np.mean([loc['probability'] for loc in locations]),
                    "total_area": sum([loc['area'] for loc in locations])
                }
                spatial_data["disaster_hotspots"].append(hotspot)
        
        return spatial_data
    
    def _generate_recommendations(self, analysis_data: List[Dict], 
                                disaster_distribution: Dict[str, int], 
                                risk_score: float) -> List[str]:
        """使用LLM生成建议"""
        try:
            # 准备LLM上下文
            dominant_disaster = max(disaster_distribution.items(), key=lambda x: x[1])[0]
            total_area = sum([data['affected_area_km2'] for data in analysis_data])
            
            # 确定风险等级
            if risk_score >= self.risk_thresholds['critical']:
                risk_level = "critical"
            elif risk_score >= self.risk_thresholds['high']:
                risk_level = "high"
            elif risk_score >= self.risk_thresholds['medium']:
                risk_level = "medium"
            else:
                risk_level = "low"
            
            context = {
                "disaster_distribution": disaster_distribution,
                "dominant_disaster": dominant_disaster,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "total_affected_area": total_area,
                "analyzed_images": len(analysis_data),
                "analysis_summary": analysis_data[:3]  # 只传递前3个分析结果作为示例
            }
            
            # 使用LLM生成建议
            llm_manager = get_llm_manager()
            recommendations = llm_manager.generate_recommendations(context)
            
            return recommendations if recommendations else ["无法生成具体建议，请根据实际情况制定应对措施。"]
            
        except Exception as e:
            print(f"LLM建议生成失败: {e}")
            # 降级到简单的规则建议
            return ["建议根据当前风险等级采取相应的预防和应对措施。"]
    
    def _create_analysis_summary(self, successful_results: List[Dict]) -> List[Dict[str, Any]]:
        """创建分析摘要"""
        summary = []
        
        for result in successful_results:
            analysis = result['analysis_result']
            summary_item = {
                "image_path": os.path.basename(result['image_path']),
                "disaster_type": analysis['disaster_type'],
                "probability": round(analysis['disaster_probability'], 3),
                "affected_area": round(analysis['affected_area_km2'], 2),
                "risk_level": self._determine_risk_level(analysis['disaster_probability']),
                "key_features": analysis.get('analysis_evidence', {}).get('key_features', [])
            }
            summary.append(summary_item)
        
        # 按风险等级排序
        summary.sort(key=lambda x: x['probability'], reverse=True)
        return summary
    
    def _calculate_confidence_score(self, analysis_data: List[Dict]) -> float:
        """计算置信度评分"""
        if not analysis_data:
            return 0.0
        
        # 基于数据可信度的加权平均
        total_confidence = 0.0
        total_weight = 0.0
        
        for data in analysis_data:
            reliability = data.get('data_reliability', 0.5)
            probability = data['disaster_probability']
            
            # 高概率和高可靠性的数据权重更大
            weight = reliability * (1 + probability)
            total_confidence += reliability * weight
            total_weight += weight
        
        return total_confidence / total_weight if total_weight > 0 else 0.0
    
    def _assess_fusion_quality(self, data_completeness: float, confidence_score: float) -> str:
        """评估融合质量"""
        quality_score = (data_completeness * 0.4 + confidence_score * 0.6)
        
        if quality_score >= 0.8:
            return "excellent"
        elif quality_score >= 0.6:
            return "good"
        elif quality_score >= 0.4:
            return "fair"
        else:
            return "poor"
    
    def _handle_status_request(self, message: AgentMessage) -> AgentMessage:
        """处理状态请求"""
        status_info = self.get_status()
        status_info.update({
            "fusion_history_size": len(self.fusion_history),
            "recent_fusions": len([f for f in self.fusion_history 
                                 if (datetime.now() - datetime.fromisoformat(f['timestamp'])).seconds < 3600]),
            "fusion_rules": self.fusion_rules,
            "risk_thresholds": self.risk_thresholds
        })
        
        return self.send_message(
            message.sender_id,
            MessageType.STATUS_RESPONSE,
            status_info
        )
    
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
    
    def get_fusion_statistics(self) -> Dict[str, Any]:
        """获取融合统计信息"""
        if not self.fusion_history:
            return {"total_fusions": 0}
        
        # 统计融合质量分布
        quality_distribution = Counter([f['fusion_result']['fusion_quality'] for f in self.fusion_history])
        
        # 统计处理的图片总数
        total_images_processed = sum([f['fusion_result']['analyzed_images'] for f in self.fusion_history])
        
        # 统计主要风险等级
        risk_levels = [f['fusion_result']['overall_risk_level'] for f in self.fusion_history]
        risk_distribution = Counter(risk_levels)
        
        return {
            "total_fusions": len(self.fusion_history),
            "total_images_processed": total_images_processed,
            "quality_distribution": dict(quality_distribution),
            "risk_level_distribution": dict(risk_distribution),
            "average_processing_time": np.mean([f['processing_time'] for f in self.fusion_history]),
            "recent_fusion_count": len([f for f in self.fusion_history 
                                      if (datetime.now() - datetime.fromisoformat(f['timestamp'])).seconds < 3600])
        }
    
    def export_fusion_report(self, fusion_id: str, output_path: str) -> bool:
        """导出融合报告"""
        try:
            # 查找指定的融合结果
            fusion_record = None
            for record in self.fusion_history:
                if record['fusion_result']['fusion_id'] == fusion_id:
                    fusion_record = record
                    break
            
            if not fusion_record:
                return False
            
            # 生成详细报告
            report = {
                "report_metadata": {
                    "generated_at": datetime.now().isoformat(),
                    "fusion_id": fusion_id,
                    "agent_id": self.agent_id
                },
                "fusion_summary": fusion_record['fusion_result'],
                "processing_info": {
                    "processing_time": fusion_record['processing_time'],
                    "request_id": fusion_record['request_id']
                }
            }
            
            # 保存报告
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            
            return True
            
        except Exception as e:
            print(f"导出报告失败: {e}")
            return False

if __name__ == "__main__":
    # 测试数据融合智能体
    print("=== 数据融合智能体测试 ===")
    
    fusion_agent = DataFusionAgent()
    
    # 模拟批量分析结果
    mock_batch_results = [
        {
            "image_path": "test1.jpg",
            "status": "success",
            "analysis_result": {
                "disaster_type": "fire",
                "disaster_probability": 0.85,
                "affected_area_km2": 25.5,
                "data_reliability": 0.9,
                "analysis_evidence": {"key_features": ["red_dominant", "high_texture"]}
            }
        },
        {
            "image_path": "test2.jpg",
            "status": "success",
            "analysis_result": {
                "disaster_type": "fire",
                "disaster_probability": 0.72,
                "affected_area_km2": 18.3,
                "data_reliability": 0.8,
                "analysis_evidence": {"key_features": ["smoke_detected", "heat_signature"]}
            }
        },
        {
            "image_path": "test3.jpg",
            "status": "success",
            "analysis_result": {
                "disaster_type": "normal",
                "disaster_probability": 0.15,
                "affected_area_km2": 0.0,
                "data_reliability": 0.95,
                "analysis_evidence": {"key_features": ["vegetation_healthy"]}
            }
        }
    ]
    
    # 创建模拟消息
    test_message = AgentMessage(
        sender_id="data_analysis_agent_001",
        receiver_id=fusion_agent.agent_id,
        message_type=MessageType.BATCH_ANALYSIS_RESULT,
        content={
            "batch_results": mock_batch_results,
            "request_id": "test_fusion_001",
            "folder_path": "test_folder",
            "total_images": 3,
            "successful_analyses": 3
        },
        timestamp=datetime.now().isoformat()
    )
    
    # 处理融合请求
    print("\n执行数据融合...")
    response = fusion_agent.process_message(test_message)
    
    if response and response.content['status'] == 'success':
        fusion_result = response.content['fusion_result']
        print(f"融合完成: {fusion_result['fusion_id']}")
        print(f"整体风险等级: {fusion_result['overall_risk_level']}")
        print(f"主导灾害类型: {fusion_result['dominant_disaster_type']}")
        print(f"风险评分: {fusion_result['risk_score']:.3f}")
        print(f"数据完整性: {fusion_result['data_completeness']:.2f}")
        print(f"置信度: {fusion_result['confidence_score']:.3f}")
        print(f"融合质量: {fusion_result['fusion_quality']}")
        
        print("\n建议措施:")
        for i, rec in enumerate(fusion_result['recommendations'], 1):
            print(f"{i}. {rec}")
    
    # 显示统计信息
    print("\n=== 融合统计 ===")
    stats = fusion_agent.get_fusion_statistics()
    print(json.dumps(stats, indent=2, ensure_ascii=False))