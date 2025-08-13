#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM接口模块
提供统一的大型语言模型接口，用于文本生成和规划任务
"""

import json
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod
from openai import OpenAI

@dataclass
class LLMRequest:
    """LLM请求数据结构"""
    task_type: str  # 任务类型：recommendation, analysis, planning, summary
    context: Dict[str, Any]  # 上下文信息
    prompt_template: str  # 提示模板
    parameters: Dict[str, Any]  # 额外参数
    max_tokens: int = 1000
    temperature: float = 0.7

@dataclass
class LLMResponse:
    """LLM响应数据结构"""
    success: bool
    content: str
    usage: Dict[str, int]
    processing_time: float
    error_message: Optional[str] = None

class BaseLLMProvider(ABC):
    """LLM提供者基类"""
    
    @abstractmethod
    def generate_text(self, request: LLMRequest) -> LLMResponse:
        """生成文本"""
        pass

class OpenAILLMProvider(BaseLLMProvider):
    """OpenAI兼容API提供者实现"""
    
    def __init__(self, api_key: str, base_url: str, model: str = "deepseek-chat"):
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.model = model
        self.call_count = 0
        
    def generate_text(self, request: LLMRequest) -> LLMResponse:
        """调用真实LLM API生成文本"""
        start_time = time.time()
        self.call_count += 1
        
        try:
            # 构建提示词
            prompt = self._build_prompt(request)
            
            # 构建消息
            messages = [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
            
            # 调用API
            chat_completion = self.client.chat.completions.create(
                messages=messages,
                model=self.model,
                max_tokens=request.max_tokens,
                temperature=request.temperature
            )
            
            processing_time = time.time() - start_time
            content = chat_completion.choices[0].message.content
            
            return LLMResponse(
                success=True,
                content=content,
                usage={
                    "prompt_tokens": chat_completion.usage.prompt_tokens if chat_completion.usage else 0,
                    "completion_tokens": chat_completion.usage.completion_tokens if chat_completion.usage else 0,
                    "total_tokens": chat_completion.usage.total_tokens if chat_completion.usage else 0
                },
                processing_time=processing_time
            )
            
        except Exception as e:
            return LLMResponse(
                success=False,
                content="",
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                processing_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def _build_prompt(self, request: LLMRequest) -> str:
        """构建提示词"""
        context_str = json.dumps(request.context, ensure_ascii=False, indent=2)
        
        prompt = f"""{request.prompt_template}
        
上下文信息：
{context_str}
        
请根据上述信息生成相应的{request.task_type}内容。"""
        
        return prompt

class MockLLMProvider(BaseLLMProvider):
    """模拟LLM提供者，用于测试"""
    
    def __init__(self):
        self.call_count = 0
        
    def generate_text(self, request: LLMRequest) -> LLMResponse:
        """模拟文本生成"""
        start_time = time.time()
        self.call_count += 1
        
        try:
            # 根据任务类型生成不同的模拟响应
            if request.task_type == "recommendation":
                content = self._generate_mock_recommendations(request.context)
            elif request.task_type == "analysis":
                content = self._generate_mock_analysis(request.context)
            elif request.task_type == "planning":
                content = self._generate_mock_planning(request.context)
            elif request.task_type == "summary":
                content = self._generate_mock_summary(request.context)
            else:
                content = "基于提供的信息，这是一个通用的LLM生成响应。"
            
            processing_time = time.time() - start_time
            
            return LLMResponse(
                success=True,
                content=content,
                usage={"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300},
                processing_time=processing_time
            )
            
        except Exception as e:
            return LLMResponse(
                success=False,
                content="",
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                processing_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def _generate_mock_recommendations(self, context: Dict[str, Any]) -> str:
        """生成模拟建议"""
        risk_level = context.get('risk_level', 'medium')
        disaster_type = context.get('disaster_type', 'unknown')
        
        recommendations = []
        
        if risk_level in ['critical', 'very_high']:
            recommendations.extend([
                "立即启动应急响应程序，疏散高风险区域人员",
                "部署专业救援队伍和设备到现场",
                "建立临时指挥中心，协调各部门行动"
            ])
        elif risk_level == 'high':
            recommendations.extend([
                "提高警戒等级，准备应急响应",
                "加强监测频率，密切关注态势发展",
                "通知相关部门做好应急准备"
            ])
        
        if disaster_type == 'fire':
            recommendations.extend([
                "部署消防力量，准备专业灭火设备",
                "建立防火隔离带，清理周边易燃物质",
                "监测风向变化，调整灭火策略"
            ])
        elif disaster_type == 'flood':
            recommendations.extend([
                "检查并加固防洪设施",
                "清理排水系统，确保畅通",
                "准备转移低洼地区人员和物资"
            ])
        
        return "\n".join([f"{i+1}. {rec}" for i, rec in enumerate(recommendations)])
    
    def _generate_mock_analysis(self, context: Dict[str, Any]) -> str:
        """生成模拟分析"""
        disaster_type = context.get('disaster_type', 'unknown')
        probability = context.get('probability', 0.5)
        affected_area = context.get('affected_area', 0.0)
        
        analysis = f"""基于图像分析结果，检测到{disaster_type}类型灾害，置信度为{probability:.2f}。
        
主要特征分析：
- 灾害类型：{disaster_type}
- 发生概率：{probability:.1%}
- 影响面积：约{affected_area:.1f}平方公里
- 风险等级：{'高' if probability > 0.7 else '中' if probability > 0.4 else '低'}

建议采取相应的预防和应对措施。"""
        
        return analysis
    
    def _generate_mock_planning(self, context: Dict[str, Any]) -> str:
        """生成模拟规划"""
        task_type = context.get('task_type', 'general')
        
        if task_type == 'emergency_response':
            return """应急响应规划：
1. 立即评估现场情况
2. 启动应急预案
3. 调配救援资源
4. 建立通信联络
5. 实施救援行动
6. 持续监测评估"""
        else:
            return "基于当前情况制定的综合规划方案。"
    
    def _generate_mock_summary(self, context: Dict[str, Any]) -> str:
        """生成模拟摘要"""
        return "这是基于提供信息生成的智能摘要，涵盖了关键要点和主要结论。"

class APILLMProvider(BaseLLMProvider):
    """API LLM提供者，连接实际的LLM服务"""
    
    def __init__(self, api_endpoint: str, api_key: str, model_name: str = "gpt-3.5-turbo"):
        self.api_endpoint = api_endpoint
        self.api_key = api_key
        self.model_name = model_name
        self.call_count = 0
    
    def generate_text(self, request: LLMRequest) -> LLMResponse:
        """通过API生成文本"""
        start_time = time.time()
        self.call_count += 1
        
        try:
            # 构建API请求
            prompt = self._build_prompt(request)
            
            # 这里应该调用实际的API
            # 目前返回模拟响应
            mock_provider = MockLLMProvider()
            return mock_provider.generate_text(request)
            
        except Exception as e:
            return LLMResponse(
                success=False,
                content="",
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                processing_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def _build_prompt(self, request: LLMRequest) -> str:
        """构建提示词"""
        context_str = json.dumps(request.context, ensure_ascii=False, indent=2)
        
        prompt = f"""{request.prompt_template}
        
上下文信息：
{context_str}
        
请根据上述信息生成相应的{request.task_type}内容。"""
        
        return prompt

class LLMManager:
    """LLM管理器，统一管理LLM调用"""
    
    def __init__(self, provider: BaseLLMProvider):
        self.provider = provider
        self.request_history = []
        
    def generate_recommendations(self, context: Dict[str, Any]) -> List[str]:
        """生成建议"""
        request = LLMRequest(
            task_type="recommendation",
            context=context,
            prompt_template="请基于提供的灾害分析结果生成具体的应对建议和措施。",
            parameters={}
        )
        
        response = self.provider.generate_text(request)
        self.request_history.append({"request": request, "response": response})
        
        if response.success:
            # 解析建议列表
            recommendations = [line.strip() for line in response.content.split('\n') if line.strip()]
            return recommendations
        else:
            return ["生成建议时出现错误，请手动制定应对措施。"]
    
    def generate_analysis_summary(self, context: Dict[str, Any]) -> str:
        """生成分析摘要"""
        request = LLMRequest(
            task_type="analysis",
            context=context,
            prompt_template="请基于提供的数据分析结果生成详细的分析摘要。",
            parameters={}
        )
        
        response = self.provider.generate_text(request)
        self.request_history.append({"request": request, "response": response})
        
        return response.content if response.success else "分析摘要生成失败。"
    
    def generate_emergency_actions(self, context: Dict[str, Any]) -> List[str]:
        """生成紧急行动"""
        request = LLMRequest(
            task_type="planning",
            context=context,
            prompt_template="请基于风险评估结果生成具体的紧急行动计划。",
            parameters={}
        )
        
        response = self.provider.generate_text(request)
        self.request_history.append({"request": request, "response": response})
        
        if response.success:
            actions = [line.strip() for line in response.content.split('\n') if line.strip()]
            return actions
        else:
            return ["生成紧急行动计划时出现错误。"]
    
    def generate_monitoring_priorities(self, context: Dict[str, Any]) -> List[str]:
        """生成监控优先级"""
        request = LLMRequest(
            task_type="planning",
            context=context,
            prompt_template="请基于灾害类型和风险等级生成监控优先级建议。",
            parameters={}
        )
        
        response = self.provider.generate_text(request)
        self.request_history.append({"request": request, "response": response})
        
        if response.success:
            priorities = [line.strip() for line in response.content.split('\n') if line.strip()]
            return priorities
        else:
            return ["生成监控优先级时出现错误。"]
    
    def get_usage_statistics(self) -> Dict[str, Any]:
        """获取使用统计"""
        total_requests = len(self.request_history)
        successful_requests = sum(1 for h in self.request_history if h["response"].success)
        
        total_tokens = sum(h["response"].usage["total_tokens"] for h in self.request_history)
        total_time = sum(h["response"].processing_time for h in self.request_history)
        
        return {
            "total_requests": total_requests,
            "successful_requests": successful_requests,
            "success_rate": successful_requests / max(total_requests, 1),
            "total_tokens_used": total_tokens,
            "total_processing_time": total_time,
            "average_processing_time": total_time / max(total_requests, 1)
        }

# 全局LLM管理器实例
_llm_manager = None

def get_llm_manager(provider_type: str = "openai") -> LLMManager:
    """获取全局LLM管理器实例"""
    global _llm_manager
    if _llm_manager is None:
        if provider_type == "openai":
            # 使用真实的OpenAI兼容API
            provider = OpenAILLMProvider(
                api_key="sk-3IWDZeIDfYcPTCUAxbOfUhMaXdqWjjtEsP8lAfbXDW9ddkCL",
                base_url="https://api.agicto.cn/v1",
                model="deepseek-chat"
            )
        elif provider_type == "mock":
            provider = MockLLMProvider()
        else:
            # 默认使用模拟提供者作为备用
            provider = MockLLMProvider()
        _llm_manager = LLMManager(provider)
    return _llm_manager

def initialize_llm_manager(provider: BaseLLMProvider):
    """初始化LLM管理器"""
    global _llm_manager
    _llm_manager = LLMManager(provider)

if __name__ == "__main__":
    # 测试LLM接口
    print("=== LLM接口测试 ===")
    
    # 创建模拟提供者
    provider = MockLLMProvider()
    manager = LLMManager(provider)
    
    # 测试建议生成
    context = {
        "risk_level": "high",
        "disaster_type": "fire",
        "affected_area": 25.5,
        "probability": 0.85
    }
    
    print("\n生成建议:")
    recommendations = manager.generate_recommendations(context)
    for i, rec in enumerate(recommendations, 1):
        print(f"{i}. {rec}")
    
    print("\n生成分析摘要:")
    summary = manager.generate_analysis_summary(context)
    print(summary)
    
    print("\n使用统计:")
    stats = manager.get_usage_statistics()
    print(json.dumps(stats, indent=2, ensure_ascii=False))