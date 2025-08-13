#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Agent Coordinator
Manages collaboration between data analysis agent and data fusion agent
"""

import os
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Optional
from enum import Enum
from dataclasses import dataclass

class EnumEncoder(json.JSONEncoder):
    """Custom JSON encoder for Enum types"""
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.value
        return super().default(obj)# 导入智能体
from data_analysis_agent import DataAnalysisAgent, MessageType, AgentMessage
from data_fusion_agent import DataFusionAgent
from risk_assessment_agent import RiskAssessmentAgent

class WorkflowStatus(Enum):
    """Workflow Status"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

@dataclass
class WorkflowTask:
    """Workflow Task"""
    task_id: str
    task_type: str
    folder_path: str
    status: WorkflowStatus
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    processing_time: float = 0.0

class AgentCoordinator:
    """Agent Coordinator"""
    
    def __init__(self, coordinator_id: str = "agent_coordinator_001"):
        self.coordinator_id = coordinator_id
        
        # Initialize agents
        self.data_analysis_agent = DataAnalysisAgent("data_analysis_agent_001")
        self.data_fusion_agent = DataFusionAgent("data_fusion_agent_001")
        self.risk_assessment_agent = RiskAssessmentAgent("risk_assessment_agent_001")
        
        # Workflow management
        self.active_tasks = {}
        self.completed_tasks = []
        self.task_counter = 0
        
        # Performance monitoring
        self.performance_metrics = {
            "total_workflows": 0,
            "successful_workflows": 0,
            "failed_workflows": 0,
            "average_processing_time": 0.0,
            "total_images_processed": 0
        }
        
        print(f"Agent Coordinator {self.coordinator_id} started")
        print(f"Data Analysis Agent: {self.data_analysis_agent.agent_id}")
        print(f"Data Fusion Agent: {self.data_fusion_agent.agent_id}")
        print(f"Risk Assessment Agent: {self.risk_assessment_agent.agent_id}")
    
    def process_folder(self, folder_path: str, task_type: str = "full_analysis") -> str:
        """Process folder - start complete analysis and fusion workflow"""
        if not os.path.exists(folder_path):
            raise ValueError(f"Folder does not exist: {folder_path}")
        
        # 创建任务
        self.task_counter += 1
        task_id = f"task_{self.task_counter}_{int(time.time())}"
        
        task = WorkflowTask(
            task_id=task_id,
            task_type=task_type,
            folder_path=folder_path,
            status=WorkflowStatus.PENDING,
            created_at=datetime.now().isoformat()
        )
        
        self.active_tasks[task_id] = task
        
        print(f"\n=== Starting workflow {task_id} ===")
        print(f"Task type: {task_type}")
        print(f"Target folder: {folder_path}")
        
        # 异步执行工作流
        try:
            self._execute_workflow(task)
        except Exception as e:
            task.status = WorkflowStatus.FAILED
            task.error_message = str(e)
            task.completed_at = datetime.now().isoformat()
            self._move_task_to_completed(task_id)
            print(f"Workflow execution failed: {e}")
        
        return task_id
    
    def _execute_workflow(self, task: WorkflowTask):
        """Execute workflow"""
        start_time = time.time()
        task.status = WorkflowStatus.RUNNING
        task.started_at = datetime.now().isoformat()
        
        try:
            print(f"\nStep 1: Data analysis agent analyzing folder...")
            
            # Step 1: Data analysis agent analyzes folder
            analysis_response = self.data_analysis_agent.analyze_folder(
                task.folder_path, 
                self.coordinator_id
            )
            
            if not analysis_response or analysis_response.content.get('status') != 'success':
                raise Exception(f"Data analysis failed: {analysis_response.content if analysis_response else 'No response'}")
            
            analysis_result = analysis_response.content
            print(f"Analysis completed: {analysis_result['successful_analyses']} images successfully analyzed")
            
            # Step 2: Data fusion agent fuses results
            print(f"\nStep 2: Data fusion agent fusing analysis results...")
            
            # Build fusion request message
            fusion_message = AgentMessage(
                sender_id=self.coordinator_id,
                receiver_id=self.data_fusion_agent.agent_id,
                message_type=MessageType.BATCH_ANALYSIS_RESULT,
                content={
                    "batch_results": analysis_result['batch_results'],
                    "request_id": task.task_id,
                    "folder_path": task.folder_path,
                    "total_images": analysis_result['total_images'],
                    "successful_analyses": analysis_result['successful_analyses']
                },
                timestamp=datetime.now().isoformat()
            )
            
            fusion_response = self.data_fusion_agent.process_message(fusion_message)
            
            if not fusion_response or fusion_response.content.get('status') != 'success':
                raise Exception(f"Data fusion failed: {fusion_response.content if fusion_response else 'No response'}")
            
            fusion_result = fusion_response.content['fusion_result']
            print(f"Fusion completed: {fusion_result['analyzed_images']} images fused")
            
            # Step 3: Risk assessment agent performs comprehensive evaluation
            print(f"\nStep 3: Risk assessment agent performing comprehensive evaluation...")
            
            # Build risk assessment request message
            risk_assessment_message = AgentMessage(
                sender_id=self.coordinator_id,
                receiver_id=self.risk_assessment_agent.agent_id,
                message_type=MessageType.BATCH_ANALYSIS_RESULT,
                content={
                    "fusion_result": fusion_result,
                    "request_id": task.task_id
                },
                timestamp=datetime.now().isoformat()
            )
            
            assessment_response = self.risk_assessment_agent.process_message(risk_assessment_message)
            
            if not assessment_response or assessment_response.content.get('status') != 'success':
                raise Exception(f"Risk assessment failed: {assessment_response.content if assessment_response else 'No response'}")
            
            assessment_result = assessment_response.content['assessment_result']
            print(f"Risk assessment completed: {assessment_result['overall_risk_level'].upper()} risk level")
            
            # Step 4: Integrate final results
            final_result = {
                "workflow_id": task.task_id,
                "folder_path": task.folder_path,
                "analysis_summary": {
                    "total_images": analysis_result['total_images'],
                    "successful_analyses": analysis_result['successful_analyses'],
                    "failed_analyses": analysis_result['failed_analyses'],
                    "processing_time": analysis_result['total_processing_time']
                },
                "fusion_summary": fusion_result,
                "risk_assessment_summary": assessment_result,
                "workflow_metrics": {
                    "total_processing_time": time.time() - start_time,
                    "analysis_time": analysis_result['total_processing_time'],
                    "fusion_time": fusion_response.content['processing_time'],
                    "assessment_time": assessment_response.content['processing_time']
                }
            }
            
            # Complete task
            task.status = WorkflowStatus.COMPLETED
            task.completed_at = datetime.now().isoformat()
            task.processing_time = time.time() - start_time
            task.result = final_result
            
            # Update performance metrics
            self._update_performance_metrics(task, True)
            
            print(f"\n=== Workflow {task.task_id} completed ===")
            print(f"Total processing time: {task.processing_time:.2f} seconds")
            print(f"Overall risk level: {assessment_result['overall_risk_level'].upper()}")
            print(f"Risk score: {assessment_result['risk_score']:.3f}")
            print(f"Dominant disaster type: {fusion_result.get('dominant_disaster_type', 'unknown')}")
            print(f"Hotspot areas identified: {len(assessment_result['hotspot_areas'])}")
            print(f"Recommendations generated: {len(assessment_result['recommendations'])}")
            print(f"Emergency actions: {len(assessment_result['emergency_actions'])}")
            print(f"Assessment reliability: {assessment_result['assessment_reliability']}")
            
            # Move to completed tasks
            self._move_task_to_completed(task.task_id)
            
        except Exception as e:
            task.status = WorkflowStatus.FAILED
            task.error_message = str(e)
            task.completed_at = datetime.now().isoformat()
            task.processing_time = time.time() - start_time
            
            self._update_performance_metrics(task, False)
            self._move_task_to_completed(task.task_id)
            
            print(f"Workflow execution failed: {e}")
            raise
    
    def _move_task_to_completed(self, task_id: str):
        """Move task to completed list"""
        if task_id in self.active_tasks:
            task = self.active_tasks.pop(task_id)
            self.completed_tasks.append(task)
    
    def _update_performance_metrics(self, task: WorkflowTask, success: bool):
        """Update performance metrics"""
        self.performance_metrics["total_workflows"] += 1
        
        if success:
            self.performance_metrics["successful_workflows"] += 1
            if task.result:
                images_processed = task.result['analysis_summary']['successful_analyses']
                self.performance_metrics["total_images_processed"] += images_processed
        else:
            self.performance_metrics["failed_workflows"] += 1
        
        # Update average processing time
        total_time = (self.performance_metrics["average_processing_time"] * 
                     (self.performance_metrics["total_workflows"] - 1) + task.processing_time)
        self.performance_metrics["average_processing_time"] = total_time / self.performance_metrics["total_workflows"]
    
    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Get task status"""
        # Check active tasks
        if task_id in self.active_tasks:
            task = self.active_tasks[task_id]
            return {
                "task_id": task.task_id,
                "status": task.status.value,
                "folder_path": task.folder_path,
                "created_at": task.created_at,
                "started_at": task.started_at,
                "processing_time": time.time() - datetime.fromisoformat(task.started_at).timestamp() if task.started_at else 0
            }
        
        # Check completed tasks
        for task in self.completed_tasks:
            if task.task_id == task_id:
                return {
                    "task_id": task.task_id,
                    "status": task.status.value,
                    "folder_path": task.folder_path,
                    "created_at": task.created_at,
                    "started_at": task.started_at,
                    "completed_at": task.completed_at,
                    "processing_time": task.processing_time,
                    "result": task.result,
                    "error_message": task.error_message
                }
        
        return None
    
    def get_all_tasks(self) -> Dict[str, List[Dict[str, Any]]]:
        """Get all task statuses"""
        active_tasks = []
        for task in self.active_tasks.values():
            active_tasks.append({
                "task_id": task.task_id,
                "status": task.status.value,
                "folder_path": task.folder_path,
                "created_at": task.created_at,
                "started_at": task.started_at
            })
        
        completed_tasks = []
        for task in self.completed_tasks:
            completed_tasks.append({
                "task_id": task.task_id,
                "status": task.status.value,
                "folder_path": task.folder_path,
                "created_at": task.created_at,
                "completed_at": task.completed_at,
                "processing_time": task.processing_time,
                "success": task.status == WorkflowStatus.COMPLETED
            })
        
        return {
            "active_tasks": active_tasks,
            "completed_tasks": completed_tasks,
            "performance_metrics": self.performance_metrics
        }
    
    def export_task_result(self, task_id: str, output_path: str) -> bool:
        """Export task result"""
        task_status = self.get_task_status(task_id)
        
        if not task_status or task_status['status'] != 'completed':
            print(f"Task {task_id} not completed or does not exist")
            return False
        
        try:
            # Generate detailed report
            report = {
                "report_metadata": {
                    "generated_at": datetime.now().isoformat(),
                    "coordinator_id": self.coordinator_id,
                    "task_id": task_id
                },
                "task_info": task_status,
                "detailed_result": task_status['result']
            }
            
            # Save report
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False, cls=EnumEncoder)
            
            print(f"Task result exported to: {output_path}")
            return True
            
        except Exception as e:
            print(f"Export failed: {e}")
            return False
    
    def get_agent_status(self) -> Dict[str, Any]:
        """Get all agent statuses"""
        return {
            "coordinator_id": self.coordinator_id,
            "data_analysis_agent": self.data_analysis_agent.get_status(),
            "data_fusion_agent": self.data_fusion_agent.get_status(),
            "active_tasks_count": len(self.active_tasks),
            "completed_tasks_count": len(self.completed_tasks),
            "performance_metrics": self.performance_metrics
        }
    
    def cancel_task(self, task_id: str) -> bool:
        """Cancel task"""
        if task_id in self.active_tasks:
            task = self.active_tasks[task_id]
            task.status = WorkflowStatus.CANCELLED
            task.completed_at = datetime.now().isoformat()
            task.error_message = "Task cancelled by user"
            
            self._move_task_to_completed(task_id)
            print(f"Task {task_id} cancelled")
            return True
        
        return False

if __name__ == "__main__":
    # Test agent coordinator
    print("=== Agent Coordinator Test ===")
    
    coordinator = AgentCoordinator()
    
    # Test folder path
    test_folder = "C:\\Users\\asder\\Desktop\\CQ-05\\数据集\\1"
    
    if os.path.exists(test_folder):
        print(f"\n开始处理文件夹: {test_folder}")
        
        # 启动工作流
        task_id = coordinator.process_folder(test_folder)
        
        # 等待一段时间让工作流完成
        time.sleep(2)
        
        # 检查任务状态
        task_status = coordinator.get_task_status(task_id)
        if task_status:
            print(f"\n任务状态: {task_status['status']}")
            if task_status['status'] == 'completed' and 'result' in task_status:
                result = task_status['result']
                print(f"分析图片数: {result['analysis_summary']['successful_analyses']}")
                print(f"整体风险: {result['fusion_summary']['overall_risk_level']}")
                print(f"主导灾害: {result['fusion_summary']['dominant_disaster_type']}")
                
                # 导出结果
                output_file = f"workflow_result_{task_id}.json"
                coordinator.export_task_result(task_id, output_file)
        
        # 显示所有任务状态
        print("\n=== 所有任务状态 ===")
        all_tasks = coordinator.get_all_tasks()
        print(f"活跃任务: {len(all_tasks['active_tasks'])}")
        print(f"已完成任务: {len(all_tasks['completed_tasks'])}")
        print(f"成功率: {all_tasks['performance_metrics']['successful_workflows']}/{all_tasks['performance_metrics']['total_workflows']}")
    
    else:
        print(f"测试文件夹不存在: {test_folder}")
        print("请确保数据集文件夹存在")