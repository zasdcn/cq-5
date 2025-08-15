#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Risk Assessment Agent
Responsible for risk evaluation, spatial analysis, and comprehensive disaster assessment reporting
"""

import os
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum
from dataclasses import dataclass, asdict
from llm_interface import get_llm_manager

class RiskLevel(Enum):
    """Risk level enumeration"""
    VERY_LOW = "very_low"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    VERY_HIGH = "very_high"
    CRITICAL = "critical"

class AssessmentType(Enum):
    """Assessment type enumeration"""
    PRELIMINARY = "preliminary"
    DETAILED = "detailed"
    COMPREHENSIVE = "comprehensive"
    EMERGENCY = "emergency"

@dataclass
class RiskAssessmentResult:
    """Risk assessment result data structure"""
    overall_risk_level: str
    risk_score: float
    confidence_level: float
    assessment_type: str
    assessment_reliability: str
    
    # Spatial analysis
    hotspot_areas: List[Dict[str, Any]]
    spatial_distribution: Dict[str, Any]
    
    # Risk analysis
    primary_risks: List[str]
    secondary_risks: List[str]
    risk_factors: Dict[str, float]
    
    # Impact assessment
    impact_assessment: Dict[str, Any]
    
    # Recommendations
    recommendations: List[str]
    emergency_actions: List[str]
    monitoring_priorities: List[str]
    
    # Metadata
    assessment_timestamp: str
    processing_time: float
    data_quality_score: float

class RiskAssessmentAgent:
    """Risk Assessment Agent - Responsible for comprehensive risk evaluation"""
    
    def __init__(self, agent_id: str = "risk_assessment_agent"):
        self.agent_id = agent_id
        self.capabilities = [
            "risk_evaluation",
            "spatial_analysis", 
            "impact_assessment",
            "recommendation_generation",
            "comprehensive_reporting"
        ]
        
        # Risk assessment models
        self.risk_models = {
            "fire": {
                "base_multiplier": 1.2,
                "area_weight": 0.3,
                "probability_weight": 0.4,
                "severity_weight": 0.3
            },
            "flood": {
                "base_multiplier": 1.1,
                "area_weight": 0.4,
                "probability_weight": 0.3,
                "severity_weight": 0.3
            },
            "earthquake": {
                "base_multiplier": 1.5,
                "area_weight": 0.2,
                "probability_weight": 0.5,
                "severity_weight": 0.3
            },
            "landslide": {
                "base_multiplier": 1.3,
                "area_weight": 0.3,
                "probability_weight": 0.4,
                "severity_weight": 0.3
            }
        }
        
        # Assessment statistics
        self.assessment_stats = {
            "total_assessments": 0,
            "successful_assessments": 0,
            "failed_assessments": 0,
            "total_processing_time": 0.0
        }
        
        print(f"Risk Assessment Agent initialized: {self.agent_id}")
    
    def process_message(self, message) -> 'AgentMessage':
        """Process incoming message and perform risk assessment"""
        from data_analysis_agent import AgentMessage, MessageType
        
        start_time = time.time()
        
        try:
            # Handle AgentMessage object
            if hasattr(message, 'content'):
                message_content = message.content
                message_type = message.message_type
            else:
                # Handle dict message for backward compatibility
                message_content = message
                message_type = message.get('type')
            
            if message_type == MessageType.BATCH_ANALYSIS_RESULT or message_content.get('fusion_result'):
                result = self._handle_risk_assessment(message_content)
                
                # Return AgentMessage response
                return AgentMessage(
                    sender_id=self.agent_id,
                    receiver_id=message.sender_id if hasattr(message, 'sender_id') else 'coordinator',
                    message_type=MessageType.ANALYSIS_RESULT,
                    content=result,
                    timestamp=datetime.now().isoformat()
                )
            else:
                error_result = {
                    'status': 'error',
                    'message': f'Unknown message type: {message_type}',
                    'agent_id': self.agent_id
                }
                
                return AgentMessage(
                    sender_id=self.agent_id,
                    receiver_id=message.sender_id if hasattr(message, 'sender_id') else 'coordinator',
                    message_type=MessageType.ERROR,
                    content=error_result,
                    timestamp=datetime.now().isoformat()
                )
        
        except Exception as e:
            self.assessment_stats["failed_assessments"] += 1
            error_result = {
                'status': 'error',
                'message': f'Risk assessment failed: {str(e)}',
                'agent_id': self.agent_id
            }
            
            return AgentMessage(
                sender_id=self.agent_id,
                receiver_id=message.sender_id if hasattr(message, 'sender_id') else 'coordinator',
                message_type=MessageType.ERROR,
                content=error_result,
                timestamp=datetime.now().isoformat()
            )
        
        finally:
            processing_time = time.time() - start_time
            self.assessment_stats["total_processing_time"] += processing_time
    
    def _handle_risk_assessment(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Handle risk assessment request"""
        start_time = time.time()
        
        fusion_result = message.get('fusion_result', {})
        assessment_type = message.get('assessment_type', 'comprehensive')
        
        # Perform comprehensive risk assessment
        assessment_result = self._perform_risk_assessment(fusion_result, assessment_type)
        
        processing_time = time.time() - start_time
        
        self.assessment_stats["total_assessments"] += 1
        self.assessment_stats["successful_assessments"] += 1
        
        return {
            'status': 'success',
            'assessment_result': asdict(assessment_result),
            'processing_time': processing_time,
            'agent_id': self.agent_id
        }
    
    def _perform_risk_assessment(self, fusion_result: Dict[str, Any], assessment_type: str) -> RiskAssessmentResult:
        """Perform comprehensive risk assessment"""
        start_time = time.time()
        
        # Extract fusion data
        disaster_distribution = fusion_result.get('disaster_distribution', {})
        total_affected_area = fusion_result.get('total_affected_area', 0.0)
        average_probability = fusion_result.get('average_disaster_probability', 0.0)
        dominant_disaster = fusion_result.get('dominant_disaster_type', 'unknown')
        analyzed_images = fusion_result.get('analyzed_images', 0)
        
        # Calculate risk score
        risk_score = self._calculate_comprehensive_risk_score(
            disaster_distribution, total_affected_area, average_probability, dominant_disaster
        )
        
        # Determine risk level
        risk_level = self._determine_risk_level(risk_score)
        
        # Perform spatial analysis
        spatial_analysis = self._analyze_spatial_distribution(fusion_result)
        
        # Identify hotspot areas
        hotspot_areas = self._identify_hotspot_areas(fusion_result)
        
        # Assess impact
        impact_assessment = self._assess_impact(risk_score, total_affected_area, dominant_disaster)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(risk_level, dominant_disaster, impact_assessment)
        
        # Generate emergency actions
        emergency_actions = self._generate_emergency_actions(risk_level, dominant_disaster)
        
        # Generate monitoring priorities
        monitoring_priorities = self._generate_monitoring_priorities(dominant_disaster, hotspot_areas)
        
        # Identify risks
        primary_risks, secondary_risks = self._identify_risks(disaster_distribution, dominant_disaster)
        
        # Calculate risk factors
        risk_factors = self._calculate_risk_factors(fusion_result)
        
        # Calculate confidence and reliability
        confidence_level = self._calculate_confidence_level(analyzed_images, average_probability)
        assessment_reliability = self._determine_assessment_reliability(confidence_level, analyzed_images)
        
        # Calculate data quality
        data_quality_score = self._calculate_data_quality(fusion_result)
        
        processing_time = time.time() - start_time
        
        # Create assessment result
        assessment_result = RiskAssessmentResult(
            overall_risk_level=risk_level.value,
            risk_score=risk_score,
            confidence_level=confidence_level,
            assessment_type=assessment_type,
            assessment_reliability=assessment_reliability,
            hotspot_areas=hotspot_areas,
            spatial_distribution=spatial_analysis,
            primary_risks=primary_risks,
            secondary_risks=secondary_risks,
            risk_factors=risk_factors,
            impact_assessment=impact_assessment,
            recommendations=recommendations,
            emergency_actions=emergency_actions,
            monitoring_priorities=monitoring_priorities,
            assessment_timestamp=datetime.now().isoformat(),
            processing_time=processing_time,
            data_quality_score=data_quality_score
        )
        
        # Save assessment result to separate file
        self._save_assessment_result(assessment_result)
        
        return assessment_result
    
    def _calculate_comprehensive_risk_score(self, disaster_distribution: Dict, 
                                          total_area: float, avg_probability: float, 
                                          dominant_disaster: str) -> float:
        """Calculate comprehensive risk score"""
        base_score = avg_probability * 0.4
        
        # Area impact factor
        area_factor = min(total_area / 100.0, 1.0) * 0.3
        
        # Disaster type multiplier
        disaster_model = self.risk_models.get(dominant_disaster, self.risk_models["fire"])
        type_multiplier = disaster_model["base_multiplier"]
        
        # Distribution diversity factor
        diversity_factor = len(disaster_distribution) * 0.1
        
        # Calculate weighted score
        risk_score = (base_score + area_factor + diversity_factor) * type_multiplier
        
        return min(risk_score, 1.0)
    
    def _determine_risk_level(self, risk_score: float) -> RiskLevel:
        """Determine risk level based on score"""
        if risk_score >= 0.9:
            return RiskLevel.CRITICAL
        elif risk_score >= 0.75:
            return RiskLevel.VERY_HIGH
        elif risk_score >= 0.6:
            return RiskLevel.HIGH
        elif risk_score >= 0.4:
            return RiskLevel.MODERATE
        elif risk_score >= 0.2:
            return RiskLevel.LOW
        else:
            return RiskLevel.VERY_LOW
    
    def _analyze_spatial_distribution(self, fusion_result: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze spatial distribution of disasters"""
        disaster_distribution = fusion_result.get('disaster_distribution', {})
        
        return {
            "distribution_pattern": "clustered" if len(disaster_distribution) <= 2 else "scattered",
            "coverage_area": fusion_result.get('total_affected_area', 0.0),
            "density": len(disaster_distribution) / max(fusion_result.get('analyzed_images', 1), 1),
            "dominant_regions": list(disaster_distribution.keys())[:3]
        }
    
    def _identify_hotspot_areas(self, fusion_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Identify high-risk hotspot areas"""
        disaster_distribution = fusion_result.get('disaster_distribution', {})
        hotspots = []
        
        for disaster_type, count in disaster_distribution.items():
            if count >= 2:  # Areas with multiple incidents
                hotspots.append({
                    "area_id": f"hotspot_{disaster_type}",
                    "disaster_type": disaster_type,
                    "incident_count": count,
                    "risk_level": "high" if count >= 3 else "moderate",
                    "priority": "immediate" if count >= 4 else "high"
                })
        
        return hotspots
    
    def _assess_impact(self, risk_score: float, affected_area: float, dominant_disaster: str) -> Dict[str, Any]:
        """Assess potential impact"""
        # Population impact estimation (simplified)
        population_density = 1000  # people per km?
        estimated_population = int(affected_area * population_density * risk_score)
        
        # Economic impact estimation
        economic_loss_per_km2 = {
            "fire": 5000000,
            "flood": 3000000,
            "earthquake": 10000000,
            "landslide": 2000000
        }
        
        base_loss = economic_loss_per_km2.get(dominant_disaster, 5000000)
        estimated_economic_loss = affected_area * base_loss * risk_score
        
        # Recovery time estimation
        recovery_times = {
            "fire": "2-6 months",
            "flood": "1-3 months", 
            "earthquake": "6-24 months",
            "landslide": "3-12 months"
        }
        
        # Environmental impact
        environmental_impacts = {
            "fire": "severe air pollution, ecosystem damage",
            "flood": "water contamination, soil erosion",
            "earthquake": "ground instability, infrastructure damage",
            "landslide": "terrain alteration, vegetation loss"
        }
        
        return {
            "estimated_affected_population": estimated_population,
            "estimated_economic_loss": estimated_economic_loss,
            "recovery_time_estimate": recovery_times.get(dominant_disaster, "3-12 months"),
            "environmental_impact": environmental_impacts.get(dominant_disaster, "environmental damage")
        }
    
    def _generate_recommendations(self, risk_level: RiskLevel, dominant_disaster: str, 
                                impact_assessment: Dict[str, Any]) -> List[str]:
        """Generate risk mitigation recommendations using LLM"""
        try:
            context = {
                "risk_level": risk_level.value,
                "disaster_type": dominant_disaster,
                "impact_assessment": impact_assessment,
                "estimated_population": impact_assessment.get("estimated_affected_population", 0),
                "economic_loss": impact_assessment.get("estimated_economic_loss", 0),
                "recovery_time": impact_assessment.get("recovery_time_estimate", "unknown"),
                "environmental_impact": impact_assessment.get("environmental_impact", "unknown")
            }
            
            llm_manager = get_llm_manager()
            recommendations = llm_manager.generate_recommendations(context)
            
            return recommendations if recommendations else ["Recommend taking appropriate mitigation measures based on risk level."]
            
        except Exception as e:
            print(f"LLM recommendation generation failed: {e}")
            # Fallback to simple recommendations
            return [f"For {dominant_disaster} disaster with {risk_level.value} risk level, recommend taking appropriate prevention and response measures."]
    
    def _generate_emergency_actions(self, risk_level: RiskLevel, dominant_disaster: str) -> List[str]:
        """Generate emergency actions using LLM"""
        try:
            context = {
                "risk_level": risk_level.value,
                "disaster_type": dominant_disaster,
                "urgency": "immediate" if risk_level in [RiskLevel.CRITICAL, RiskLevel.VERY_HIGH] else "high"
            }
            
            llm_manager = get_llm_manager()
            actions = llm_manager.generate_emergency_actions(context)
            
            return actions if actions else ["Immediately activate emergency response procedures."]
            
        except Exception as e:
            print(f"LLM emergency action generation failed: {e}")
            return [f"Activate {risk_level.value} level emergency response for {dominant_disaster} disaster."]
    
    def _generate_monitoring_priorities(self, dominant_disaster: str, hotspot_areas: List[Dict]) -> List[str]:
        """Generate monitoring priorities using LLM"""
        try:
            context = {
                "disaster_type": dominant_disaster,
                "hotspot_count": len(hotspot_areas),
                "hotspot_details": hotspot_areas[:3] if hotspot_areas else [],  # 只传递前3个热点区域
                "monitoring_focus": "disaster_indicators"
            }
            
            llm_manager = get_llm_manager()
            priorities = llm_manager.generate_monitoring_priorities(context)
            
            return priorities if priorities else [f"Continuously monitor {dominant_disaster} related indicators."]
            
        except Exception as e:
            print(f"LLM monitoring priority generation failed: {e}")
            return [f"Focus on monitoring {dominant_disaster} disaster development trends."]
    
    def _identify_risks(self, disaster_distribution: Dict, dominant_disaster: str) -> Tuple[List[str], List[str]]:
        """Identify primary and secondary risks"""
        primary_risks = [dominant_disaster]
        secondary_risks = []
        
        # Add other disaster types as secondary risks
        for disaster_type in disaster_distribution.keys():
            if disaster_type != dominant_disaster:
                secondary_risks.append(disaster_type)
        
        # Add cascading risks
        cascading_risks = {
            "fire": ["air_pollution", "infrastructure_damage"],
            "flood": ["water_contamination", "disease_outbreak"],
            "earthquake": ["building_collapse", "utility_disruption"],
            "landslide": ["road_blockage", "dam_failure"]
        }
        
        secondary_risks.extend(cascading_risks.get(dominant_disaster, []))
        
        return primary_risks, secondary_risks
    
    def _calculate_risk_factors(self, fusion_result: Dict[str, Any]) -> Dict[str, float]:
        """Calculate various risk factors"""
        return {
            "probability_factor": fusion_result.get('average_disaster_probability', 0.0),
            "area_factor": min(fusion_result.get('total_affected_area', 0.0) / 100.0, 1.0),
            "frequency_factor": len(fusion_result.get('disaster_distribution', {})) / 10.0,
            "severity_factor": fusion_result.get('average_disaster_probability', 0.0) * 1.2
        }
    
    def _calculate_confidence_level(self, analyzed_images: int, avg_probability: float) -> float:
        """Calculate assessment confidence level"""
        # Base confidence from sample size
        sample_confidence = min(analyzed_images / 10.0, 1.0) * 0.6
        
        # Probability confidence
        prob_confidence = avg_probability * 0.4
        
        return min(sample_confidence + prob_confidence, 1.0)
    
    def _determine_assessment_reliability(self, confidence_level: float, analyzed_images: int) -> str:
        """Determine assessment reliability"""
        if confidence_level >= 0.8 and analyzed_images >= 5:
            return "high"
        elif confidence_level >= 0.6 and analyzed_images >= 3:
            return "moderate"
        else:
            return "low"
    
    def _calculate_data_quality(self, fusion_result: Dict[str, Any]) -> float:
        """Calculate data quality score"""
        quality_score = fusion_result.get('data_quality_score', 0.8)
        
        # Adjust based on sample size
        sample_size = fusion_result.get('analyzed_images', 0)
        if sample_size >= 5:
            quality_score *= 1.1
        elif sample_size <= 2:
            quality_score *= 0.8
        
        return min(quality_score, 1.0)
    
    def get_assessment_statistics(self) -> Dict[str, Any]:
        """Get assessment statistics"""
        return self.assessment_stats.copy()
    
    def reset_statistics(self):
        """Reset assessment statistics"""
        self.assessment_stats = {
            "total_assessments": 0,
            "successful_assessments": 0,
            "failed_assessments": 0,
            "total_processing_time": 0.0
        }
    
    def _save_assessment_result(self, assessment_result: RiskAssessmentResult):
        """Save risk assessment result to a separate file"""
        try:
            # Create output directory if it doesn't exist
            output_dir = "risk_assessment_results"
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            # Generate filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"risk_assessment_{timestamp}.json"
            filepath = os.path.join(output_dir, filename)
            
            # Convert assessment result to dictionary
            result_dict = asdict(assessment_result)
            
            # Add metadata
            result_dict["metadata"] = {
                "agent_id": self.agent_id,
                "generated_at": datetime.now().isoformat(),
                "file_version": "1.0",
                "description": "Risk assessment result generated by RiskAssessmentAgent"
            }
            
            # Save to file
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(result_dict, f, indent=2, ensure_ascii=False)
            
            print(f"Risk assessment result saved to: {filepath}")
            
        except Exception as e:
            print(f"Error saving risk assessment result: {str(e)}")