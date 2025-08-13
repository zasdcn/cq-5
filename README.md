# 多智能体灾害分析系统 (Multi-Agent Disaster Analysis System)

## 项目简介

这是一个基于多智能体架构的灾害分析系统，能够自动分析图像中的灾害类型，并提供风险评估和应对建议。系统采用模块化设计，包含数据分析、数据融合、风险评估三个核心智能体，通过协调器统一管理工作流程。

## 系统架构

### 核心组件

1. **智能体协调器** (`agent_coordinator.py`)
   - 管理和协调多个智能体的协作
   - 控制整个分析工作流程
   - 提供任务状态跟踪和结果导出

2. **数据分析智能体** (`data_analysis_agent.py`)
   - 负责单张图片和批量图片的灾害分析
   - 调用图像分析引擎进行特征提取
   - 提供分析统计和性能监控

3. **数据融合智能体** (`data_fusion_agent.py`)
   - 汇总和融合多个图片分析结果
   - 计算综合风险评分
   - 生成空间分布分析

4. **风险评估智能体** (`risk_assessment_agent.py`)
   - 执行综合风险评估
   - 进行空间分析和影响评估
   - 生成应对建议和行动计划

5. **图像分析引擎** (`dataset_analysis.py`)
   - 基于颜色和纹理特征进行灾害检测
   - 支持火灾、洪水、地震、滑坡等灾害类型识别
   - 计算置信度和受影响面积

6. **LLM接口管理器** (`llm_interface.py`)
   - 统一管理大型语言模型调用
   - 提供智能文本生成服务
   - 支持建议生成、摘要生成等功能

## 功能特性

- ? **多灾害类型检测**: 支持火灾、洪水、地震、滑坡、正常场景识别
- ? **智能特征分析**: 基于颜色和纹理特征的深度分析
- ? **风险评估**: 综合风险评分和等级划分
- ? **空间分析**: 灾害空间分布和影响范围分析
- ? **LLM增强**: 智能生成分析描述和应对建议
- ? **批量处理**: 支持文件夹批量图片分析
- ? **实时监控**: 任务状态跟踪和性能监控
- ? **结果导出**: JSON格式的详细分析报告

## 项目结构

```
CQ-05/
├── agent_coordinator.py          # 智能体协调器
├── data_analysis_agent.py         # 数据分析智能体
├── data_fusion_agent.py           # 数据融合智能体
├── risk_assessment_agent.py       # 风险评估智能体
├── dataset_analysis.py            # 图像分析引擎
├── llm_interface.py               # LLM接口管理器
├── 智能体函数文档.md               # 详细函数文档
├── 数据集/                        # 测试数据集
│   ├── 1/                         # 数据集1
│   └── 2/                         # 数据集2
├── 分析结果/                      # 分析结果存储
├── 可参考的文献/                  # 参考文献
└── README.md                      # 项目说明文档
```

## 安装和使用

### 环境要求

- Python 3.8+
- PIL (Pillow)
- NumPy
- OpenAI API (可选，用于LLM功能)

### 安装步骤

1. 克隆项目
```bash
git clone https://github.com/zasdcn/cq-5.git
cd cq-5
```

2. 创建虚拟环境
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# 或
source .venv/bin/activate  # Linux/Mac
```

3. 安装依赖
```bash
pip install pillow numpy openai
```

### 使用示例

```python
from agent_coordinator import AgentCoordinator

# 创建协调器
coordinator = AgentCoordinator("main_coordinator")

# 分析文件夹中的图片
task_id = coordinator.process_folder("数据集/1", "disaster_analysis")

# 获取任务状态
status = coordinator.get_task_status(task_id)
print(f"任务状态: {status['status']}")

# 导出结果
coordinator.export_task_result(task_id, "analysis_result.json")
```

## 技术特点

### 多智能体协作
- 采用消息传递机制实现智能体间通信
- 标准化的消息接口确保系统可扩展性
- 完善的错误处理和降级机制

### 智能分析算法
- 基于颜色特征的灾害类型识别
- 纹理复杂度分析和边缘检测
- 多特征融合的置信度计算

### LLM集成
- 智能生成分析描述和建议
- 支持多种LLM提供商
- 降级处理确保系统稳定性

## 开发文档

详细的函数文档请参考 [智能体函数文档.md](智能体函数文档.md)，包含：
- 每个智能体的详细函数说明
- 参数和返回值描述
- 系统工作流程图
- 智能体协作模式

## 贡献指南

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开 Pull Request

## 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 联系方式

如有问题或建议，请通过以下方式联系：
- GitHub Issues: [https://github.com/zasdcn/cq-5/issues](https://github.com/zasdcn/cq-5/issues)
- 项目主页: [https://github.com/zasdcn/cq-5](https://github.com/zasdcn/cq-5)

## 更新日志

### v1.0.0 (2024-01-XX)
- 初始版本发布
- 实现多智能体灾害分析系统
- 支持五种灾害类型检测
- 集成LLM智能文本生成
- 完整的文档和示例代码

---

## 手动上传说明

由于网络连接问题，自动推送到GitHub失败。请按以下步骤手动上传：

### 方法1: 使用GitHub网页界面
1. 访问 https://github.com/zasdcn/cq-5
2. 点击 "uploading an existing file" 或 "Add file" > "Upload files"
3. 将项目文件夹中的所有文件拖拽到页面中
4. 添加提交信息: "Initial commit: Multi-agent disaster analysis system"
5. 点击 "Commit changes"

### 方法2: 重试Git推送
当网络条件改善时，在项目目录下运行：
```bash
git push -u origin master
```

### 方法3: 使用GitHub Desktop
1. 下载并安装 GitHub Desktop
2. 选择 "Add an Existing Repository from your Hard Drive"
3. 选择项目文件夹
4. 点击 "Publish repository" 并选择正确的仓库

项目已经完成本地Git初始化，包含完整的提交历史，可以随时推送到远程仓库。