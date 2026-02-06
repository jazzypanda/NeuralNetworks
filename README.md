# Neural Networks Research Clustering

![Status](https://img.shields.io/badge/Status-Completed-success)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-FF4B4B)
![Plotly](https://img.shields.io/badge/Plotly-5.24+-3F4F75)

这是一个针对 1800+ 篇神经网络研究论文的语义分析与可视化工具。它利用大语言模型（LLM）和非监督学习算法，将海量论文自动聚类为具象的研究主题，并提供交互式的 2D/3D 可视化界面。

本工具旨在帮助研究人员快速纵览领域全景，发现潜在的研究热点与趋势。

## 📸 界面预览

| 2D 语义地图 | 3D 沉浸视图 |
| :---: | :---: |
| *2D Scatter Plot exhibiting semantic clusters* | *Interactive 3D view for deeper exploration* |

| 主题分布 | 智能详情 |
| :---: | :---: |
| *Horizontal bar chart for topic distribution* | *Modal dialog showing paper details* |

## ✨ 主要功能

*   **🧠 自动化语义聚类**: 使用 Alibaba Text-Embedding-v4 将论文摘要向量化，通过 KMeans 自动聚类，无需人工标注。
*   **🤖 AI 主题生成**: 集成 Qwen-Plus 大模型，自动阅读每个聚类的代表性论文（Centroids），生成精准的主题名称与摘要。
*   **📊 多维可视化**:
    *   **2D 语义地图**: 经典的平面散点图，使用 UMAP 降维，直观展示领域分布。
    *   **3D 沉浸视图**: 支持旋转、缩放的 3D 空间视图，探索更细微的数据结构。
    *   **主题分布图**: 交互式横向柱状图，既展示占比，又充当动态图例。
*   **🖱️ 深度交互**:
    *   **全局颜色联动**: 散点图与图表使用统一的颜色编码系统，视觉体验一致。
    *   **智能详情浮窗**: 点击散点或柱状图标签，即可弹窗查看论文详情。
    *   **中心论文定位**: 点击主题柱状图，自动定位并展示该聚类几何中心的“代表性论文”。

## 🚀 快速开始

### 1. 环境准备

确保已安装 Python 3.10+。

```bash
# 安装依赖
pip install -r requirements.txt
```

### 2. 配置 API Key

本项目依赖阿里云 DashScope 服务（用于 Embedding 和 LLM 总结）。

```bash
# Linux/macOS
export DASHSCOPE_API_KEY="your-api-key-here"

# Windows (PowerShell)
$env:DASHSCOPE_API_KEY="your-api-key-here"
```

### 3. 数据处理 (Pipeline)

初次运行或数据更新时，需执行处理管道。该步骤会生成向量、执行聚类、计算降维坐标并提取主题。

```bash
python3 scripts/run_pipeline.py
```
> **提示**: 脚本包含断点续传机制。处理 1800 篇论文通常耗时约 2-5 分钟（取决于 API 速率）。生成的中间数据会保存在 `data/processed/` 目录下。

### 4. 启动可视化 (Web App)

```bash
streamlit run src/app.py
```
启动后浏览器将自动打开 `http://localhost:8501`。

## 📂 项目结构

```text
.
├── data/
│   ├── raw/                  # 原始输入数据 (JSON)
│   └── processed/            # 处理后的中间产物 (Pickle/JSON)
├── docs/                     # 详细开发与架构文档
├── scripts/
│   └── run_pipeline.py       # 数据处理流水线入口
├── src/
│   ├── app.py                # Streamlit 前端主程序
│   ├── embedding.py          # 向量化处理模块
│   ├── processing.py         # 聚类与降维算法模块
│   └── topic_extraction.py   # LLM 主题提取模块
├── requirements.txt          # 项目依赖列表
└── README.md                 # 项目说明文档
```

## 📖 更多文档

更多详细的技术实现细节请参阅 `docs/` 目录：

-   [🏛️ 架构文档 (ARCHITECTURE.md)](docs/ARCHITECTURE.md): 系统设计、数据流与目录结构说明。
-   [💻 开发文档 (DEVELOPMENT.md)](docs/DEVELOPMENT.md): 开发历程、技术决策与优化记录。

## 🛠️ 技术栈

| 组件 | 技术选型 | 用途 |
| :--- | :--- | :--- |
| **语言** | Python 3.12 | 核心开发语言 |
| **前端** | Streamlit | 快速构建交互式 Web 应用 |
| **可视化** | Plotly Express | 高性能 2D/3D 交互图表 |
| **模型服务** | Alibaba DashScope | Qwen-Plus (LLM) & Text-Embedding-v4 |
| **机器学习** | Scikit-learn, UMAP | KMeans 聚类, 降维算法 |
| **数据处理** | Pandas, NumPy | 数据清洗与科学计算 |

## ❓ 常见问题

**Q: 为什么 3D 视图中没有显示图例？**
A: 为了保持 3D 视图的清爽，我们移除了原生的 Plotly 图例。请使用右侧的“Topic Distribution”柱状图作为交互式图例，它与散点图颜色一一对应。

**Q: 数据处理中断了怎么办？**
A: `run_pipeline.py` 支持断点续传。直接重新运行脚本即可，它会跳过已生成的 Embedding 和已提取的主题。

## 📄 License

[MIT License](LICENSE)