# 架构文档 (Architecture Documentation)

## 1. 系统概述

本项目是一个针对神经网络领域学术论文的语义聚类与可视化系统。它通过深度学习模型将论文摘要转化为向量，利用无监督学习算法发现潜在的研究主题，并结合大语言模型（LLM）自动生成主题摘要，最终通过 Web 界面提供多维度的交互式探索体验。

## 2. 数据流架构 (Data Pipeline)

系统采用典型的 **ETL (Extract, Transform, Load)** 架构，将计算密集型任务与交互式展示任务分离，确保前端的高性能。

### 2.1 数据处理层 (Offline Processing)
位于 `src/processing.py` 和 `src/topic_extraction.py`。

1.  **数据摄入 (Ingestion)**:
    -   读取原始 JSON 数据 (`neural_networks_2024_2025.json`)。
    -   提取 Title 和 Abstract 作为特征文本。

2.  **特征嵌入 (Embedding)**:
    -   调用 **Alibaba Cloud DashScope API** (`text-embedding-v4`)。
    -   实现批量处理与本地缓存 (`embeddings.pkl`)，避免重复计费与耗时请求。

3.  **聚类与降维 (Clustering & Reduction)**:
    -   **KMeans**: 将高维向量聚类为 15 个簇 (Clusters)。
    -   **UMAP**: 
        -   降维至 2D (`x`, `y`)：用于平面散点图展示。
        -   降维至 3D (`x_3d`, `y_3d`, `z_3d`)：用于三维空间展示。
    -   结果存储于 `clustered_data.pkl`。

4.  **主题挖掘 (Topic Extraction)**:
    -   **中心点计算**: 计算每个簇的几何中心 (Centroid)，并找出距离中心最近的“代表性论文”。
    -   **LLM 总结**: 将代表性论文的标题与摘要输入 **Qwen-Plus** 模型，生成主题名称与简短描述。
    -   **预计算优化**: 将中心论文的索引 (`centroid_paper_index`) 预先计算并存入 `topics.json`，消除了前端运行时的数学计算开销。

### 2.2 应用表现层 (Presentation Layer)
位于 `src/app.py`。

-   **框架**: Streamlit + Plotly Express。
-   **设计模式**: 只读模式。前端不再加载原始 Embedding 大文件，仅读取处理后的 `clustered_data.pkl` (DataFrame) 和 `topics.json`。
-   **交互逻辑**:
    -   **视图切换**: 2D 散点图 / 3D 散点图 / 主题分布图（柱状图）。
    -   **联动机制**: 散点图与柱状图共享同一套颜色映射 (`topic_color_map`)。
    -   **钻取详情**: 利用 Streamlit 的 `@st.dialog` 实现模态浮窗，展示论文详情。

## 3. 目录结构

```text
.
├── data/
│   ├── raw/                  # 原始数据
│   └── processed/            # 处理后产物
│       ├── embeddings.pkl    # [大文件] 原始向量缓存
│       ├── clustered_data.pkl# [核心] 包含坐标、聚类ID的 DataFrame
│       └── topics.json       # [核心] LLM 生成的主题信息及中心论文索引
├── docs/                     # 文档
├── scripts/
│   └── run_pipeline.py       # 批处理入口脚本
├── src/
│   ├── app.py                # Streamlit 可视化应用
│   ├── config.py             # 路径与模型配置
│   ├── embedding.py          # Embedding API 封装
│   ├── processing.py         # 聚类与 UMAP 逻辑
│   └── topic_extraction.py   # LLM 交互与中心点计算
├── requirements.txt          # 项目依赖
└── README.md                 # 项目说明文档
```

## 4. 技术栈

-   **Language**: Python 3.12
-   **ML/Math**: Scikit-learn (KMeans), UMAP-learn, NumPy, Pandas
-   **LLM Service**: Alibaba DashScope (Qwen-Plus, Text-Embedding-v4)
-   **Visualization**: Streamlit, Plotly Express
