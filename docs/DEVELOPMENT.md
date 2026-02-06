# 开发文档 (Development Log)

本文档记录了项目从零构建到最终优化的完整开发历程，包括关键决策、遇到的技术挑战及解决方案。

## 1. 开发阶段

### 阶段一：基础设施搭建与原型 (Infrastructure & Prototype)
-   **目标**: 跑通数据链路，实现基础聚类。
-   **工作**:
    -   搭建项目骨架，配置 `requirements.txt`。
    -   封装阿里云 Embedding 接口，实现断点续传与缓存机制（极大地节省了调试时间）。
    -   集成 KMeans 和 UMAP，完成数据的初步清洗与向量化。
    -   实现基础版 Streamlit 2D 散点图。

### 阶段二：LLM 赋能与主题提取 (LLM Integration)
-   **目标**: 让聚类结果具有语义可解释性。
-   **工作**:
    -   设计 Prompt，要求 LLM (Qwen-Plus) 根据每个簇的采样论文总结 `theme name` 和 `description`。
    -   **挑战**: JSON 格式解析不稳定。
    -   **解决**: 增加异常捕获与重试逻辑，并在 Prompt 中强化格式约束。
    -   **优化**: 实现增量保存逻辑，避免长达十几分钟的任务因意外中断而前功尽弃。

### 阶段三：可视化升级与 3D 视图 (Visualization Upgrade)
-   **目标**: 提升交互体验，增加维度。
-   **工作**:
    -   引入 **3D UMAP**：修改 Pipeline 增加第3维坐标计算。
    -   在 Streamlit 中集成 `px.scatter_3d`。
    -   **挑战**: 3D 视图中鼠标划过产生黑色边框伪影，影响视觉。
    -   **解决**: 禁用 Plotly 3D 场景的 Spikes (`showspikes=False`) 并将 marker 线宽设为 0。

### 阶段四：交互优化与图表迭代 (Interaction Refinement)
-   **目标**: 解决交互死角，提升可用性。
-   **挑战**: 
    1.  饼图 (Pie Chart) 点击事件在 Streamlit `on_select` 中响应不可靠。
    2.  图例 (Legend) 占用过多屏幕空间。
-   **解决**:
    1.  **以柱代饼**: 将饼图替换为 **横向柱状图 (Horizontal Bar Chart)**，完美支持点击交互。
    2.  **颜色联动**: 使用 HTML 渲染柱状图标签颜色，使其兼具图例功能，删除了原生的 Plotly 图例。
    3.  **中心论文交互**: 点击柱状图自动定位该类别的几何中心论文。

### 阶段五：性能重构与消债 (Refactoring & Optimization)
-   **目标**: 消除技术债，确保代码轻量化。
-   **问题**: `app.py` 启动时加载巨大的 `embeddings.pkl` 并实时计算欧氏距离，导致内存飙升且响应延迟。
-   **解决**:
    -   将“中心论文查找”逻辑下沉至 `topic_extraction.py`（离线阶段）。
    -   在 `topics.json` 中预存 `centroid_paper_index`。
    -   **成果**: `app.py` 移除了对 `scikit-learn` 和 `numpy` 的重依赖，不再加载原始向量文件，启动速度大幅提升，代码逻辑更加清爽。

## 2. 关键经验总结

1.  **前后端分离思想**: 即使是本地 Streamlit 应用，也将计算（Pipeline）与展示（App）分离。前端只读预计算结果，能显著提升用户体验。
2.  **可视化交互的坑**: Streamlit 对 Plotly 的支持并非全能，特别是事件回调（Selections）。遇到饼图等支持不佳的图表时，及时更换为更稳健的图表类型（如柱状图）是明智之举。
3.  **缓存为王**: 对于 Embedding 和 LLM 调用这类耗时且昂贵的操作，文件级缓存（Pickle/JSON）是开发阶段的必需品。
