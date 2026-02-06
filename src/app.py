import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.colors as pcolors
from pathlib import Path
import sys
import json
from itertools import cycle
import pyperclip
from streamlit_plotly_events import plotly_events
import numpy as np
import textwrap

# Add project root to sys.path
file_path = Path(__file__).resolve()
project_root = file_path.parent.parent
sys.path.append(str(project_root))

from src import config

# Page Config
st.set_page_config(
    page_title="Neural Networks Research Clustering",
    page_icon="🧠",
    layout="wide"
)

# Load Data
@st.cache_data
def load_data():
    if not config.CLUSTERED_DATA_PATH.exists():
        return None, None
    df = pd.read_pickle(config.CLUSTERED_DATA_PATH)
    
    # Load Topics
    topics = {}
    if config.TOPICS_PATH.exists():
        with open(config.TOPICS_PATH, 'r') as f:
            topics = json.load(f)

    # Preprocessing for display
    # Join list columns for cleaner display
    if 'authors' in df.columns:
        df['authors_str'] = df['authors'].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x))
    else:
        df['authors_str'] = ""
        
    if 'keywords' in df.columns:
        df['keywords_str'] = df['keywords'].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x))
    else:
        df['keywords_str'] = ""
        
    # Truncate abstract for hover
    df['abstract_short'] = df['abstract'].apply(lambda x: x[:200] + "..." if isinstance(x, str) and len(x) > 200 else x)
    
    # Map topics to dataframe
    df['topic_name'] = df['cluster'].apply(lambda c: topics.get(str(c), {}).get('theme name', f'Cluster {c}'))
    df['topic_desc'] = df['cluster'].apply(lambda c: topics.get(str(c), {}).get('theme description', ''))

    return df, topics

def main():
    st.title("🧠 Neural Networks Research Landscape (2024-2025)")
    st.markdown("Interactive visualization of research papers clustered by semantic similarity of their abstracts.")

    df, topics = load_data()

    if df is None:
        st.error(f"Data file not found at {config.CLUSTERED_DATA_PATH}. Please run the pipeline script first.")
        st.code("python scripts/run_pipeline.py", language="bash")
        return

    # Sidebar
    st.sidebar.header("Filters")
    
    # Copy to clipboard option
    enable_copy = st.sidebar.checkbox("Enable copy title to clipboard", value=False, help="Clicking a point will copy the paper title to your clipboard.")

    # Search
    search_query = st.sidebar.text_input("Search (Title/Abstract/Keywords)")
    
    # Cluster Filter
    # Create a mapping for display
    cluster_display_map = {c: f"{c}: {topics.get(str(c), {}).get('theme name', 'Unknown')}" for c in sorted(df['cluster'].unique())}
    all_clusters = sorted(df['cluster'].unique())
    
    selected_clusters = st.sidebar.multiselect(
        "Select Clusters", 
        all_clusters, 
        default=all_clusters,
        format_func=lambda x: cluster_display_map[x]
    )
    
    # Filtering Logic
    filtered_df = df[df['cluster'].isin(selected_clusters)]
    
    if search_query:
        query = search_query.lower()
        filtered_df = filtered_df[
            filtered_df['title'].str.lower().str.contains(query) |
            filtered_df['abstract'].str.lower().str.contains(query) |
            filtered_df['keywords_str'].str.lower().str.contains(query)
        ]

    st.sidebar.markdown(f"**Showing {len(filtered_df)} papers**")
    
    # Topic Details in Sidebar (Collapsible)
    if not filtered_df.empty:
        st.sidebar.markdown("---")
        with st.sidebar.expander("📖 Topic Insights", expanded=False):
            for c in selected_clusters:
                t_info = topics.get(str(c), {})
                st.markdown(f"### {t_info.get('theme name', f'Cluster {c}')}")
                st.caption(t_info.get('theme description', ''))
                st.divider()

    # View Switcher
    view_mode = st.radio("Display Mode", ["Scatter Map", "3D Scatter Map", "Topic Distribution"], horizontal=True, label_visibility="collapsed")

    # Dialog for Paper Details
    @st.dialog("📄 Paper Details")
    def show_paper_details(row, title_prefix=""):
        st.header(f"{title_prefix}{row['title']}")
        st.caption(f"**Date:** {row['publish_date']} | **Topic:** {row['topic_name']}")
        
        st.markdown("#### Abstract")
        st.write(row['abstract'])
        
        st.markdown("#### Authors")
        st.write(row['authors_str'])
        
        st.markdown("#### Keywords")
        st.write(row['keywords_str'])

    def handle_click(row, title_prefix=""):
        if enable_copy:
            try:
                pyperclip.copy(row['title'])
                st.toast(f"Copied: {row['title']}", icon="📋")
            except Exception as e:
                # Fallback or silent fail if clipboard is unavailable (e.g. server-side)
                st.toast(f"Clipboard error: {e}", icon="⚠️")
        show_paper_details(row, title_prefix)

    if not filtered_df.empty:
        # Reset index to ensure we can map back correctly from Plotly selection
        plot_df = filtered_df.reset_index(drop=False).rename(columns={'index': 'original_index'})
        
        # Generate Consistent Color Map
        unique_topics = sorted(plot_df['topic_name'].unique())
        palette = cycle(pcolors.qualitative.Alphabet)
        topic_color_map = {topic: next(palette) for topic in unique_topics}
        
        # Reverse map to find cluster ID from topic name (for centroid lookup)
        # Assuming 1-to-1 mapping mostly valid for display
        topic_to_cluster = {}
        for c, t_info in topics.items():
            topic_to_cluster[t_info.get('theme name')] = c

        common_scatter_props = dict(
            color='topic_name',
            color_discrete_map=topic_color_map,
            hover_name='title',
            custom_data=['original_index'],
            title="Semantic Cluster Map",
            height=750,
            template="plotly_white",
        )
        
        hover_data_config = {
            'topic_name': True,
            'topic_desc': False,
            'authors_str': False,
            'keywords_str': False,
            'abstract_short': False,
            'original_index': True
        }

        if view_mode == "Scatter Map":
            # --- Scatter Plot ---
            hover_data_2d = hover_data_config.copy()
            hover_data_2d.update({'x': False, 'y': False})
            
            fig = px.scatter(
                plot_df,
                x='x',
                y='y',
                hover_data=hover_data_2d,
                **common_scatter_props
            )
            
            fig.update_traces(
                marker=dict(size=8, opacity=0.7),
                unselected=dict(marker=dict(opacity=0.7)) 
            )
            fig.update_layout(showlegend=False)
            
            selection = st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode="points")

            if selection and selection['selection']['points']:
                point_data = selection['selection']['points'][0]
                original_idx = point_data['customdata'][0]
                selected_row = df.loc[original_idx]
                handle_click(selected_row)

        elif view_mode == "3D Scatter Map":
             # --- 3D Scatter Plot ---
            if 'x_3d' in plot_df.columns:
                hover_data_3d = hover_data_config.copy()
                hover_data_3d.update({'x_3d': False, 'y_3d': False, 'z_3d': False})

                fig = px.scatter_3d(
                    plot_df,
                    x='x_3d',
                    y='y_3d',
                    z='z_3d',
                    hover_data=hover_data_3d,
                    **common_scatter_props
                )
                
                fig.update_traces(marker=dict(size=4, opacity=0.7, line=dict(width=0)))
                fig.update_layout(
                    showlegend=False,
                    scene=dict(
                        xaxis=dict(showspikes=False),
                        yaxis=dict(showspikes=False),
                        zaxis=dict(showspikes=False),
                    ),
                    margin=dict(l=0, r=0, b=0, t=40) # Maximize space
                )

                # Revert to st.plotly_chart to fix white screen issue.
                # Streamlit's on_select support for 3D is limited, but we attempt it.
                st.caption("ℹ️ 3D view is optimized for exploration. For precise selection and copying, the 2D Scatter Map is recommended.")
                selection = st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode="points", height=750)
                
                if selection and selection['selection']['points']:
                    # 3D selection mapping can be tricky with native Streamlit, but logic is similar if it captures the event
                    try:
                        point_data = selection['selection']['points'][0]
                        # Plotly 3D traces might return different structure, but customdata logic usually holds
                        if 'customdata' in point_data:
                            original_idx = point_data['customdata'][0]
                            selected_row = df.loc[original_idx]
                            handle_click(selected_row)
                    except Exception as e:
                        # 3D selection often returns partial data or fails silently in Streamlit
                        pass
            else:
                st.warning("3D coordinates not found. Please re-run the pipeline.")

        else:
            # --- Topic Distribution (Bar Chart) ---
            st.markdown("### Topic Distribution")
            
            # Aggregate data
            bar_data = plot_df.groupby('topic_name').agg(
                count=('topic_name', 'size'),
                topic_desc=('topic_desc', 'first')
            ).reset_index().sort_values('count', ascending=True)
            
            # Wrap text for hover
            bar_data['topic_desc_wrapped'] = bar_data['topic_desc'].apply(
                lambda x: "<br>".join(textwrap.wrap(x, width=50)) if isinstance(x, str) else ""
            )

            # Create colored labels using HTML
            bar_data['colored_label'] = bar_data['topic_name'].apply(
                lambda t: f'<span style="color:{topic_color_map.get(t, "black")}">{t}</span>'
            )
            
            fig_bar = px.bar(
                bar_data,
                x='count',
                y='colored_label',
                orientation='h',
                title=None,
                height=700,
                template="plotly_white",
                hover_data=['topic_desc_wrapped']
            )
            
            fig_bar.update_layout(
                yaxis=dict(title=None),
                xaxis=dict(title="Paper Count"),
                showlegend=False,
                hoverlabel=dict(
                    align="left",
                    font_size=12
                )
            )
            fig_bar.update_traces(
                marker_color='lightgray',
                hovertemplate="<b>%{y}</b><br>Count: %{x}<br><br>%{customdata[0]}<extra></extra>"
            )
            
            selection = st.plotly_chart(fig_bar, use_container_width=True, on_select="rerun", selection_mode="points")
            
            if selection and selection['selection']['points']:
                try:
                    point_index = selection['selection']['points'][0]['point_index']
                    topic_name = bar_data.iloc[point_index]['topic_name']
                    
                    # Find cluster ID for this topic
                    cluster_id = topic_to_cluster.get(topic_name)
                    
                    if cluster_id:
                        cluster_info = topics.get(str(cluster_id), {})
                        centroid_idx = cluster_info.get('centroid_paper_index')
                        
                        if centroid_idx is not None:
                            central_paper = df.loc[centroid_idx]
                            handle_click(central_paper, title_prefix="[Cluster Center] ")
                        else:
                            st.toast(f"No centroid info found for cluster: {cluster_id}", icon="⚠️")
                    else:
                        st.toast(f"Could not map topic '{topic_name}' to a cluster ID.", icon="⚠️")

                except Exception as e:
                    st.toast(f"Error displaying details: {str(e)}", icon="❌")

    else:
        st.info("No papers match your filters.")

    # Data Table (Collapsible)
    with st.expander("📄 Detailed Paper List"):
        st.dataframe(
            filtered_df[['title', 'publish_date', 'topic_name', 'authors_str', 'keywords_str']],
            use_container_width=True,
            hide_index=True
        )

if __name__ == "__main__":
    main()
