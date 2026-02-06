import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.colors as pcolors
from pathlib import Path
import sys
import json
from itertools import cycle
import pyperclip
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
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for compact buttons and color pickers
st.markdown("""
<style>
    div.stButton > button:first-child {
        padding: 0.25rem 0.5rem;
        min-height: 2rem;
        width: 100%;
    }
    div[data-testid="stSidebar"] hr {
        margin: 1rem 0;
    }
    /* Compact Color Picker */
    div[data-testid="stColorPicker"] {
        padding: 0;
        margin-bottom: 5px;
        display: flex;
        justify-content: center;
    }
    div[data-testid="stColorPicker"] > div {
        padding: 0;
    }
    div[data-testid="stColorPicker"] label {
        display: none;
    }
</style>
""", unsafe_allow_html=True)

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

    # Preprocessing
    for col in ['authors', 'keywords']:
        if col in df.columns:
            df[f'{col}_str'] = df[col].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x))
        else:
            df[f'{col}_str'] = ""
        
    df['abstract_short'] = df['abstract'].apply(lambda x: x[:200] + "..." if isinstance(x, str) and len(x) > 200 else x)
    
    # Map topics
    df['topic_name'] = df['cluster'].apply(lambda c: topics.get(str(c), {}).get('theme name', f'Cluster {c}'))
    df['topic_desc'] = df['cluster'].apply(lambda c: topics.get(str(c), {}).get('theme description', ''))

    return df, topics

# --- Callbacks ---
def toggle_cluster(c_id):
    if c_id in st.session_state.selected_clusters:
        st.session_state.selected_clusters.remove(c_id)
    else:
        st.session_state.selected_clusters.append(c_id)

def select_all_clusters(all_ids):
    st.session_state.selected_clusters = list(all_ids)

def deselect_all_clusters():
    st.session_state.selected_clusters = []

def update_topic_color(topic_name, picker_key):
    """Callback to update custom color from picker."""
    new_color = st.session_state[picker_key]
    st.session_state.custom_colors[topic_name] = new_color

def main():
    st.title("🧠 Neural Networks Research Landscape")
    
    df, topics = load_data()

    if df is None:
        st.error(f"Data file not found at {config.CLUSTERED_DATA_PATH}. Please run the pipeline script first.")
        st.code("python scripts/run_pipeline.py", language="bash")
        return

    # --- Global Setup ---
    all_clusters = sorted(df['cluster'].unique())
    unique_topics = sorted(df['topic_name'].unique())
    
    # Initialize Session State
    if 'selected_clusters' not in st.session_state:
        st.session_state.selected_clusters = list(all_clusters)
    
    if 'custom_colors' not in st.session_state:
        st.session_state.custom_colors = {}
        
    # Generate Base Colors
    palette = cycle(pcolors.qualitative.Alphabet) 
    base_color_map = {topic: next(palette) for topic in unique_topics}
    
    # Merge with Custom Colors
    final_topic_color_map = base_color_map.copy()
    final_topic_color_map.update(st.session_state.custom_colors)
    
    # --- Sidebar ---
    with st.sidebar:
        st.header("🔍 Filters")
        
        search_query = st.text_input("Search Papers", placeholder="Title, Abstract, Keywords...")
        st.divider()

        st.subheader("Clusters")
        
        # Control Buttons
        col_ctrl1, col_ctrl2 = st.columns(2)
        with col_ctrl1:
            st.button("Select All", on_click=select_all_clusters, args=(all_clusters,), use_container_width=True)
        with col_ctrl2:
            st.button("Clear", on_click=deselect_all_clusters, use_container_width=True)
        
        st.caption("Click number to toggle. Click color bar to change.")

        # Grid Layout
        columns_per_row = 4
        cols = st.columns(columns_per_row)
        
        for i, c_id in enumerate(all_clusters):
            col = cols[i % columns_per_row]
            
            # Data
            t_info = topics.get(str(c_id), {})
            t_name = t_info.get('theme name', f'Cluster {c_id}')
            t_desc = t_info.get('theme description', 'No description.')
            
            # Tooltip
            tooltip = f"Cluster {c_id}\nTopic: {t_name}\n\n{t_desc}"
            
            current_color = final_topic_color_map.get(t_name, "#888888")
            is_selected = c_id in st.session_state.selected_clusters
            
            with col:
                # 1. Color Picker
                picker_key = f"cp_{c_id}"
                st.color_picker(
                    "Pick Color", 
                    value=current_color, 
                    key=picker_key, 
                    on_change=update_topic_color, 
                    args=(t_name, picker_key)
                )
                
                # 2. Toggle Button
                label = f"✅ {c_id}" if is_selected else f"{c_id}"
                st.button(
                    label, 
                    key=f"btn_cluster_{c_id}", 
                    help=tooltip, 
                    on_click=toggle_cluster, 
                    args=(c_id,),
                    use_container_width=True
                )

        st.divider()
        enable_copy = st.checkbox("Enable Copy to Clipboard", value=False, help="Clicking a paper in the plot will copy its title.")
        
        st.markdown("---")
        st.caption(f"**Total Papers:** {len(df)}")
        st.caption(f"**Selected:** {len(st.session_state.selected_clusters)} clusters")

    # --- Filtering Logic ---
    filtered_df = df[df['cluster'].isin(st.session_state.selected_clusters)]
    
    if search_query:
        query = search_query.lower()
        filtered_df = filtered_df[
            filtered_df['title'].str.lower().str.contains(query) |
            filtered_df['abstract'].str.lower().str.contains(query) |
            filtered_df['keywords_str'].str.lower().str.contains(query)
        ]

    # --- Main Content ---
    
    view_mode = st.radio(
        "Display Mode", 
        ["Scatter Map (2D)", "Immersive Map (3D)", "Topic Distribution"], 
        horizontal=True, 
        label_visibility="hidden"
    )

    # Dialog for Paper Details
    @st.dialog("📄 Paper Details")
    def show_paper_details(row, title_prefix=""):
        st.subheader(f"{title_prefix}{row['title']}")
        
        # Topic with Color
        t_color = final_topic_color_map.get(row['topic_name'], 'black')
        st.markdown(
            f"🏷️ <span style='color:{t_color}; font-weight:bold; font-size:1.1em'>{row['topic_name']}</span>", 
            unsafe_allow_html=True
        )
        st.caption(f"📅 {row['publish_date']}")
        
        st.markdown("**Abstract**")
        st.write(row['abstract'])
        
        if row['authors_str']:
            st.markdown("**Authors**")
            st.caption(row['authors_str'])
            
        if row['keywords_str']:
            st.markdown("**Keywords**")
            st.caption(row['keywords_str'])

    def handle_click(row, title_prefix=""):
        if enable_copy:
            try:
                pyperclip.copy(row['title'])
                st.toast(f"Copied: {row['title']}", icon="📋")
            except Exception as e:
                st.toast(f"Clipboard unavailable: {e}", icon="⚠️")
        show_paper_details(row, title_prefix)

    if filtered_df.empty:
        st.warning("No papers match your current filters. Try selecting more clusters or clearing the search.")
        return

    # --- Visualization ---
    
    common_scatter_props = dict(
        color='topic_name',
        color_discrete_map=final_topic_color_map, 
        hover_name='title',
        custom_data=['index'], 
        title=None,
        height=700,
        template="plotly_white",
    )
    
    plot_df = filtered_df.copy()
    plot_df['original_index'] = plot_df.index
    common_scatter_props['custom_data'] = ['original_index']

    if view_mode == "Scatter Map (2D)":
        st.caption("Double-click to reset zoom. Select points to view details.")
        fig = px.scatter(
            plot_df,
            x='x',
            y='y',
            hover_data={'topic_name': True, 'x': False, 'y': False, 'original_index': False},
            **common_scatter_props
        )
        
        # Fix Opacity Issue & Highlight Strategy:
        # Plotly does NOT support changing 'symbol' (shape) for selected points.
        # Strategy:
        # 1. Unselected: Opacity 0.6 (Visible but slightly dimmed to show context).
        # 2. Selected: Opacity 1.0 + Size Increase (8->12). 
        # 3. Color: Retain original cluster color (do not overwrite in 'selected').
        fig.update_traces(
            marker=dict(size=8, opacity=0.8), # Base state
            unselected=dict(marker=dict(opacity=0.6)), # Context state
            selected=dict(marker=dict(opacity=1.0, size=12)) # Highlight state (Color inherits from trace)
        )
        
        fig.update_layout(
            showlegend=False, 
            margin=dict(l=0, r=0, t=0, b=0),
            clickmode='event+select' # Ensure clicking empty space clears selection
        )
        
        selection = st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode="points")
        
        if selection and selection['selection']['points']:
            point_data = selection['selection']['points'][0]
            original_idx = point_data['customdata'][0]
            handle_click(df.loc[original_idx])

    elif view_mode == "Immersive Map (3D)":
        if 'x_3d' in plot_df.columns:
            st.caption("Drag to rotate. Scroll to zoom.")
            fig = px.scatter_3d(
                plot_df,
                x='x_3d',
                y='y_3d',
                z='z_3d',
                hover_data={'topic_name': True, 'x_3d': False, 'y_3d': False, 'z_3d': False, 'original_index': False},
                **common_scatter_props
            )
            fig.update_traces(marker=dict(size=4, opacity=0.7, line=dict(width=0)))
            fig.update_layout(
                showlegend=False,
                scene=dict(xaxis=dict(showspikes=False), yaxis=dict(showspikes=False), zaxis=dict(showspikes=False)),
                margin=dict(l=0, r=0, t=0, b=0),
                clickmode='event+select'
            )
            st.plotly_chart(fig, use_container_width=True, height=700)
        else:
            st.warning("3D coordinates missing.")

    else: # Topic Distribution
        st.subheader("Topic Distribution")
        
        bar_data = plot_df.groupby('topic_name').agg(
            count=('topic_name', 'size'),
            topic_desc=('topic_desc', 'first')
        ).reset_index().sort_values('count', ascending=True)

        bar_data['colored_label'] = bar_data['topic_name'].apply(
            lambda t: f'<span style="color:{final_topic_color_map.get(t, "black")}">{t}</span>'
        )
        
        fig_bar = px.bar(
            bar_data,
            x='count',
            y='colored_label',
            orientation='h',
            hover_data={'topic_desc': True, 'colored_label': False},
            template="plotly_white",
            height=700
        )
        
        fig_bar.update_layout(
            yaxis=dict(title=None),
            xaxis=dict(title="Number of Papers"),
            showlegend=False
        )
        fig_bar.update_traces(
            marker_color='#e0e0e0',
            # Apply same logic to bars if needed, though selection visual is different for bars
            unselected=dict(marker=dict(opacity=1.0)), 
            selected=dict(marker=dict(opacity=1.0, color='gray'))
        )
        
        selection = st.plotly_chart(fig_bar, use_container_width=True, on_select="rerun", selection_mode="points")
        
        if selection and selection['selection']['points']:
            point_index = selection['selection']['points'][0]['point_index']
            topic_name = bar_data.iloc[point_index]['topic_name']
            
            topic_to_cluster = {topics[c]['theme name']: c for c in topics}
            cluster_id_str = topic_to_cluster.get(topic_name)
            
            if cluster_id_str:
                centroid_idx = topics.get(cluster_id_str, {}).get('centroid_paper_index')
                if centroid_idx is not None:
                    handle_click(df.loc[centroid_idx], title_prefix="[Cluster Representative] ")

    with st.expander("📄 View Filtered Papers List", expanded=False):
        st.dataframe(
            filtered_df[['title', 'publish_date', 'topic_name', 'authors_str']],
            use_container_width=True,
            hide_index=True
        )

if __name__ == "__main__":
    main()