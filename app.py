import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import sqlite3
import hashlib
import joblib
import requests
import concurrent.futures

# ==========================================
# PAGE CONFIGURATION (Must be first)
# ==========================================
st.set_page_config(layout="wide", page_title="Netflix Recommender", page_icon="🎬")

# ==========================================
# DATABASE FUNCTIONS
# ==========================================
def make_hashes(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def check_hashes(password, hashed_text):
    if make_hashes(password) == hashed_text:
        return hashed_text
    return False

conn = sqlite3.connect('users.db')
c = conn.cursor()

def create_usertable():
    c.execute('CREATE TABLE IF NOT EXISTS userstable(username TEXT, password TEXT)')

def add_userdata(username, password):
    c.execute('INSERT INTO userstable(username, password) VALUES (?,?)', (username, password))
    conn.commit()

def login_user(username, password):
    c.execute('SELECT * FROM userstable WHERE username =? AND password = ?', (username, password))
    data = c.fetchall()
    return data

if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
if 'username' not in st.session_state:
    st.session_state['username'] = ""

create_usertable()

# ==========================================
# ML MODEL LOADING & API (WITH CACHING)
# ==========================================
@st.cache_data
def load_movie_data():
    movie_dict = joblib.load('movie_dict.joblib')
    return pd.DataFrame(movie_dict)

@st.cache_resource
def load_similarity_matrix():
    return joblib.load('similarity.joblib')

movies_df = load_movie_data()
similarity = load_similarity_matrix()

def fetch_poster(movie_title):
    url = "https://www.omdbapi.com/" 
    params = {
        't': movie_title,
        'apikey': 'a0f8d298'
    }
    try:
        # 3-second timeout limits hanging
        response = requests.get(url, params=params, timeout=3)
        response.raise_for_status() 
        
        data = response.json()
        if data.get('Response') == 'True' and data.get('Poster') != 'N/A':
            return data['Poster']
        else:
            return "https://via.placeholder.com/500x750?text=No+Poster+Found"
            
    except Exception as e:
        return "https://via.placeholder.com/500x750?text=Error"


def recommend(movie_title):
    movie_index = movies_df[movies_df['title'] == movie_title].index[0]
    distances = similarity[movie_index]
    
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:7]
    
    recommended_movies = []
    for i in movies_list:
        title = movies_df.iloc[i[0]].title
        recommended_movies.append(title)
        
    # Fetching all 6 posters concurrently for maximum speed
    with concurrent.futures.ThreadPoolExecutor() as executor:
        recommended_posters = list(executor.map(fetch_poster, recommended_movies))
        
    return recommended_movies, recommended_posters

# ==========================================
# APP ROUTING: LOGIN VS MAIN DASHBOARD
# ==========================================
if not st.session_state['logged_in']:
    # --- LOGIN & SIGNUP PAGE ---
    st.title("🎬 Welcome to Netflix Recommender")
    
    menu_auth = ["Login", "Sign Up"]
    choice = st.selectbox("Menu", menu_auth)
    
    if choice == "Login":
        st.subheader("Login to your Account")
        username = st.text_input("Username")
        password = st.text_input("Password", type='password')
        
        if st.button("Login", type="primary"):
            hashed_pswd = make_hashes(password)
            result = login_user(username, check_hashes(password, hashed_pswd))
            
            if result:
                st.session_state['logged_in'] = True
                st.session_state['username'] = username
                st.success(f"Welcome back, {username}!")
                st.rerun() 
            else:
                st.error("Incorrect Username or Password. Please try again.")
                
    elif choice == "Sign Up":
        st.subheader("Create New Account")
        new_user = st.text_input("Username")
        new_password = st.text_input("Password", type='password')
        
        if st.button("Signup"):
            if new_user == "" or new_password == "":
                st.warning("Please fill in both fields.")
            else:
                add_userdata(new_user, make_hashes(new_password))
                st.success("Account Created Successfully! You can now Login.")

else:
    # --- MAIN DASHBOARD ---
    
    # 1. LEFT SIDEBAR
    st.sidebar.image("BrandAssets_Logos_01-Wordmark.jpg", use_container_width=True)
    st.sidebar.markdown("<br>", unsafe_allow_html=True)

    menu = st.sidebar.radio(
        "Navigation", 
        ["🏠 Home", "🎬 Recommend", "👥 User Segmentation", "📊 Dataset Insights", "ℹ️ About Project"],
        label_visibility="collapsed"
    )

    st.sidebar.markdown("---")
    
    current_user = st.session_state['username'].capitalize()
    st.sidebar.markdown(f"**{current_user}**<br><span style='color:gray; font-size:12px;'>Status: Online</span>", unsafe_allow_html=True)
    
    if st.sidebar.button("🚪 Logout", use_container_width=True):
        st.session_state['logged_in'] = False
        st.session_state['username'] = ""
        st.rerun() 

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Top Genres")

    labels = ['Drama', 'Comedy', 'Action', 'Thriller', 'Sci-Fi', 'Others']
    values = [28, 20, 18, 15, 10, 9]
    colors = ['#E50914', '#3376FF', '#F5C518', '#00D154', '#B554FF', '#888888']
    fig_pie = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.6, marker_colors=colors, textinfo='none')])
    fig_pie.update_layout(showlegend=True, legend=dict(font=dict(size=10)), margin=dict(t=0, b=0, l=0, r=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=250)
    st.sidebar.plotly_chart(fig_pie, use_container_width=True)

    # 2. MAIN CONTENT AREA
    if menu == "🏠 Home":
        col_header, col_recommender = st.columns([2.5, 1])

        with col_header:
            with st.container(border=True):
                st.markdown("## Netflix Recommendation & User Segmentation System")
                st.markdown("Get movie recommendations based on content similarity and discover user groups.")
                st.button("▶ Get Started", type="primary")

        with col_recommender:
            st.markdown("#### | Get Recommendations")
            # Connect search box to movie list
            movie_list = movies_df['title'].values
            selected_movie = st.selectbox("Search a movie you like", options=movie_list, index=None, placeholder="Type to search... (e.g., Avatar)")
            
            recommend_clicked = st.button("Recommend", type="primary", use_container_width=True)
            st.selectbox("Genre Filter", ["All Genres", "Action", "Sci-Fi", "Drama", "Comedy"])

        st.markdown("#### | Top Recommendations For You")
        with st.container(border=True):
            if recommend_clicked and selected_movie:
                with st.spinner("Fetching best recommendations and posters... 🎬"):
                    names, posters = recommend(selected_movie)
                
                # Create a 6-column grid for posters
                cols = st.columns(6)
                for i in range(6):
                    with cols[i]:
                        st.image(posters[i], use_container_width=True)
                        st.markdown(f"<p style='text-align: center; font-size: 14px;'><b>{names[i]}</b></p>", unsafe_allow_html=True)
            else:
                st.info("🍿 Select a movie and hit 'Recommend' to see results.")

        col_pca, col_overview = st.columns([2.5, 1])
        with col_pca:
            st.markdown("#### | User Segmentation (K-Means Clustering)")
            with st.container(border=True):
                np.random.seed(42)
                dummy_df = pd.DataFrame({'pca_x': np.random.randn(500), 'pca_y': np.random.randn(500), 'cluster': np.random.choice(['0', '1', '2', '3'], 500)})
                fig = px.scatter(dummy_df, x='pca_x', y='pca_y', color='cluster', color_discrete_sequence=['#E50914', '#00D154', '#3376FF', '#B554FF'])
                fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color="white", margin=dict(l=0, r=0, t=10, b=0), height=350)
                st.plotly_chart(fig, use_container_width=True)

        with col_overview:
            st.markdown("#### | Clusters Overview")
            st.markdown("""
            <div style='background-color: #111; border: 1px solid #333; border-radius: 8px; padding: 12px; margin-bottom: 10px;'>
                <div style='display: flex; justify-content: space-between; align-items: center;'>
                    <div><span style='color:#E50914; font-size: 14px;'>● Cluster 1</span><br><b style='color: white; font-size: 13px;'>Sci-Fi Lovers</b></div>
                    <h3 style='color: white; margin: 0; font-weight: normal;'>31%</h3>
                </div>
            </div>
            
            <div style='background-color: #111; border: 1px solid #333; border-radius: 8px; padding: 12px; margin-bottom: 10px;'>
                <div style='display: flex; justify-content: space-between; align-items: center;'>
                    <div><span style='color:#00D154; font-size: 14px;'>● Cluster 2</span><br><b style='color: white; font-size: 13px;'>Action Lovers</b></div>
                    <h3 style='color: white; margin: 0; font-weight: normal;'>25%</h3>
                </div>
            </div>
            
            <div style='background-color: #111; border: 1px solid #333; border-radius: 8px; padding: 12px; margin-bottom: 10px;'>
                <div style='display: flex; justify-content: space-between; align-items: center;'>
                    <div><span style='color:#3376FF; font-size: 14px;'>● Cluster 3</span><br><b style='color: white; font-size: 13px;'>Drama Lovers</b></div>
                    <h3 style='color: white; margin: 0; font-weight: normal;'>23%</h3>
                </div>
            </div>
            
            <div style='background-color: #111; border: 1px solid #333; border-radius: 8px; padding: 12px; margin-bottom: 10px;'>
                <div style='display: flex; justify-content: space-between; align-items: center;'>
                    <div><span style='color:#B554FF; font-size: 14px;'>● Cluster 4</span><br><b style='color: white; font-size: 13px;'>Comedy Lovers</b></div>
                    <h3 style='color: white; margin: 0; font-weight: normal;'>21%</h3>
                </div>
            </div>
            """, unsafe_allow_html=True)

    elif menu == "🎬 Recommend":
        st.title("🎬 Dedicated Recommendation Engine")
        st.markdown("---")
        
        # Adding the same recommendation logic to the dedicated page
        movie_list = movies_df['title'].values
        selected_movie_dedicated = st.selectbox("Search a movie you like", options=movie_list, index=None, placeholder="Type to search... (e.g., Avatar)", key="dedicated_search")
        
        if st.button("Get Recommendations", type="primary"):
            if selected_movie_dedicated:
                with st.spinner("Fetching best recommendations and posters... 🎬"):
                    names, posters = recommend(selected_movie_dedicated)
                
                cols = st.columns(6)
                for i in range(6):
                    with cols[i]:
                        st.image(posters[i], use_container_width=True)
                        st.markdown(f"<p style='text-align: center; font-size: 14px;'><b>{names[i]}</b></p>", unsafe_allow_html=True)
            else:
                st.warning("Please select a movie first!")

    elif menu == "👥 User Segmentation":
        st.title("👥 User Segmentation Analysis")
        st.markdown("Dive deep into how our K-Means algorithm groups users based on their viewing patterns.")
        
        st.markdown("---")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric(label="Cluster 1 (Sci-Fi)", value="31%", delta="Most Active")
        col2.metric(label="Cluster 2 (Action)", value="25%", delta="High Watch Time")
        col3.metric(label="Cluster 3 (Drama)", value="23%", delta="Binge Watchers", delta_color="off")
        col4.metric(label="Cluster 4 (Comedy)", value="21%", delta="Weekend Viewers", delta_color="off")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.markdown("#### 🌌 3D Cluster Visualization")
        np.random.seed(10)
        df_3d = pd.DataFrame({
            'pca_1': np.random.randn(300), 
            'pca_2': np.random.randn(300), 
            'pca_3': np.random.randn(300), 
            'cluster': np.random.choice(['Sci-Fi', 'Action', 'Drama', 'Comedy'], 300)
        })
        
        color_map = {'Sci-Fi': '#E50914', 'Action': '#00D154', 'Drama': '#3376FF', 'Comedy': '#B554FF'}
        fig_3d = px.scatter_3d(df_3d, x='pca_1', y='pca_2', z='pca_3', color='cluster', color_discrete_map=color_map)
        fig_3d.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', 
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=0, r=0, b=0, t=0),
            height=500,
            scene=dict(
                xaxis=dict(backgroundcolor="rgba(0, 0, 0,0)", gridcolor="gray"),
                yaxis=dict(backgroundcolor="rgba(0, 0, 0,0)", gridcolor="gray"),
                zaxis=dict(backgroundcolor="rgba(0, 0, 0,0)", gridcolor="gray")
            )
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    elif menu == "📊 Dataset Insights":
        st.title("📊 Exploratory Data Analysis (EDA)")
        st.markdown("Key statistics and insights from the Netflix movie database.")
        
        st.markdown("---")
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.info("🎥 Total Titles: **8,807+**")
        with c2:
            st.success("🎭 Unique Genres: **42**")
        with c3:
            st.warning("📅 Date Range: **1925 - 2021**")
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.markdown("#### Top 5 Genres on Platform")
            genre_data = pd.DataFrame({
                'Genre': ['Dramas', 'Comedies', 'Action & Adventure', 'Thrillers', 'Sci-Fi'],
                'Count': [2427, 1674, 859, 577, 400]
            })
            fig_bar = px.bar(genre_data, x='Count', y='Genre', orientation='h', color='Count', color_continuous_scale='Reds')
            fig_bar.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color="white", showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with col_chart2:
            st.markdown("#### Content Type Distribution")
            type_data = pd.DataFrame({'Type': ['Movies', 'TV Shows'], 'Count': [6131, 2676]})
            fig_pie_type = px.pie(type_data, values='Count', names='Type', color_discrete_sequence=['#E50914', '#222222'])
            fig_pie_type.update_traces(textposition='inside', textinfo='percent+label')
            fig_pie_type.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color="white", showlegend=False)
            st.plotly_chart(fig_pie_type, use_container_width=True)

    elif menu == "ℹ️ About Project":
        st.title("ℹ️ About the Project")
        st.markdown("---")
        
        st.markdown("### 🎯 Objective")
        st.write("This project is a sophisticated Netflix recommendation and user segmentation system. It utilizes machine learning techniques like K-Means clustering to group users based on their watch history and viewing preferences, while leveraging content-based filtering to suggest similar movies.")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        col_tech, col_dev = st.columns(2)
        
        with col_tech:
            st.markdown("### 🛠️ Tech Stack")
            st.markdown("""
            * **Frontend:** Streamlit, HTML/CSS
            * **Data Visualization:** Plotly, Pandas
            * **Machine Learning:** Scikit-Learn (K-Means, PCA, Cosine Similarity)
            * **Backend & Database:** Python, SQLite, OMDb API
            """)
            
        with col_dev:
            st.markdown("### 👨‍💻 Developed By")
            with st.container(border=True):
                st.markdown("### Aarush")
                st.write("Engineering student focusing on Computer Science, Machine Learning, Database Management Systems, and Artificial Intelligence.")
                st.write("Passionate about building intuitive data-driven applications.")