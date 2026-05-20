import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from streamlit_option_menu import option_menu

pd.set_option("styler.render.max_elements", 100000)
pd.set_option('display.max_columns', None)

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Clean text for main title */
    .stApp > header {background-color: transparent;}
    h1 {
        color: #2E86AB;
        font-weight: 800;
        margin-bottom: 0px;
    }
    
    /* Global Background and Fonts */
    .stApp {
        background-color: #FFFFFF;
        font-family: 'Inter', sans-serif;
    }
    
    /* Card-like metrics */
    div[data-testid="stMetricValue"] {
        font-size: 2.2rem;
        color: #2E86AB;
        background-color: #F8F9FA;
        padding: 1rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #E9ECEF;
    }
    div[data-testid="stMetricLabel"] {
        text-align: center;
        font-size: 1rem;
        font-weight: 600;
        color: #495057;
        margin-bottom: 5px;
    }
    
    /* Better buttons */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    /* Styling expanders and containers */
    .streamlit-expanderHeader {
        background-color: #F0F2F6;
        border-radius: 8px;
        color: #31333F;
    }
</style>
""", unsafe_allow_html=True)

st.title("🔍 Credit Card Fraud Detection")
st.markdown("""
This application demonstrates an end-to-end machine learning pipeline for detecting credit card fraud using anomaly detection techniques.
The project uses advanced algorithms like Isolation Forest and One-Class SVM to identify potentially fraudulent transactions.
""")

pipeline_step = option_menu(
    menu_title=None,
    options=[
        "1. Preprocessing", 
        "2. EDA",
        "3. Training",
        "4. Evaluation",
        "5. Prediction"
    ],
    icons=["cloud-upload", "bar-chart", "robot", "graph-up", "bullseye"],
    menu_icon="cast",
    default_index=0,
    orientation="horizontal",
    styles={
        "container": {"padding": "5px", "background-color": "#F0F2F6", "border-radius": "10px", "margin-top": "10px", "margin-bottom": "20px"},
        "icon": {"color": "#2E86AB", "font-size": "18px"},
        "nav-link": {"font-size": "14px", "text-align": "center", "margin": "0px", "--hover-color": "#E2E6EA", "color": "#495057", "padding": "10px"},
        "nav-link-selected": {"background-color": "#2E86AB", "color": "white", "font-weight": "bold"},
    }
)

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3790/3790076.png", width=80)
    st.header("⚙️ Model Settings")
    model_choice = st.selectbox(
        "Select Model",
        ["Isolation Forest", "One-Class SVM"]
    )
    
    if model_choice == "Isolation Forest":
        contamination = st.slider("Contamination Factor", 0.01, 0.1, 0.01)
        n_estimators = st.slider("Number of Estimators", 50, 200, 100)
    else:
        nu = st.slider("Nu Parameter", 0.01, 0.1, 0.01)
        kernel = st.selectbox("Kernel", ["rbf", "linear", "poly"])

if pipeline_step == "1. Preprocessing":
    st.header("📥 Data Upload & Preprocessing")
    
    @st.cache_data
    def load_data(file_path_or_buffer):
        return pd.read_csv(file_path_or_buffer)

    st.info("💡 You can upload your own dataset or use the default Kaggle Credit Card dataset.")
    
    use_default = st.button("🚀 Load Default Dataset", type="primary", use_container_width=True)
    st.markdown("---")
    uploaded_file = st.file_uploader("Or Upload your CSV file", type="csv")
    
    if use_default:
        st.session_state['use_default'] = True

    if uploaded_file is not None:
        st.session_state['use_default'] = False
        
    df = None
    if uploaded_file:
        df = load_data(uploaded_file)
    elif st.session_state.get('use_default', False):
        try:
            df = load_data("02_Data/creditcard.csv")
            st.success("Loaded default dataset successfully!")
        except Exception as e:
            st.error(f"Could not load default dataset: {e}")

    if df is not None:
        
        st.subheader("Preprocessing Options")
        col1, col2 = st.columns(2)
        
        with col1:
            scaling_method = st.selectbox(
                "Scaling Method",
                ["RobustScaler", "StandardScaler", "None"]
            )
            
        with col2:
            handle_missing = st.selectbox(
                "Handle Missing Values",
                ["Median", "Mean", "Drop", "None"]
            )
            
        @st.cache_data
        def convert_df(df):
            return df.to_csv(index=False).encode('utf-8')
        
        if st.button("Apply Preprocessing", type="primary"):
            with st.spinner("Preprocessing data..."):
                df = df.copy()
                if handle_missing != "None":
                    if handle_missing == "Drop":
                        df = df.dropna()
                    elif handle_missing == "Median":
                        num_cols = df.select_dtypes(include=[np.number]).columns
                        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
                    else:
                        num_cols = df.select_dtypes(include=[np.number]).columns
                        df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
                
                # Save unscaled data for EDA
                st.session_state['unscaled_data'] = df.copy()
                
                # Apply scaling
                if scaling_method != "None":
                    feature_cols = df.columns.drop('Class') if 'Class' in df.columns else df.columns
                    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns
                    if scaling_method == "RobustScaler":
                        scaler = RobustScaler()
                    else:
                        scaler = StandardScaler()
                    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
                    st.session_state['scaler'] = scaler
                    st.session_state['scaled_cols'] = numeric_cols
                else:
                    if 'scaler' in st.session_state:
                        del st.session_state['scaler']
                    if 'scaled_cols' in st.session_state:
                        del st.session_state['scaled_cols']
                
                st.session_state['preprocessed_data'] = df
                st.session_state['preprocessing_done'] = True
                
        if st.session_state.get('preprocessing_done', False) and 'preprocessed_data' in st.session_state:
            st.success("✅ Preprocessing complete!")
            
            st.subheader("Preprocessed Data Preview")
            try:
                st.dataframe(st.session_state['preprocessed_data'].head())
            except Exception:
                st.dataframe(st.session_state['preprocessed_data'].head().astype(str))
            
            csv = convert_df(st.session_state['preprocessed_data'])
            st.download_button(
                "Download Preprocessed Data",
                csv,
                "preprocessed_data.csv",
                "text/csv",
                type="primary"
            )

elif pipeline_step == "2. EDA":
    st.header("📊 Exploratory Data Analysis")
    
    if 'preprocessed_data' not in st.session_state:
        st.warning("⚠️ Please upload and preprocess data first!")
    else:
        df = st.session_state.get('unscaled_data', st.session_state['preprocessed_data'])
        
        # Optimization: Sample data for visualization if it's too large
        # This prevents WebSocketClosedError and browser lag
        if len(df) > 50000:
            st.info(f"💡 Large dataset detected ({len(df):,} rows). Sampling 50,000 points for visualization to ensure stability.")
            plot_df = df.sample(50000, random_state=42)
        else:
            plot_df = df

        
        # Data Overview with enhanced metrics
        st.subheader("📈 Data Overview")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Samples", f"{len(df):,}")
        with col2:
            st.metric("Features", len(df.columns))
        with col3:
            st.metric("Missing Values", f"{df.isnull().sum().sum():,}")
        with col4:
            if 'Class' in df.columns and pd.api.types.is_numeric_dtype(df['Class']):
                fraud_percentage = (df['Class'].sum() / len(df)) * 100
                st.metric("Fraud Percentage", f"{fraud_percentage:.2f}%")
        
        st.subheader("📊 Statistical Summary")
        col1, col2 = st.columns(2)
        with col1:
            st.write("Descriptive Statistics")
            try:
                st.dataframe(df.describe())
            except Exception:
                st.dataframe(df.describe().astype(str))
        with col2:
            if 'Class' in df.columns:
                st.write("Class Distribution")
                class_dist = df['Class'].value_counts()
                fig = px.pie(values=class_dist.values, 
                           names=['Normal', 'Fraud'],
                           title="Transaction Distribution",
                           color_discrete_sequence=['#00CC96', '#EF553B'])
                st.plotly_chart(fig, width='stretch')

        
     
        st.subheader("🔍 Feature Analysis")
        
        numeric_cols_for_analysis = df.select_dtypes(include=[np.number]).columns.tolist()
        col1, col2, col3 = st.columns(3)
        with col1:
            feature = st.selectbox("Select Feature for Analysis", numeric_cols_for_analysis)
        with col2:
            show_by_class = st.checkbox("Show Distribution by Class", value=True)
        with col3:
            use_log = st.checkbox("Use Logarithmic Scale (Y-axis)", value=False)
        
        st.write("#### Distribution Analysis")
        col1, col2 = st.columns(2)
        with col1:
            if show_by_class and 'Class' in plot_df.columns:
                fig = px.histogram(plot_df, x=feature, color='Class',
                                 title=f"Distribution of {feature} by Class (Sampled)",
                                 color_discrete_map={0: '#00CC96', 1: '#EF553B'},
                                 marginal="box",
                                 log_y=use_log)
            else:
                fig = px.histogram(plot_df, x=feature,
                                 title=f"Distribution of {feature} (Sampled)",
                                 marginal="box",
                                 log_y=use_log)
            fig.update_layout(bargap=0.1)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if show_by_class and 'Class' in plot_df.columns:
                plot_df_temp = plot_df.copy()
                plot_df_temp['Class_Name'] = plot_df_temp['Class'].map({0: 'Normal', 1: 'Fraud'}).astype(str)
                fig = px.box(plot_df_temp, x='Class_Name', y=feature, color='Class_Name',
                           title=f"Box Plot of {feature} by Class (Sampled)",
                           color_discrete_map={'Normal': '#00CC96', 'Fraud': '#EF553B'},
                           labels={'Class_Name': 'Transaction Class'},
                           log_y=use_log)
            else:
                plot_df_temp = plot_df.copy()
                plot_df_temp['Data'] = 'All Transactions'
                fig = px.box(plot_df_temp, x='Data', y=feature,
                           title=f"Box Plot of {feature} (Sampled)",
                           labels={'Data': ''},
                           log_y=use_log)
            st.plotly_chart(fig, use_container_width=True)
       
        st.write("#### Feature Statistics")
        col1, col2, col3 = st.columns(3)
        with col1:
            if pd.api.types.is_numeric_dtype(df[feature]):
                mean_val = f"{df[feature].mean():.2f}"
                skew_val = f"{df[feature].skew():.2f}"
            else:
                mean_val = "N/A"
                skew_val = "N/A"
            st.metric("Mean", mean_val)
            st.metric("Skewness", skew_val)
        with col2:
            if pd.api.types.is_numeric_dtype(df[feature]):
                median_val = f"{df[feature].median():.2f}"
                kurt_val = f"{df[feature].kurtosis():.2f}"
            else:
                median_val = "N/A"
                kurt_val = "N/A"
            st.metric("Median", median_val)
            st.metric("Kurtosis", kurt_val)
        with col3:
            if pd.api.types.is_numeric_dtype(df[feature]):
                std_val = f"{df[feature].std():.2f}"
            else:
                std_val = "N/A"
            st.metric("Std Dev", std_val)
            missing_pct = (df[feature].isnull().sum() / len(df)) * 100
            st.metric("Missing Values", f"{missing_pct:.2f}%")
        
        st.subheader("🔗 Correlation Analysis")
        
        corr = df.corr(numeric_only=True)
        
        col1, col2 = st.columns(2)
        with col1:
            corr_threshold = st.slider("Correlation Strength Threshold", 0.0, 1.0, 0.5)
        with col2:
            sort_by_feature = st.checkbox("Sort by Selected Feature", value=True)
        
        if sort_by_feature:
            corr_with_feature = corr[feature].sort_values(ascending=False)
            strong_corr = corr_with_feature[abs(corr_with_feature) > corr_threshold]
            if len(strong_corr) > 0:
                st.write(f"#### Strong Correlations with {feature}")
                fig = px.bar(
                    x=strong_corr.index,
                    y=strong_corr.values,
                    title=f"Features Correlated with {feature} (|correlation| > {corr_threshold})",
                    labels={'x': 'Feature', 'y': 'Correlation Coefficient'}
                )
                fig.update_traces(marker_color=['#EF553B' if x < 0 else '#00CC96' for x in strong_corr.values])
                st.plotly_chart(fig)
        
        # Full Correlation Matrix
        st.write("#### Correlation Matrix Heatmap")
        fig = px.imshow(
            corr,
            title="Feature Correlation Matrix",
            color_continuous_scale="RdBu",
            aspect="auto"
        )
        fig.update_layout(height=800)
        st.plotly_chart(fig, use_container_width=True)
        
        if any(df.columns.str.contains('time', case=False)) or any(df.columns.str.contains('date', case=False)):
            st.subheader("📅 Time Series Analysis")
            time_cols = df.columns[df.columns.str.contains('time', case=False) | df.columns.str.contains('date', case=False)]
            time_col = st.selectbox("Select Time Column", time_cols)
            
            try:
                df_time = df.copy()
                df_time[time_col] = pd.to_datetime(df_time[time_col], errors='coerce')
                df_time = df_time.dropna(subset=[time_col]).set_index(time_col)
                
                if 'Class' in df_time.columns and pd.api.types.is_numeric_dtype(df_time['Class']):
                    daily_fraud = df_time[df_time['Class'] == 1].resample('D').size()
                    daily_normal = df_time[df_time['Class'] == 0].resample('D').size()
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=daily_normal.index, y=daily_normal.values,
                                           name='Normal', line=dict(color='#00CC96')))
                    fig.add_trace(go.Scatter(x=daily_fraud.index, y=daily_fraud.values,
                                           name='Fraud', line=dict(color='#EF553B')))
                    fig.update_layout(title="Daily Transaction Patterns",
                                    xaxis_title="Date",
                                    yaxis_title="Number of Transactions")
                    st.plotly_chart(fig, width='stretch')

            except:
                st.warning("⚠️ Could not parse time column for analysis")

elif pipeline_step == "3. Training":
    st.header("🤖 Model Training")
    
    if 'preprocessed_data' not in st.session_state:
        st.warning("⚠️ Please upload and preprocess data first!")
    else:
        df = st.session_state['preprocessed_data']
        
        # Training settings
        st.subheader("Training Settings")
        test_size = st.slider("Test Set Size", 0.1, 0.4, 0.2)
        max_train_samples = st.slider("Max Training Samples (for One‑Class SVM)", min_value=1000, max_value=50000, value=20000, step=1000)
        
        if st.button("Train Model", type="primary"):
            with st.spinner("Training model..."):
                # Prepare data
                feature_cols = df.columns.drop('Class') if 'Class' in df.columns else df.columns
                X = df[feature_cols].select_dtypes(include=[np.number])
                
                # Split data
                X_train, X_test = train_test_split(X, test_size=test_size, random_state=42)
                
                # Train model
                if model_choice == "Isolation Forest":
                    model = IsolationForest(
                        contamination=contamination,
                        n_estimators=n_estimators,
                        random_state=42
                    )
                else:
                    model = OneClassSVM(
                        kernel=kernel,
                        nu=nu
                    )
                # Down‑sample training data for One‑Class SVM to avoid long hangs
                if model_choice == "One-Class SVM" and len(X_train) > max_train_samples:
                    X_train = X_train.sample(max_train_samples, random_state=42)
                
                model.fit(X_train)
                
                # Save model and data
                st.session_state['model'] = model
                st.session_state['X_test'] = X_test
                st.session_state['model_trained'] = True

        if st.session_state.get('model_trained', False):
            st.success("✅ Model training complete!")

        if 'model' in st.session_state:
            import io
            
            buffer = io.BytesIO()
            joblib.dump(st.session_state['model'], buffer)
            
            st.download_button(
                label="💾 Download Trained Model",
                data=buffer.getvalue(),
                file_name="trained_model.joblib",
                mime="application/octet-stream",
                type="primary"
            )

elif pipeline_step == "4. Evaluation":
    st.header("📈 Model Evaluation")
    
    if 'model' not in st.session_state or 'X_test' not in st.session_state:
        st.warning("⚠️ Please train a model first!")
    else:
        model = st.session_state['model']
        X_test = st.session_state['X_test']
        
        # Make predictions and convert to binary format (0 for normal, 1 for anomaly)
        predictions = model.predict(X_test)
        predictions = np.where(predictions == -1, 1, 0)  # Convert -1 to 1 (anomaly) and 1 to 0 (normal)
        
        # Calculate metrics if we have actual labels
        if 'preprocessed_data' in st.session_state and 'Class' in st.session_state['preprocessed_data'].columns:
            y_test = st.session_state['preprocessed_data'].loc[X_test.index, 'Class'].astype(int)
            
            # Display confusion matrix
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y_test, predictions, labels=[0, 1])
            
            # Create confusion matrix using go.Figure
            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Normal', 'Fraud'],
                y=['Normal', 'Fraud'],
                colorscale='RdBu_r',
                showscale=False
            ))
            
            # Add text annotations
            for i in range(len(cm)):
                for j in range(len(cm[i])):
                    fig.add_annotation(
                        x=j,
                        y=i,
                        text=str(cm[i, j]),
                        showarrow=False,
                        font=dict(color="white" if cm[i, j] > cm.max()/2 else "black")
                    )
            
            fig.update_layout(
                title='Confusion Matrix',
                xaxis_title="Predicted Label",
                yaxis_title="True Label",
                xaxis=dict(side="bottom"),
                width=500,
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Classification report
            st.subheader("Classification Report")
            report = classification_report(y_test, predictions, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            try:
                st.dataframe(report_df)
            except Exception:
                st.dataframe(report_df.astype(str))
            
            # Additional metrics
            st.subheader("Additional Metrics")
            col1, col2, col3 = st.columns(3)
            with col1:
                accuracy = (cm[0,0] + cm[1,1]) / np.sum(cm)
                st.metric("Accuracy", f"{accuracy:.2%}")
            with col2:
                precision = cm[1,1] / (cm[1,1] + cm[0,1]) if (cm[1,1] + cm[0,1]) > 0 else 0
                st.metric("Precision", f"{precision:.2%}")
            with col3:
                recall = cm[1,1] / (cm[1,1] + cm[1,0]) if (cm[1,1] + cm[1,0]) > 0 else 0
                st.metric("Recall", f"{recall:.2%}")
        
        # Anomaly scores distribution
        st.subheader("Anomaly Score Distribution")
        scores = model.score_samples(X_test)
        
        # Create a DataFrame for better plotting
        score_df = pd.DataFrame({
            'Anomaly Score': scores,
            'Prediction': ['Fraud' if p == 1 else 'Normal' for p in predictions]
        })
        
        fig = px.histogram(
            score_df, 
            x='Anomaly Score',
            color='Prediction',
            nbins=50,
            title="Distribution of Anomaly Scores",
            color_discrete_map={'Normal': '#4CAF50', 'Fraud': '#FF5722'}
        )
        
        fig.update_layout(
            xaxis_title="Anomaly Score",
            yaxis_title="Count",
            showlegend=True,
            bargap=0.1
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Add threshold analysis
        st.subheader("Threshold Analysis")
        threshold_default = float(scores.mean())
        if hasattr(model, 'offset_'):
            threshold_default = model.offset_
        threshold = st.slider(
            "Anomaly Score Threshold",
            float(scores.min()),
            float(scores.max()),
            threshold_default,
            step=0.01
        )
        
        # Calculate predictions based on threshold
        threshold_predictions = np.where(scores < threshold, 1, 0)
        if 'Class' in st.session_state['preprocessed_data'].columns:
            threshold_cm = confusion_matrix(y_test, threshold_predictions, labels=[0, 1])
            threshold_accuracy = (threshold_cm[0,0] + threshold_cm[1,1]) / np.sum(threshold_cm)
            threshold_precision = threshold_cm[1,1] / (threshold_cm[1,1] + threshold_cm[0,1]) if (threshold_cm[1,1] + threshold_cm[0,1]) > 0 else 0
            threshold_recall = threshold_cm[1,1] / (threshold_cm[1,1] + threshold_cm[1,0]) if (threshold_cm[1,1] + threshold_cm[1,0]) > 0 else 0
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Threshold Accuracy", f"{threshold_accuracy:.2%}")
            with col2:
                st.metric("Threshold Precision", f"{threshold_precision:.2%}")
            with col3:
                st.metric("Threshold Recall", f"{threshold_recall:.2%}")

else:  # Real-time Prediction
    st.header("🎯 Real-time Prediction")
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Please train a model first!")
    else:
        st.subheader("Enter Transaction Details")
        
        # Create input form based on features
        if 'preprocessed_data' in st.session_state:
            df = st.session_state['preprocessed_data']
            feature_cols = df.drop('Class', axis=1).columns if 'Class' in df.columns else df.columns
            features = df[feature_cols].select_dtypes(include=[np.number]).columns
            
            col1, col2 = st.columns(2)
            with col1:
                auto_fill_normal = st.button("🎲 Auto-Fill Normal Transaction")
            with col2:
                auto_fill_fraud = st.button("🚨 Auto-Fill Fraud Transaction")
                
            if auto_fill_normal and 'X_test' in st.session_state and 'Class' in df.columns:
                y_test = df.loc[st.session_state['X_test'].index, 'Class']
                normal_idx = y_test[y_test == 0].index
                if len(normal_idx) > 0:
                    # Pick a random normal sample
                    sample = st.session_state['X_test'].loc[np.random.choice(normal_idx)].to_dict()
                    # Inverse‑transform to original scale if scaler was applied
                    if 'scaler' in st.session_state and 'scaled_cols' in st.session_state:
                        sample_df = pd.DataFrame([sample])
                        inv = st.session_state['scaler'].inverse_transform(sample_df[st.session_state['scaled_cols']])
                        sample_df[st.session_state['scaled_cols']] = inv
                        sample = sample_df.iloc[0].to_dict()
                    # Update UI state for each feature
                    for feat, val in sample.items():
                        st.session_state[f'input_{feat}'] = float(val)
                    st.session_state['sample_input'] = sample
            
            if auto_fill_fraud and 'X_test' in st.session_state and 'Class' in df.columns:
                y_test = df.loc[st.session_state['X_test'].index, 'Class']
                fraud_idx = y_test[y_test == 1].index
                if len(fraud_idx) > 0:
                    sample = st.session_state['X_test'].loc[np.random.choice(fraud_idx)].to_dict()
                    if 'scaler' in st.session_state and 'scaled_cols' in st.session_state:
                        sample_df = pd.DataFrame([sample])
                        inv = st.session_state['scaler'].inverse_transform(sample_df[st.session_state['scaled_cols']])
                        sample_df[st.session_state['scaled_cols']] = inv
                        sample = sample_df.iloc[0].to_dict()
                    for feat, val in sample.items():
                        st.session_state[f'input_{feat}'] = float(val)
                    st.session_state['sample_input'] = sample

            sample_input = st.session_state.get('sample_input', {})
            
            with st.expander("Transaction Feature Values", expanded=True):
                input_data = {}
                cols = st.columns(4)
                for i, feature in enumerate(features):
                    val = float(sample_input.get(feature, 0.0))
                    with cols[i % 4]:
                        input_data[feature] = st.number_input(f"{feature}", value=val, key=f"input_{feature}")
            
            if st.button("Predict Fraud Status", type="primary"):
                # Prepare input data
                X = pd.DataFrame([input_data])
                
                # Apply scaling if it was used during preprocessing
                if 'scaler' in st.session_state and 'scaled_cols' in st.session_state:
                    scaler = st.session_state['scaler']
                    scaled_cols = st.session_state['scaled_cols']
                    cols_to_scale = [col for col in scaled_cols if col in X.columns]
                    if cols_to_scale:
                        X[cols_to_scale] = scaler.transform(X[cols_to_scale])
                
                # Make prediction
                prediction = st.session_state['model'].predict(X)[0]
                score = st.session_state['model'].score_samples(X)[0]
                
                # Display result
                if prediction == -1:
                    st.error("⚠️ Potential Fraud Detected!")
                else:
                    st.success("✅ Transaction appears normal")
                
                st.metric("Anomaly Score", f"{score:.4f}")