'''
Universitas Dian Nuswantoro
'''
import streamlit as st

# Page configuration - MUST be first Streamlit command
st.set_page_config(
    page_title=" ISPA Prediction ",
    page_icon="🔔",
    layout="wide",
    initial_sidebar_state="collapsed"
)

import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import io
import os

# Load model components
@st.cache_resource
def load_model():
    """Load the trained model components"""
    try:
        components = joblib.load('model_final.joblib')
        return components
    except FileNotFoundError:
        st.error("Model file 'model_final.joblib' not found!")
        st.stop()
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.stop()

def predict_y(data, model_components):
    """Make y predictions using the trained model"""
    # Convert to DataFrame if needed
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = data.copy()
    
    # Get components
    model = model_components["model"]
    scaler = model_components["scaler"]
    feature_names = model_components["feature_names"]
    
    # Apply encoding to categorical columns using available encoders
    categorical_encoders = {
        'Payment': model_components.get("payment_encoder"),
        'Village': model_components.get("village_encoder"),
        'Gender': model_components.get("gender_encoder"),
        'Patient': model_components.get("patient_encoder"),
    }
    
    for col, encoder in categorical_encoders.items():
        if col in df.columns and encoder is not None:
            try:
                df[col] = encoder.transform(df[col])
            except Exception as e:
                st.error(f"Encoding error for '{col}': {str(e)}")
                st.stop()
    
    # Scale numeric features if scaler is available
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    if scaler is not None and len(numeric_cols) > 0:
        try:
            df[numeric_cols] = scaler.transform(df[numeric_cols])
        except Exception as e:
            st.warning(f"Scaling warning: {str(e)}")
    
    # Ensure we only use features that the model was trained on
    df_for_pred = df[feature_names].copy()
    
    # Make prediction
    prediction = model.predict(df_for_pred)[0]
    probabilities = model.predict_proba(df_for_pred)[0]

    # Mapping diagnosis
    diagnosis_map = {
        0: "URTI",
        1: "LRTI"
    }

    prediction_label = diagnosis_map[prediction]
    
    return {
        'prediction': int(prediction),
        'diagnosis': prediction_label,
        'probability': float(probabilities[prediction]),
        'probabilities': probabilities.tolist()
    }

def validate_inputs(data):
    """Validate input data"""
    errors = []
    
    # Age in months (2 - 120 bulan)
    if data['Age_months'] < 2 or data['Age_months'] > 120:
        errors.append("Usia harus antara 2 - 120 bulan")
    
    # Weight
    if data['Weight'] <= 2 or data['Weight'] > 40:
        errors.append("Berat badan tidak masuk akal")

    # Height
    if data['Height'] <= 30 or data['Height'] > 150:
        errors.append("Tinggi badan tidak masuk akal")
    
    # BMI
    if data['BMI'] <= 5 or data['BMI'] > 40:
        errors.append("BMI di luar range normal anak")
    
    # Systolic
    if data['Systolic'] < 50 or data['Systolic'] > 200:
        errors.append("Tekanan sistolik tidak valid")
    # Diastolic
    if data['Diastolic'] < 30 or data['Diastolic'] > 120:
        errors.append("Tekanan diastolik tidak valid")
    
    return errors

def export_prediction_csv(data, result):
    """Export prediction result to CSV"""
    output = io.StringIO()
    # Gabungkan input dan hasil prediksi ke satu dictionary
    export_dict = {**data, **{
        'prediction_class': result['diagnosis'],
        'confidence': result['probability'],
        'raw_prediction': result['prediction']
    }}
    # Buat DataFrame satu baris
    df = pd.DataFrame([export_dict])
    df.to_csv(output, index=False)
    return output.getvalue()

def reset_session_state():
    """Reset all input values to default"""
    keys_to_reset = ['gender', 'age', 'patient', 'weight',
      'height', 'bmi', 'systolic', 'diastolic', 'payment', 'village']
    for key in keys_to_reset:
        if key in st.session_state:
            del st.session_state[key]

# Load model
model_components = load_model()

# Initialize prediction history
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

gender_options = ['L', 'P']
patient_options = ['BARU', 'LAMA']
payment_options = ['bpjs non pbi', 'gratis', 'bpjs pbi', 'umum']

village_options = [ 'Ngadirgo', 'Mijen', 'Tambangan', 'Wonolopo', 'Jatibarang', 'Cangkiran', 'Luar Kota', 'Kedungpane',
    'Gisikdrono', 'Pesantren', 'Bandarharjo', 'Bulustalan', 'Tanjungmas', 'Genuksari', 'Tandang', 'Jatisari',
    'Gayamsari', 'Ngaliyan', 'Gunungpati', 'Tambakaji', 'Wonoplumbon', 'Bojong Salaman', 'Panggung Kidul',
    'Banyumanik', 'Mangun harjo', 'Kuningan', 'Pedurungan Kidul', 'Kembangarum', 'Pudakpayung', 'Purwosari',
    'Ngesrep', 'Rejomulyo', 'Wates', 'Bulu Lor', 'Tegalsari', 'Kalipancur', 'Bongsari', 'Bubakan', 'Tlogosari Kulon',
    'Purwoyoso', 'Sawah Besar', 'Pindrikan Lor', 'Karangmalang', 'Tugurejo', 'Krobokan', 'Karangturi', 'Jomblang',
    'Kalibanteng Kulon', 'Manyaran', 'Randusari', 'Bambankerep', 'Podorejo', 'Mangkang Kulon', 'Salamanmloyo',
    'Ngemplak Simongan', 'Plombokan', 'Jrakah', 'Bugangan', 'Plalangan', 'Pandansari', 'Purwo sari', 'Sendangguwo',
    'Meteseh', 'Wonosari', 'Pleburan', 'Jatingaleh', 'Karang Kidul', 'Bangetayu Wetan', 'Bendan Ngisor', 'Karangayu',
    'Karanganyar', 'Kaligawe', 'Gemah', 'Kemijen', 'Kebonagung', 'Tlogomulyo', 'Dadapsari', 'Bringin', 'Kalibanteng Kidul',
    'Sambiroto', 'Wonodri', 'Sekaran', 'Muktiharjo Kidul', 'Tambakrejo', 'Petompon', 'Nongkosawit', 'Tambakharjo', 'Sukorejo',
    'Sendangmulyo', 'Barusari', 'Miroto', 'Panggung Lor', 'Mlatibaru', 'Mugassari', 'Gajahmungkur', 'Tinjomoyo',
    'Kalicari', 'Pedurungan Tengah', 'Tawang Sari', 'Bangetayu Kulon', 'Karanganyar Gunung', 'Bendan Duwur', 'Gedawang',
    'Cabean', 'Karangrejo', 'Kauman', 'Gabahan', 'Krapyak', 'Gondoriyo', 'Purwodinatan', 'Lamper Kidul', 'Srondol Wetan',
    'Lamper Tengah', 'Terboyo Kulon', 'Tembalang', 'Pindrikan Kidul', 'Kedungmundu', 'Mangkang Wetan', 'Terboyo Wetan',
    'Bendungan', 'Candi', 'Kembangsari', 'Jagalan', 'Rejosari', 'Pongangan', 'Sembungharjo', 'Patemon', 'Srondol Kulon',
    'Lamper Lor', 'Mangunharjo', 'Peterongan', 'Tlogosari Wetan', 'Polaman', 'Lempongsari', 'Sampangan', 'Sadeng',
    'Padangsari', 'Wonotingal', 'Sekayu', 'Siwalan', 'Pekunden', 'Sarirejo', 'Jangli', 'Gebangsari', 'Pedurungan Lor',
    'Tawang Mas']

# Main app
st.title("🔔  Prediksi ISPA App")
st.markdown("📢 Prediksi Diagnosa Pasien")

# Create two columns for layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📝 Input Features")
    
    # Create form for inputs
    with st.form("prediction_form"):
        # Demographic Information
        st.markdown("**Demographic Information**")
        col_demo1, col_demo2 = st.columns(2)
        
        with col_demo1:
            gender = st.selectbox("Gender", gender_options, key="gender")
            age = st.number_input("Age (months)", min_value=2, max_value=120, value=30, key="age")
            patient = st.selectbox("Patient", patient_options, key="patient")
            weight = st.number_input("Weight", min_value=2, max_value=40, value=20, key="weight")
            height = st.number_input("Height", min_value=30, max_value=150, value=100, key="height")
            bmi = st.number_input("BMI", min_value=5, max_value=40, value=20, key="bmi")
            systolic = st.number_input("Systolic", min_value=50, max_value=200, value=80, key="systolic")
            diastolic = st.number_input("Diastolic", min_value=30, max_value=120, value=50, key="diastolic")
        st.divider()
        
        # Payment & Location
        st.markdown("**Payment & Location**")
        col_work1, col_work2 = st.columns(2)
        
        with col_work1:
            payment = st.selectbox("Payment", payment_options, key="payment")
            village = st.selectbox("Village", village_options, key="village")
        # Buttons
        col_btn1, col_btn2, col_btn3 = st.columns(3)
        with col_btn1:
            predict_button = st.form_submit_button("🔮 Predict", type="primary")
        with col_btn2:
            reset_button = st.form_submit_button("🔄 Reset")
        with col_btn3:
            export_button = st.form_submit_button("📤 Export Last Result")

# Handle reset button
if reset_button:
    reset_session_state()
    st.rerun()
# Handle prediction
if predict_button:
    # Collect input data
    input_data = {
        'Gender': gender,
        'Age_months': age,
        'Patient': patient,
        'Weight': weight,
        'Height': height,
        'BMI': bmi,
        'Systolic': systolic,
        'Diastolic': diastolic,
        'Payment': payment,
        'Village': village
    }
    
    # Validate inputs
    validation_errors = validate_inputs(input_data)
    
    if validation_errors:
        with col2:
            st.subheader("❌ Validation Errors")
            for error in validation_errors:
                st.error(f"• {error}")
    else:
        # Make prediction
        try:
            with st.spinner("🔮 Predicting..."):
                result = predict_y(input_data, model_components)
            
            # Store result in session state for export
            st.session_state['last_prediction'] = {
                'input_data': input_data,
                'result': result
            }
            
            # Add to prediction history
            history_entry = {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                **input_data,
                'diagnosis': result['diagnosis'],
                'confidence': f"{result['probability']*100:.1f}%"
            }
            st.session_state.prediction_history.append(history_entry)
            
            with col2:
                st.subheader("🎯 Prediction Results")
                
                # Display prediction
                prediction_color = "red" if result['diagnosis'] == 'LRTI' else "orange"
                st.markdown(f"**Diagnosis:** :{prediction_color}[{result['diagnosis']}]")
                
                # Confidence level with gauge
                confidence = result['probability'] * 100
                
                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number+delta",
                    value = confidence,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Confidence Level (%)"},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': prediction_color},
                        'steps': [
                            {'range': [0, 50], 'color': "lightgray"},
                            {'range': [50, 80], 'color': "yellow"},
                            {'range': [80, 100], 'color': "lightgreen"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': max(confidence, 50)
                        }
                    }
                ))
                fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_gauge, use_container_width=True)
                
                # Probability breakdown
                prob_df = pd.DataFrame({
                    'Class': ['0', '1'],
                    'Probability': result['probabilities']
                })
                
                fig_bar = px.bar(
                    prob_df, 
                    x='Class', 
                    y='Probability',
                    title='Probability Distribution',
                    color='Probability',
                    color_continuous_scale=['orange', 'green']
                )
                fig_bar.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_bar, use_container_width=True)
                
                # SHAP Explanation
                try:
                    import shap
                    st.subheader("🔍 Feature Contribution (SHAP)")
                    # Prepare data for SHAP
                    df_shap = pd.DataFrame([input_data])
                    shap_encoders = {
                        'Payment': model_components.get("payment_encoder"),
                        'Village': model_components.get("village_encoder"),
                        'Gender': model_components.get("gender_encoder"),
                        'Patient': model_components.get("patient_encoder"),
                    }
                    for col, encoder in shap_encoders.items():
                        if col in df_shap.columns and encoder is not None:
                            df_shap[col] = encoder.transform(df_shap[col])
                    shap_scaler = model_components.get("scaler")
                    if shap_scaler is not None:
                        numeric_cols = df_shap.select_dtypes(include=['int64', 'float64']).columns.tolist()
                        df_shap[numeric_cols] = shap_scaler.transform(df_shap[numeric_cols])
                    
                    shap_model = model_components["model"]
                    shap_feature_names = model_components["feature_names"]
                    shap_values = explainer.shap_values(df_shap[shap_feature_names])
                    
                    if isinstance(shap_values, list):
                        shap_vals = shap_values[1][0]
                    else:
                        shap_vals = shap_values[0]
                    
                    shap_df = pd.DataFrame({
                        'Feature': shap_feature_names,
                        'Contribution': shap_vals
                    }).sort_values('Contribution', ascending=True)
                    
                    fig_shap = px.bar(
                        shap_df,
                        x='Contribution',
                        y='Feature',
                        orientation='h',
                        title='SHAP Feature Contributions',
                        color='Contribution',
                        color_continuous_scale='RdYlBu_r'
                    )
                    fig_shap.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
                    st.plotly_chart(fig_shap, use_container_width=True)
                except ImportError:
                    pass
                except Exception as e:
                    st.warning(f"SHAP explanation unavailable: {str(e)}")
                
        except Exception as e:
            with col2:
                st.error(f"❌ Prediction Error: {str(e)}")

# Batch Prediction Section
with st.expander("📁 Batch Prediction (Upload CSV)", expanded=False):
    uploaded_file = st.file_uploader("Upload CSV file with patient data", type=['csv'])
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"Uploaded **{len(batch_df)}** records. Columns: {list(batch_df.columns)}")
            
            # Validate required columns
            required_cols = ['Gender', 'Age_months', 'Patient', 'Weight', 'Height',
                           'BMI', 'Systolic', 'Diastolic', 'Payment', 'Village']
            missing_cols = [c for c in required_cols if c not in batch_df.columns]
            
            if missing_cols:
                st.error(f"Missing required columns: {missing_cols}")
            else:
                if st.button("🚀 Predict All", key="batch_predict"):
                    with st.spinner(f"Predicting {len(batch_df)} records..."):
                        batch_results = []
                        for idx, row in batch_df.iterrows():
                            row_data = row.to_dict()
                            row_result = predict_y(row_data, model_components)
                            batch_results.append({
                                **row_data,
                                'diagnosis': row_result['diagnosis'],
                                'confidence': f"{row_result['probability']*100:.1f}%"
                            })
                            # Add each to history
                            st.session_state.prediction_history.append({
                                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                                **row_data,
                                'diagnosis': row_result['diagnosis'],
                                'confidence': f"{row_result['probability']*100:.1f}%"
                            })
                        
                        result_df = pd.DataFrame(batch_results)
                        st.success(f"✅ Prediction complete for {len(result_df)} records!")
                        st.dataframe(result_df, use_container_width=True, hide_index=True)
                        
                        # Download batch results
                        csv_buffer = io.StringIO()
                        result_df.to_csv(csv_buffer, index=False)
                        st.download_button(
                            label="📥 Download Batch Results (CSV)",
                            data=csv_buffer.getvalue(),
                            file_name=f"ISPA_batch_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
        except Exception as e:
            st.error(f"❌ Batch processing error: {str(e)}")

# Tampilkan histogram setelah encoding
st.subheader("📈 Feature Histograms After Encoding")
if os.path.exists("histogram_features.png"):
    st.image("histogram_features.png", caption="All Features Histogram After Encoding", use_container_width=True)
else:
    st.info("Histogram image not available.")
# Feature Importance section
st.subheader("📊 Feature Importance")

if 'model' in model_components:
    try:
        feature_names = model_components['feature_names']
        feature_importance = model_components['model'].feature_importances_
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': feature_importance
        }).sort_values('Importance', ascending=True)
        
        fig_importance = px.bar(
            importance_df, 
            x='Importance', 
            y='Feature',
            orientation='h',
            title='Feature Importance in Decision Tree Model',
            color='Importance',
            color_continuous_scale='viridis'
        )
        fig_importance.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_importance, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error displaying feature importance: {str(e)}")


# Handle export
if export_button:
    if 'last_prediction' in st.session_state:
        export_csv = export_prediction_csv(
            st.session_state['last_prediction']['input_data'],
            st.session_state['last_prediction']['result']
        )
        st.success("Hasil prediksi siap diunduh sebagai CSV.")
        st.download_button(
            label="📥 Download Prediction Results (CSV)",
            data=export_csv,
            file_name=f"ISPA_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.warning("⚠️ No prediction results to export. Please make a prediction first.")

# Prediction History Section
with st.expander("📜 Prediction History", expanded=False):
    if st.session_state.prediction_history:
        hist_df = pd.DataFrame(st.session_state.prediction_history)
        
        col_hist1, col_hist2 = st.columns([3, 1])
        with col_hist1:
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
        with col_hist2:
            # Chart: diagnosis distribution
            diag_counts = hist_df['diagnosis'].value_counts()
            fig_pie = px.pie(
                values=diag_counts.values,
                names=diag_counts.index,
                title="Diagnosis Distribution",
                color_discrete_map={'URTI': 'orange', 'LRTI': 'red'}
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        # Export all history
        csv_buffer = io.StringIO()
        hist_df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Download All History (CSV)",
            data=csv_buffer.getvalue(),
            file_name=f"ISPA_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
        
        if st.button("🗑️ Clear History"):
            st.session_state.prediction_history = []
            st.rerun()
    else:
        st.info("No prediction history yet. Make a prediction to see history here.")

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center;'><em>Built with Streamlit • </em></p>", unsafe_allow_html=True)

st.markdown("""
 **Caesario Gumilang F (A12.2022.06910)**  
""")