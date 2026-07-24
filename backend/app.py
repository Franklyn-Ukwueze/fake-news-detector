
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from download_models import download_models
import joblib
import re
import numpy as np
import json


download_models()

app = Flask(__name__)
CORS(app)

# Load models and vectorizer
print("Loading models...")
vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
ensemble_model = joblib.load('models/ensemble.pkl')
lr_model = joblib.load('models/logistic_regression.pkl')
rf_model = joblib.load('models/random_forest.pkl')
svm_model = joblib.load('models/svm.pkl')

# Load feature names for explanations
with open('models/feature_names.json', 'r') as f:
    feature_names = json.load(f)

print("✓ Models loaded successfully!")

# Common English stopwords (same as in preprocess.py)
STOPWORDS = {
    'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and',
    'any', 'are', 'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below',
    'between', 'both', 'but', 'by', 'can', 'did', 'do', 'does', 'doing', 'down',
    'during', 'each', 'few', 'for', 'from', 'further', 'had', 'has', 'have',
    'having', 'he', 'her', 'here', 'hers', 'herself', 'him', 'himself', 'his',
    'how', 'i', 'if', 'in', 'into', 'is', 'it', 'its', 'itself', 'just', 'me',
    'might', 'more', 'most', 'must', 'my', 'myself', 'no', 'nor', 'not', 'now',
    'of', 'off', 'on', 'once', 'only', 'or', 'other', 'our', 'ours', 'ourselves',
    'out', 'over', 'own', 's', 'same', 'she', 'should', 'so', 'some', 'such',
    'than', 'that', 'the', 'their', 'theirs', 'them', 'themselves', 'then',
    'there', 'these', 'they', 'this', 'those', 'through', 'to', 'too', 'under',
    'until', 'up', 'very', 'was', 'we', 'were', 'what', 'when', 'where', 'which',
    'while', 'who', 'whom', 'why', 'will', 'with', 'you', 'your', 'yours',
    'yourself', 'yourselves'
}

def clean_text(text, remove_stopwords=True):
    """Clean input text (same as preprocessing)"""
    if not text or text == '':
        return ""
    
    text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = ' '.join(text.split())
    
    if remove_stopwords:
        words = text.split()
        text = ' '.join([word for word in words if word not in STOPWORDS and len(word) > 2])
    
    return text

def get_top_features(model, vectorized_text, feature_names, n=10):
    """
    Extract top features that influenced the prediction
    
    For Logistic Regression and SVM: use coefficients
    For Random Forest: use feature importances
    """
    try:
        if hasattr(model, 'coef_'):
            # Logistic Regression or SVM
            coefficients = model.coef_[0]
            
            # Get non-zero features from the vectorized text
            text_features = vectorized_text.toarray()[0]
            feature_indices = np.where(text_features > 0)[0]
            
            if len(feature_indices) == 0:
                return []
            
            # Get coefficients for present features
            feature_scores = []
            for idx in feature_indices:
                if idx < len(coefficients):
                    feature_scores.append({
                        'word': feature_names[idx],
                        'score': float(coefficients[idx]),
                        'weight': float(text_features[idx])
                    })
            
            # Sort by absolute coefficient value
            feature_scores.sort(key=lambda x: abs(x['score']), reverse=True)
            return feature_scores[:n]
            
        elif hasattr(model, 'feature_importances_'):
            # Random Forest
            importances = model.feature_importances_
            
            # Get non-zero features from the vectorized text
            text_features = vectorized_text.toarray()[0]
            feature_indices = np.where(text_features > 0)[0]
            
            if len(feature_indices) == 0:
                return []
            
            # Get importances for present features
            feature_scores = []
            for idx in feature_indices:
                if idx < len(importances):
                    feature_scores.append({
                        'word': feature_names[idx],
                        'score': float(importances[idx]),
                        'weight': float(text_features[idx])
                    })
            
            # Sort by importance
            feature_scores.sort(key=lambda x: x['score'], reverse=True)
            return feature_scores[:n]
    
    except Exception as e:
        print(f"Error extracting features: {str(e)}")
        return []
    
    return []

def generate_explanation(prediction, confidence, top_features):
    """Generate human-readable explanation for the verdict"""
    
    label = "Real" if prediction == 1 else "Fake"
    
    if confidence >= 0.8:
        confidence_text = "very confident"
    elif confidence >= 0.6:
        confidence_text = "moderately confident"
    else:
        confidence_text = "somewhat uncertain"
    
    explanation = f"The model is {confidence_text} that this is {label} news. "
    
    if top_features and len(top_features) > 0:
        # Separate positive and negative indicators
        if prediction == 1:  # Real news
            explanation += "Key indicators of real news include: "
        else:  # Fake news
            explanation += "Key indicators of fake news include: "
        
        key_words = [f['word'] for f in top_features[:5]]
        explanation += ", ".join([f"'{word}'" for word in key_words]) + ". "
    
    # Add general reasoning
    if prediction == 1:  # Real news
        if confidence >= 0.7:
            explanation += "The language pattern, writing style, and vocabulary are consistent with credible news sources."
        else:
            explanation += "Some indicators suggest real news, but the text contains mixed signals."
    else:  # Fake news
        if confidence >= 0.7:
            explanation += "The language pattern shows characteristics commonly found in misleading or sensationalized content."
        else:
            explanation += "Some indicators suggest fake news, but the text contains mixed signals."
    
    return explanation

def get_text_statistics(original_text, cleaned_text):
    """Calculate basic text statistics"""
    return {
        'original_length': len(original_text),
        'cleaned_length': len(cleaned_text),
        'word_count': len(cleaned_text.split()),
        'avg_word_length': np.mean([len(word) for word in cleaned_text.split()]) if cleaned_text else 0
    }

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Preprocess
        cleaned_text = clean_text(text)
        
        if not cleaned_text:
            return jsonify({'error': 'Text is empty after cleaning'}), 400
        
        vectorized_text = vectorizer.transform([cleaned_text])
        
        # Get text statistics
        stats = get_text_statistics(text, cleaned_text)
        
        # Get predictions from all models
        lr_pred = lr_model.predict(vectorized_text)[0]
        lr_proba = lr_model.predict_proba(vectorized_text)[0]
        lr_features = get_top_features(lr_model, vectorized_text, feature_names)
        lr_explanation = generate_explanation(lr_pred, max(lr_proba), lr_features)
        
        rf_pred = rf_model.predict(vectorized_text)[0]
        rf_proba = rf_model.predict_proba(vectorized_text)[0]
        rf_features = get_top_features(rf_model, vectorized_text, feature_names)
        rf_explanation = generate_explanation(rf_pred, max(rf_proba), rf_features)
        
        svm_pred = svm_model.predict(vectorized_text)[0]
        svm_proba = svm_model.predict_proba(vectorized_text)[0]
        svm_features = get_top_features(svm_model, vectorized_text, feature_names)
        svm_explanation = generate_explanation(svm_pred, max(svm_proba), svm_features)
        
        ensemble_pred = ensemble_model.predict(vectorized_text)[0]
        ensemble_proba = ensemble_model.predict_proba(vectorized_text)[0]
        
        # Get top features from logistic regression (usually most interpretable)
        ensemble_features = lr_features
        ensemble_explanation = generate_explanation(ensemble_pred, max(ensemble_proba), ensemble_features)
        
        result = {
            'ensemble': {
                'prediction': 'Real' if ensemble_pred == 1 else 'Fake',
                'confidence': float(max(ensemble_proba)),
                'fake_probability': float(ensemble_proba[0]),
                'real_probability': float(ensemble_proba[1]),
                'explanation': ensemble_explanation,
                'key_features': ensemble_features[:5]
            },
            'individual_models': {
                'logistic_regression': {
                    'prediction': 'Real' if lr_pred == 1 else 'Fake',
                    'confidence': float(max(lr_proba)),
                    'explanation': lr_explanation,
                    'top_features': lr_features[:3]
                },
                'random_forest': {
                    'prediction': 'Real' if rf_pred == 1 else 'Fake',
                    'confidence': float(max(rf_proba)),
                    'explanation': rf_explanation,
                    'top_features': rf_features[:3]
                },
                'svm': {
                    'prediction': 'Real' if svm_pred == 1 else 'Fake',
                    'confidence': float(max(svm_proba)),
                    'explanation': svm_explanation,
                    'top_features': svm_features[:3]
                }
            },
            'text_statistics': stats
        }
        
        return jsonify(result)
    
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'models_loaded': True,
        'version': '2.0'
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("FAKE NEWS DETECTION API SERVER")
    print("="*60)
    print("Server starting on http://localhost:5000")
    print("Features:")
    print("  ✓ Ensemble predictions")
    print("  ✓ Individual model predictions")
    print("  ✓ Verdict explanations")
    print("  ✓ Key feature extraction")
    print("  ✓ Text statistics")
    print("="*60 + "\n")
    
    app.run(debug=True, port=5000)