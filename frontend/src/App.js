import React, { useState } from 'react';
import { AlertCircle, CheckCircle, Loader2, TrendingUp, Shield, BarChart3, Info, Lightbulb, Upload, FileText } from 'lucide-react';

export default function FakeNewsDetector() {
  const [text, setText] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [uploadedFile, setUploadedFile] = useState(null);

  const analyzeText = async () => {
    if (!text.trim()) {
      setError('Please enter some text to analyze');
      return;
    }

    setLoading(true);
    setError('');
    setResult(null);

    try {
      const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000';
      const response = await fetch(`${API_URL}/api/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ text }),
      });

      if (!response.ok) {
        throw new Error('Failed to analyze text');
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError('Failed to connect to the backend. Make sure the Flask server is running on port 5000.');
    } finally {
      setLoading(false);
    }
  };

  const getConfidenceColor = (confidence) => {
    if (confidence >= 0.8) return 'text-green-600';
    if (confidence >= 0.6) return 'text-yellow-600';
    return 'text-red-600';
  };

  const getConfidenceBg = (confidence) => {
    if (confidence >= 0.8) return 'bg-green-100';
    if (confidence >= 0.6) return 'bg-yellow-100';
    return 'bg-red-100';
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 p-4 md:p-8">
      <div className="max-w-6xl mx-auto">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="flex items-center justify-center mb-4">
            <Shield className="w-12 h-12 text-indigo-600 mr-3" />
            <h1 className="text-4xl md:text-5xl font-bold text-gray-800">
              Fake News Detector
            </h1>
          </div>
          <p className="text-gray-600 text-lg">
            AI-Powered Ensemble Model with Verdict Explanations
          </p>
        </div>

        {/* Main Input Card */}
        <div className="bg-white rounded-2xl shadow-xl p-6 md:p-8 mb-6">
          <label className="block text-gray-700 font-semibold mb-3 text-lg">
            Enter News Article or Text to Analyze:
          </label>
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste the news article, headline, or text you want to verify..."
            className="w-full h-48 p-4 border-2 border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent resize-none text-gray-700"
          />
          
          <button
            onClick={analyzeText}
            disabled={loading}
            className="w-full mt-4 bg-indigo-600 hover:bg-indigo-700 disabled:bg-gray-400 text-white font-semibold py-4 px-6 rounded-lg transition-all duration-200 flex items-center justify-center text-lg shadow-lg hover:shadow-xl"
          >
            {loading ? (
              <>
                <Loader2 className="animate-spin mr-2" />
                Analyzing...
              </>
            ) : (
              <>
                <BarChart3 className="mr-2" />
                Analyze Text
              </>
            )}
          </button>
        </div>

        {/* Error Message */}
        {error && (
          <div className="bg-red-50 border-l-4 border-red-500 p-4 mb-6 rounded-lg">
            <div className="flex items-center">
              <AlertCircle className="text-red-500 mr-3" />
              <p className="text-red-700">{error}</p>
            </div>
          </div>
        )}

        {/* Results */}
        {result && (
          <div className="space-y-6">
            {/* Ensemble Result - Main Verdict */}
            <div className={`${result.ensemble.prediction === 'Real' ? 'bg-green-50 border-green-500' : 'bg-red-50 border-red-500'} border-l-4 rounded-2xl shadow-xl p-8`}>
              <div className="flex items-center justify-between mb-4">
                <div className="flex items-center">
                  {result.ensemble.prediction === 'Real' ? (
                    <CheckCircle className="w-12 h-12 text-green-600 mr-4" />
                  ) : (
                    <AlertCircle className="w-12 h-12 text-red-600 mr-4" />
                  )}
                  <div>
                    <h2 className="text-3xl font-bold text-gray-800">
                      {result.ensemble.prediction === 'Real' ? 'Likely Real' : 'Likely Fake'}
                    </h2>
                    <p className="text-gray-600">Ensemble Model Verdict</p>
                  </div>
                </div>
                <div className="text-right">
                  <div className={`text-4xl font-bold ${getConfidenceColor(result.ensemble.confidence)}`}>
                    {(result.ensemble.confidence * 100).toFixed(1)}%
                  </div>
                  <p className="text-gray-600">Confidence</p>
                </div>
              </div>

              {/* Explanation */}
              {result.ensemble.explanation && (
                <div className="bg-white rounded-lg p-4 mb-4">
                  <div className="flex items-start">
                    <Lightbulb className="w-5 h-5 text-indigo-600 mr-2 mt-1 flex-shrink-0" />
                    <div>
                      <h3 className="font-semibold text-gray-800 mb-2">Why this verdict?</h3>
                      <p className="text-gray-700 leading-relaxed">{result.ensemble.explanation}</p>
                    </div>
                  </div>
                </div>
              )}

              {/* Key Features */}
              {result.ensemble.key_features && result.ensemble.key_features.length > 0 && (
                <div className="bg-white rounded-lg p-4 mb-4">
                  <h3 className="font-semibold text-gray-800 mb-3 flex items-center">
                    <Info className="w-5 h-5 mr-2 text-indigo-600" />
                    Key Words Analyzed
                  </h3>
                  <div className="flex flex-wrap gap-2">
                    {result.ensemble.key_features.map((feature, idx) => (
                      <span
                        key={idx}
                        className="px-3 py-1 bg-indigo-100 text-indigo-700 rounded-full text-sm font-medium"
                      >
                        {feature.word}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              <div className="grid grid-cols-2 gap-4 mt-6">
                <div className="bg-white rounded-lg p-4">
                  <p className="text-gray-600 text-sm mb-1">Fake Probability</p>
                  <div className="flex items-center">
                    <div className="flex-1 bg-gray-200 rounded-full h-3 mr-3">
                      <div 
                        className="bg-red-500 h-3 rounded-full transition-all duration-500"
                        style={{ width: `${result.ensemble.fake_probability * 100}%` }}
                      ></div>
                    </div>
                    <span className="font-bold text-gray-800">
                      {(result.ensemble.fake_probability * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
                <div className="bg-white rounded-lg p-4">
                  <p className="text-gray-600 text-sm mb-1">Real Probability</p>
                  <div className="flex items-center">
                    <div className="flex-1 bg-gray-200 rounded-full h-3 mr-3">
                      <div 
                        className="bg-green-500 h-3 rounded-full transition-all duration-500"
                        style={{ width: `${result.ensemble.real_probability * 100}%` }}
                      ></div>
                    </div>
                    <span className="font-bold text-gray-800">
                      {(result.ensemble.real_probability * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* Text Statistics */}
            {result.text_statistics && (
              <div className="bg-white rounded-2xl shadow-xl p-6">
                <h3 className="text-xl font-bold text-gray-800 mb-4">Text Analysis</h3>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  <div className="text-center p-3 bg-gray-50 rounded-lg">
                    <p className="text-2xl font-bold text-indigo-600">{result.text_statistics.word_count}</p>
                    <p className="text-sm text-gray-600">Words</p>
                  </div>
                  <div className="text-center p-3 bg-gray-50 rounded-lg">
                    <p className="text-2xl font-bold text-indigo-600">{result.text_statistics.original_length}</p>
                    <p className="text-sm text-gray-600">Characters</p>
                  </div>
                  <div className="text-center p-3 bg-gray-50 rounded-lg">
                    <p className="text-2xl font-bold text-indigo-600">{result.text_statistics.avg_word_length.toFixed(1)}</p>
                    <p className="text-sm text-gray-600">Avg Word Length</p>
                  </div>
                  <div className="text-center p-3 bg-gray-50 rounded-lg">
                    <p className="text-2xl font-bold text-indigo-600">{result.text_statistics.cleaned_length}</p>
                    <p className="text-sm text-gray-600">Cleaned Length</p>
                  </div>
                </div>
              </div>
            )}

            {/* Individual Models */}
            <div className="bg-white rounded-2xl shadow-xl p-6 md:p-8">
              <h3 className="text-2xl font-bold text-gray-800 mb-6 flex items-center">
                <TrendingUp className="mr-3 text-indigo-600" />
                Individual Model Results
              </h3>
              
              <div className="grid md:grid-cols-3 gap-6">
                {Object.entries(result.individual_models).map(([model, data]) => (
                  <div key={model} className="border-2 border-gray-200 rounded-xl p-5 hover:shadow-lg transition-shadow">
                    <h4 className="font-semibold text-gray-700 mb-3 capitalize text-lg">
                      {model.replace(/_/g, ' ')}
                    </h4>
                    <div className={`${getConfidenceBg(data.confidence)} rounded-lg p-4 mb-3`}>
                      <p className="text-sm text-gray-600 mb-1">Prediction</p>
                      <p className={`text-2xl font-bold ${data.prediction === 'Real' ? 'text-green-600' : 'text-red-600'}`}>
                        {data.prediction}
                      </p>
                    </div>
                    <div className="flex items-center justify-between mb-3">
                      <span className="text-gray-600 text-sm">Confidence</span>
                      <span className={`font-bold text-lg ${getConfidenceColor(data.confidence)}`}>
                        {(data.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    
                    {/* Model Explanation */}
                    {data.explanation && (
                      <div className="mt-3 p-3 bg-gray-50 rounded-lg">
                        <p className="text-xs text-gray-600 leading-relaxed">{data.explanation}</p>
                      </div>
                    )}
                    
                    {/* Top Features */}
                    {data.top_features && data.top_features.length > 0 && (
                      <div className="mt-3">
                        <p className="text-xs text-gray-500 mb-2">Key words:</p>
                        <div className="flex flex-wrap gap-1">
                          {data.top_features.map((feature, idx) => (
                            <span
                              key={idx}
                              className="px-2 py-1 bg-gray-200 text-gray-700 rounded text-xs"
                            >
                              {feature.word}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>

            {/* Info Box */}
            <div className="bg-blue-50 border-l-4 border-blue-500 p-6 rounded-lg">
              <h4 className="font-semibold text-blue-900 mb-2">How it works:</h4>
              <p className="text-blue-800 text-sm leading-relaxed">
                This system uses an ensemble of three machine learning models (Logistic Regression, Random Forest, and SVM) 
                trained on the FakeNewsNet dataset. The ensemble combines predictions from all three models to provide 
                a more accurate and reliable verdict. The system analyzes linguistic patterns, writing style, vocabulary, 
                and content characteristics to determine authenticity. Each model provides its own explanation based on 
                the features it found most significant in the text.
              </p>
            </div>
          </div>
        )}

        {/* Footer */}
        <div className="text-center mt-8 text-gray-600">
          <p className="text-sm">
            Built with Logistic Regression, Random Forest, and SVM | v2.0 with Explanations
          </p>
        </div>
      </div>
    </div>
  );
}