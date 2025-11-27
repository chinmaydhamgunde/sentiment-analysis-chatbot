import torch  # ← Important: keep this first
from flask import Flask, request, jsonify
from src.sentiment_analyzer import SentimentAnalyzer

app = Flask(__name__)

# Initialize analyzer once when server starts
print("Initializing sentiment analyzer...")
analyzer = SentimentAnalyzer()
print("API ready to accept requests!")

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model": "distilbert-base-uncased-finetuned-sst-2-english",
        "version": "1.0"
    })

@app.route('/analyze', methods=['POST'])
def analyze_text():
    """
    Analyze sentiment of a single text
    
    Request body:
    {
        "text": "Your text here"
    }
    """
    data = request.get_json()
    
    if not data or 'text' not in data:
        return jsonify({"error": "Missing 'text' field in request"}), 400
    
    text = data['text']
    
    if not text.strip():
        return jsonify({"error": "Text cannot be empty"}), 400
    
    result = analyzer.analyze_single(text)
    
    if 'error' in result:
        return jsonify(result), 500
    
    return jsonify(result)

@app.route('/analyze/batch', methods=['POST'])
def analyze_batch():
    """
    Analyze sentiment of multiple texts
    
    Request body:
    {
        "texts": ["Text 1", "Text 2", ...]
    }
    """
    data = request.get_json()
    
    if not data or 'texts' not in data:
        return jsonify({"error": "Missing 'texts' field in request"}), 400
    
    texts = data['texts']
    
    if not isinstance(texts, list):
        return jsonify({"error": "'texts' must be a list"}), 400
    
    if len(texts) == 0:
        return jsonify({"error": "Texts list cannot be empty"}), 400
    
    if len(texts) > 100:
        return jsonify({"error": "Maximum 100 texts per batch"}), 400
    
    results = analyzer.analyze_batch(texts)
    stats = analyzer.get_statistics(results)
    
    return jsonify({
        "results": results,
        "statistics": stats
    })

@app.route('/', methods=['GET'])
def home():
    """API documentation"""
    return jsonify({
        "message": "Sentiment Analysis API",
        "endpoints": {
            "/health": "GET - Check API health",
            "/analyze": "POST - Analyze single text",
            "/analyze/batch": "POST - Analyze multiple texts"
        },
        "example_usage": {
            "single": {
                "method": "POST",
                "endpoint": "/analyze",
                "body": {"text": "This is amazing!"}
            },
            "batch": {
                "method": "POST",
                "endpoint": "/analyze/batch",
                "body": {"texts": ["Text 1", "Text 2"]}
            }
        }
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
