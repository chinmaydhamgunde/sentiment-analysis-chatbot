import torch  # ← ADD THIS LINE FIRST
from transformers import pipeline
import pandas as pd
from datetime import datetime

class SentimentAnalyzer:
    def __init__(self, model_name="distilbert-base-uncased-finetuned-sst-2-english"):
        """Initialize sentiment analyzer with pre-trained model"""
        print(f"Loading model: {model_name}...")
        self.classifier = pipeline("sentiment-analysis", model=model_name)
        self.model_name = model_name
        print("✓ Model loaded successfully")
    
    def analyze_single(self, text):
        """
        Analyze sentiment of a single text
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Sentiment result with label and score
        """
        if not text or not text.strip():
            return {"label": "NEUTRAL", "score": 0.0, "error": "Empty text"}
        
        try:
            result = self.classifier(text[:512])[0]  # Limit to 512 tokens
            return {
                "text": text,
                "label": result['label'],
                "score": round(result['score'], 4),
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            return {"error": str(e)}
    
    def analyze_batch(self, texts, batch_size=8):
        """
        Analyze sentiment of multiple texts
        
        Args:
            texts (list): List of input texts
            batch_size (int): Number of texts to process at once
            
        Returns:
            list: List of sentiment results
        """
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            # Truncate texts to 512 tokens
            batch = [text[:512] for text in batch]
            
            try:
                batch_results = self.classifier(batch)
                for text, result in zip(batch, batch_results):
                    results.append({
                        "text": text,
                        "label": result['label'],
                        "score": round(result['score'], 4),
                        "timestamp": datetime.now().isoformat()
                    })
            except Exception as e:
                print(f"Error processing batch: {e}")
                
        return results
    
    def analyze_dataframe(self, df, text_column='review'):
        """
        Analyze sentiment for a pandas DataFrame
        
        Args:
            df (pd.DataFrame): Input dataframe
            text_column (str): Name of column containing text
            
        Returns:
            pd.DataFrame: DataFrame with sentiment columns added
        """
        texts = df[text_column].tolist()
        results = self.analyze_batch(texts)
        
        df['sentiment'] = [r['label'] for r in results]
        df['confidence'] = [r['score'] for r in results]
        
        return df
    
    def get_statistics(self, results):
        """
        Calculate sentiment statistics
        
        Args:
            results (list): List of sentiment results
            
        Returns:
            dict: Statistics summary
        """
        if not results:
            return {}
        
        df = pd.DataFrame(results)
        
        stats = {
            "total_analyzed": len(results),
            "positive_count": len(df[df['label'] == 'POSITIVE']),
            "negative_count": len(df[df['label'] == 'NEGATIVE']),
            "positive_percentage": round(len(df[df['label'] == 'POSITIVE']) / len(df) * 100, 2),
            "negative_percentage": round(len(df[df['label'] == 'NEGATIVE']) / len(df) * 100, 2),
            "avg_confidence": round(df['score'].mean(), 4),
            "high_confidence_count": len(df[df['score'] > 0.95])
        }
        
        return stats
