import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.sentiment_analyzer import SentimentAnalyzer
from datetime import datetime
import json

class SentimentAnalytics:
    def __init__(self):
        self.analyzer = SentimentAnalyzer()
        self.history = []
    
    def analyze_and_track(self, texts):
        """Analyze texts and track results"""
        results = self.analyzer.analyze_batch(texts)
        
        # Add to history
        for result in results:
            result['analyzed_at'] = datetime.now().isoformat()
            self.history.append(result)
        
        return results
    
    def get_trends(self):
        """Get sentiment trends over time"""
        if not self.history:
            return None
        
        df = pd.DataFrame(self.history)
        df['analyzed_at'] = pd.to_datetime(df['analyzed_at'])
        
        # Group by hour
        df['hour'] = df['analyzed_at'].dt.floor('H')
        trends = df.groupby(['hour', 'label']).size().unstack(fill_value=0)
        
        return trends
    
    def get_top_keywords(self, sentiment='POSITIVE', top_n=10):
        """Extract top keywords from specific sentiment"""
        if not self.history:
            return []
        
        df = pd.DataFrame(self.history)
        texts = df[df['label'] == sentiment]['text'].tolist()
        
        # Simple word frequency (you can enhance with NLP later)
        from collections import Counter
        words = []
        for text in texts:
            words.extend(text.lower().split())
        
        # Remove common words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'is', 'was', 'are', 'were', 'this', 'that'}
        words = [w for w in words if w not in stop_words and len(w) > 3]
        
        return Counter(words).most_common(top_n)
    
    def export_report(self, filepath='outputs/sentiment_report.json'):
        """Export analytics report"""
        stats = self.analyzer.get_statistics(self.history)
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'total_analyzed': len(self.history),
            'statistics': stats,
            'top_positive_keywords': self.get_top_keywords('POSITIVE', 5),
            'top_negative_keywords': self.get_top_keywords('NEGATIVE', 5)
        }
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"✓ Report exported to {filepath}")
        return report

# Test
if __name__ == '__main__':
    analytics = SentimentAnalytics()
    
    # Sample analysis
    reviews = [
        "Great product, love it!",
        "Terrible quality, very disappointed",
        "Amazing experience, highly recommend",
        "Poor customer service",
        "Excellent value for money"
    ]
    
    analytics.analyze_and_track(reviews)
    report = analytics.export_report()
    
    print("\n=== Analytics Report ===")
    print(json.dumps(report, indent=2))
