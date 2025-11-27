import torch
from src.sentiment_analyzer import SentimentAnalyzer
from src.analytics import SentimentAnalytics

print("=" * 60)
print("RUNNING FULL SYSTEM TESTS")
print("=" * 60)

# Test 1: Core Analyzer
print("\n✓ Test 1: Core Analyzer")
analyzer = SentimentAnalyzer()
result = analyzer.analyze_single("This is fantastic!")
assert result['label'] == 'POSITIVE'
print("  PASSED")

# Test 2: Batch Processing
print("\n✓ Test 2: Batch Processing")
results = analyzer.analyze_batch(["Great!", "Terrible!"])
assert len(results) == 2
print("  PASSED")

# Test 3: Analytics
print("\n✓ Test 3: Analytics")
analytics = SentimentAnalytics()
analytics.analyze_and_track(["Amazing product!", "Poor quality"])
report = analytics.export_report('outputs/test_report.json')
assert report['total_analyzed'] == 2
print("  PASSED")

print("\n" + "=" * 60)
print("ALL TESTS PASSED! ✅")
print("=" * 60)
