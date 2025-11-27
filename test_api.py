import requests
import json

BASE_URL = "http://localhost:5000"

print("=" * 60)
print("TESTING SENTIMENT ANALYSIS API")
print("=" * 60)

# Test 1: Health check
print("\n1. Health Check:")
try:
    response = requests.get(f"{BASE_URL}/health")
    print(json.dumps(response.json(), indent=2))
except Exception as e:
    print(f"Error: {e}")

# Test 2: Single analysis
print("\n2. Single Text Analysis:")
try:
    data = {"text": "This product is absolutely fantastic!"}
    response = requests.post(f"{BASE_URL}/analyze", json=data)
    print(json.dumps(response.json(), indent=2))
except Exception as e:
    print(f"Error: {e}")

# Test 3: Batch analysis
print("\n3. Batch Analysis:")
try:
    data = {
        "texts": [
            "Amazing quality and fast delivery!",
            "Very disappointed with this purchase.",
            "It's okay, nothing special.",
            "Best product ever! Highly recommend!",
            "Worst customer service I've experienced."
        ]
    }
    response = requests.post(f"{BASE_URL}/analyze/batch", json=data)
    result = response.json()
    
    print(f"\nTotal analyzed: {result['statistics']['total_analyzed']}")
    print(f"Positive: {result['statistics']['positive_count']} ({result['statistics']['positive_percentage']}%)")
    print(f"Negative: {result['statistics']['negative_count']} ({result['statistics']['negative_percentage']}%)")
    print(f"Avg confidence: {result['statistics']['avg_confidence']}")
    
    print("\nDetailed Results:")
    for item in result['results']:
        print(f"  {item['label']} ({item['score']:.2%}): {item['text'][:50]}...")
except Exception as e:
    print(f"Error: {e}")

# Test 4: Error handling
print("\n4. Error Handling Test:")
try:
    response = requests.post(f"{BASE_URL}/analyze", json={})
    print(f"Empty request response: {response.json()}")
except Exception as e:
    print(f"Error: {e}")

print("\n" + "=" * 60)
print("API TESTING COMPLETE!")
print("=" * 60)
