import requests
import json

print("Making request...")
try:
    print("Sending POST request...")
    response = requests.post('http://localhost:8000/pipeline',
                           json={'text': 'i love', 'task': 'next_token', 'temperature': 0.2, 'top_k': 5, 'top_p': 0.95}, timeout=30)
    print(f"Response status: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print('Predicted next token:', data.get('summary', {}).get('predicted_next_token'))
        print('Top predictions:')
        for pred in data.get('linear_softmax', {}).get('top_predictions', []):
            print(f'  {pred.get("token")}: {pred.get("probability", 0)*100:.1f}%')
        print('Token probabilities from inference:')
        inference_steps = data.get('decoder', {}).get('inference_steps', [])
        if inference_steps:
            for pred in inference_steps[0].get('token_probabilities', []):
                print(f'  {pred.get("token")}: {pred.get("prob", 0)*100:.1f}%')
    else:
        print(f"Error response: {response.text}")
except Exception as e:
    print('Error:', e)
    import traceback
    traceback.print_exc()