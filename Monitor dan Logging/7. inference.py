import time
import random
import requests

# The prediction endpoint of the FastAPI app
URL = "http://localhost:8000/predict"

# Base sample representation corresponding to Breast Cancer dataset features
SAMPLES = [
    # Malignant base case
    [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
     1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
     25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189],
    # Benign base case
    [13.54, 14.36, 87.46, 566.3, 0.09779, 0.08129, 0.06664, 0.04781, 0.1885, 0.05766,
     0.2699, 0.7886, 2.058, 23.56, 0.008462, 0.0146, 0.02387, 0.01315, 0.0198, 0.0023,
     15.11, 19.26, 99.7, 711.2, 0.144, 0.1773, 0.239, 0.1288, 0.2977, 0.07259]
]

def add_noise(features):
    """Adds a small amount of random Gaussian-like noise (+/- 5%) to simulate real-world data variance."""
    return [f * random.uniform(0.95, 1.05) for f in features]

def start_traffic_simulation():
    print("==================================================================")
    print("           MLOps Continuous Traffic Simulation Client             ")
    print("==================================================================")
    print(f"Target Service endpoint : {URL}")
    print("Action                  : Sending prediction requests with live logs")
    print("Press Ctrl+C to terminate the program.\n")
    
    request_id = 1
    while True:
        # Choose a random template sample and inject variation
        base_features = random.choice(SAMPLES)
        perturbed_features = add_noise(base_features)
        
        payload = {"features": perturbed_features}
        
        try:
            response = requests.post(URL, json=payload, timeout=5)
            
            if response.status_code == 200:
                result = response.json()
                print(f"[{request_id:04d}] Request Successful | Pred: {result['prediction']} ({result['class_name']}) | Prob: {result['probability']:.4f} | Latency: {result['latency_seconds']:.4f}s")
            else:
                print(f"[{request_id:04d}] Request Failed | HTTP Status: {response.status_code} | Info: {response.text}")
                
        except requests.exceptions.ConnectionError:
            print(f"[{request_id:04d}] Connection Error: Service at {URL} is unreachable. Is FastAPI running? Retrying in 5 seconds...")
            time.sleep(5)
            continue
        except Exception as e:
            print(f"[{request_id:04d}] Unexpected error occurred: {e}")
            
        request_id += 1
        time.sleep(random.uniform(0.5, 1.5))

if __name__ == "__main__":
    start_traffic_simulation()
