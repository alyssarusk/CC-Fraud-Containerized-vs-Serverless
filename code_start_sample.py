import requests, time

start = time.time()
response = requests.post("your-endpoint", json=your_payload)
cold_start = time.time() - start
print(f"cold start: {cold_start:.3f}s")

start = time.time()
response = requests.post("your-endpoint", json=your_payload)
warm = time.time() - start
print(f"warm: {warm:.3f}s")