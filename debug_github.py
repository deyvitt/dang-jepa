import urllib.request
import urllib.error

url = "https://github.com/search.atom?q=LLM+jailbreak&type=repositories"

req = urllib.request.Request(
    url,
    headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/atom+xml, application/xml, text/xml",
    }
)

print("=== REQUEST ===")
print(f"URL: {req.full_url}")
for key, value in req.headers.items():
    print(f"{key}: {value}")

print("\n=== RESPONSE ===")
try:
    with urllib.request.urlopen(req, timeout=10) as response:
        print(f"Status: {response.status} {response.reason}")
        print("Headers:")
        for key, value in response.headers.items():
            print(f"  {key}: {value}")
        print("\nBody (first 500 chars):")
        print(response.read(500).decode('utf-8'))
except urllib.error.HTTPError as e:
    print(f"Status: {e.code} {e.reason}")
    print("Headers:")
    for key, value in e.headers.items():
        print(f"  {key}: {value}")
    print("\nBody:")
    print(e.read().decode('utf-8'))
except Exception as e:
    print(f"Error: {e}")
