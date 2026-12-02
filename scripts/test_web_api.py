import urllib.request
import json

tests = ['hello world HHHHHHHHH', '// // /', 'Helllo World!']
for text in tests:
    data = json.dumps({'text': text, 'style': '9', 'legibility': 0.75, 'stroke_width': 1.25}).encode()
    req = urllib.request.Request('http://127.0.0.1:8000/api/synthesize', data=data, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode())
            print(f"[{text}] -> lines: {res.get('lines_count')}, points: {res.get('points_count')}, viewBox: {res.get('viewBox')}")
    except Exception as e:
        print(f"Error testing {text}: {e}")
