import urllib.request
import ssl
import sys
import os

files_to_remove = ["yolov8s-world.pt", "yolov8s-worldv2.pt"]
for f in files_to_remove:
    if os.path.exists(f):
        os.remove(f)
        print(f"Removed old/corrupted {f}")

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

url = "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s-worldv2.pt"
filename = "yolov8s-worldv2.pt"

print(f"Downloading {url} to {filename}...")
try:
    with urllib.request.urlopen(url, context=ctx) as response, open(filename, 'wb') as out_file:
        total_length = response.getheader('content-length')
        if total_length is None:
            out_file.write(response.read())
        else:
            total_length = int(total_length)
            downloaded = 0
            while True:
                buffer = response.read(8192 * 8)
                if not buffer:
                    break
                downloaded += len(buffer)
                out_file.write(buffer)
                sys.stdout.write(f"\r{downloaded}/{total_length} bytes ({(downloaded/total_length)*100:.2f}%)")
                sys.stdout.flush()
    print("\nDownload complete.")
except Exception as e:
    print(f"\nError: {e}")
