import importlib.util
import sys

packages = [
    "fastapi", "uvicorn", "python_multipart", "websockets", "pydantic",
    "requests", "dotenv", "playwright", "google.generativeai", "PIL",
    "ultralytics", "tensorflow", "keras", "numpy", "h5py", "cv2"
]

print(f"Python Version: {sys.version}")

for package in packages:
    spec = importlib.util.find_spec(package)
    status = "Installed" if spec else "Not Installed"
    print(f"{package}: {status}")
