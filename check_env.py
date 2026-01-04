import sys
import os

print("="*60)
print("PYTHON ENVIRONMENT DIAGNOSTIC")
print("="*60)

# 1. Check Python Executable
print(f"Python Executable Path: {sys.executable}")
print(f"Python Version: {sys.version}")

# 2. Check Directories
print(f"Current Working Directory: {os.getcwd()}")

# 3. Check Modules
print("-" * 30)
print("Checking Modules...")

modules_to_check = ['torch', 'numpy', 'pandas', 'torch_geometric']

for mod in modules_to_check:
    try:
        m = __import__(mod)
        print(f"[OK] {mod} is installed.")
        if hasattr(m, '__version__'):
            print(f"     Version: {m.__version__}")
        if hasattr(m, '__file__'):
            print(f"     Location: {m.__file__}")
    except ImportError as e:
        print(f"[FAIL] {mod} is NOT found. Error: {e}")
    except Exception as e:
        print(f"[FAIL] {mod} error: {e}")

print("="*60)
print("If the 'Python Executable Path' above is different from the one where you installed packages,")
print("you need to change your IDE's interpreter settings to point to the correct one.")
print("="*60)
