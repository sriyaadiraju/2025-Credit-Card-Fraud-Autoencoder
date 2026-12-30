# credit card fraud data (ULB / Kaggle), preprocessed copy from the ADBench benchmark repo
# 284,807 transactions, 492 fraud, 29 features scaled 0-1
# usage: python download_data.py
import os
import urllib.request

URL = "https://raw.githubusercontent.com/Minqi824/ADBench/main/adbench/datasets/Classical/13_fraud.npz"
os.makedirs("data", exist_ok=True)
urllib.request.urlretrieve(URL, "data/13_fraud.npz")
print("saved data/13_fraud.npz")
