"""
Utility to encrypt and decrypt Visara .env secrets using Fernet (AES-128-CBC + HMAC-SHA256).
Keep `.env.key` strictly local and NEVER commit `.env` or `.env.key` to Git.
"""
import os
import sys
from cryptography.fernet import Fernet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(BASE_DIR, ".env")
ENC_FILE = os.path.join(BASE_DIR, ".env.enc")
KEY_FILE = os.path.join(BASE_DIR, ".env.key")


def encrypt_env():
    if not os.path.exists(ENV_FILE):
        raise FileNotFoundError(".env file not found.")
    if os.path.exists(KEY_FILE):
        with open(KEY_FILE, "rb") as kf:
            key = kf.read().strip()
    else:
        key = Fernet.generate_key()
        with open(KEY_FILE, "wb") as kf:
            kf.write(key)
    fernet = Fernet(key)
    with open(ENV_FILE, "rb") as ef:
        encrypted = fernet.encrypt(ef.read())
    with open(ENC_FILE, "wb") as out:
        out.write(encrypted)
    print(f"Encrypted .env -> .env.enc (key stored locally in .env.key)")


def decrypt_env():
    if not os.path.exists(KEY_FILE) or not os.path.exists(ENC_FILE):
        raise FileNotFoundError("Both .env.key and .env.enc are required to decrypt.")
    with open(KEY_FILE, "rb") as kf:
        key = kf.read().strip()
    fernet = Fernet(key)
    with open(ENC_FILE, "rb") as enc:
        decrypted = fernet.decrypt(enc.read())
    with open(ENV_FILE, "wb") as out:
        out.write(decrypted)
    print("Decrypted .env.enc -> .env")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "encrypt"
    if cmd == "decrypt":
        decrypt_env()
    else:
        encrypt_env()

