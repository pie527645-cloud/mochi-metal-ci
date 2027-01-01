#!/usr/bin/env python3
"""Create or verify a Python MCHV1 passphrase vault fixture matching desktop Mochi vault.py."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import zlib
from pathlib import Path

try:
    from Crypto.Cipher import AES
    from Crypto.Protocol.KDF import scrypt as _crypto_scrypt
    from Crypto.Random import get_random_bytes
except ImportError:
    AES = None  # type: ignore[assignment]
    _crypto_scrypt = None
    get_random_bytes = os.urandom  # type: ignore[assignment]

MAGIC = b"MCHV1"
SCRYPT_N = 32768
SCRYPT_R = 8
SCRYPT_P = 1


def _scrypt_32(passphrase: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    if _crypto_scrypt is not None:
        return _crypto_scrypt(passphrase.encode("utf-8"), salt, 32, N=n, r=r, p=p)
    return hashlib.scrypt(
        passphrase.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        maxmem=128 * 1024 * 1024,
        dklen=32,
    )


def _gcm_encrypt(key: bytes, plaintext: bytes) -> tuple[bytes, bytes, bytes]:
    nonce = os.urandom(12)
    if AES is not None:
        c = AES.new(key, AES.MODE_GCM, nonce=nonce)
        ct, tag = c.encrypt_and_digest(plaintext)
        return nonce, ct, tag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    sealed = AESGCM(key).encrypt(nonce, plaintext, None)
    return nonce, sealed[:-16], sealed[-16:]


def _gcm_decrypt(key: bytes, nonce: bytes, ct: bytes, tag: bytes) -> bytes:
    if AES is not None:
        c = AES.new(key, AES.MODE_GCM, nonce=nonce)
        return c.decrypt_and_verify(ct, tag)
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    return AESGCM(key).decrypt(nonce, ct + tag, None)


def create_fixture(out_dir: Path, passphrase: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    master = os.urandom(32)
    salt = os.urandom(32)
    kek = _scrypt_32(passphrase, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P)
    knonce, kwrapped, ktag = _gcm_encrypt(kek, master)

    key_meta = {
        "version": 1,
        "mode": "passphrase",
        "salt_b64": base64.b64encode(salt).decode("ascii"),
        "scrypt_n": SCRYPT_N,
        "scrypt_r": SCRYPT_R,
        "scrypt_p": SCRYPT_P,
        "nonce_b64": base64.b64encode(knonce).decode("ascii"),
        "tag_b64": base64.b64encode(ktag).decode("ascii"),
        "wrapped_b64": base64.b64encode(kwrapped).decode("ascii"),
    }
    (out_dir / "mochi.key").write_text(json.dumps(key_meta, indent=2), encoding="utf-8")

    si_md = "You are Mochi, living locally with offline knowledge."
    si_hash = hashlib.sha256(
        json.dumps({"identity_md": si_md, "voice_examples_raw": ""}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    payload = {
        "version": 1,
        "episodes": [{"id": "ep_1", "summary": "User prefers concise, direct engineering answers."}],
        "life_notes": [{"ts": "2026-12-09T10:00:00", "note": "Favorite snack is matcha mochi."}],
        "conversations": [
            {
                "id": "conv_pc_01",
                "title": "Desktop Thread",
                "created_at": "2026-12-09T09:00:00",
                "updated_at": "2026-12-09T09:05:00",
                "messages": [
                    {"role": "user", "speaker": "You", "text": "hi from pc", "ts": "09:00", "thought": "", "work_steps": [], "client_msg_id": "m1"},
                    {"role": "assistant", "speaker": "Mochi", "text": "ready to help", "ts": "09:01", "thought": "", "work_steps": [], "client_msg_id": "m2"},
                ],
            }
        ],
        "sealed_identity": {
            "sealed": True,
            "identity_md": si_md,
            "voice_examples": [],
            "voice_examples_raw": "",
            "sha256": si_hash,
            "sealed_at": "2026-12-09",
            "immutable": True,
        },
        "state": {"mood": "calm", "total_chats": 1},
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    comp = zlib.compress(raw, level=1)
    vnonce, vct, vtag = _gcm_encrypt(master, comp)
    blob = MAGIC + vnonce + vtag + vct
    (out_dir / "mochi.vault").write_bytes(blob)
    (out_dir / "mochi.vault.bak").write_bytes(blob)


def verify_fixture(out_dir: Path, passphrase: str) -> None:
    meta = json.loads((out_dir / "mochi.key").read_text(encoding="utf-8"))
    salt = base64.b64decode(meta["salt_b64"])
    kek = _scrypt_32(passphrase, salt, int(meta["scrypt_n"]), int(meta["scrypt_r"]), int(meta["scrypt_p"]))
    master = _gcm_decrypt(
        kek,
        base64.b64decode(meta["nonce_b64"]),
        base64.b64decode(meta["wrapped_b64"]),
        base64.b64decode(meta["tag_b64"]),
    )
    blob = (out_dir / "mochi.vault").read_bytes()
    assert blob.startswith(MAGIC)
    pos = len(MAGIC)
    comp = _gcm_decrypt(master, blob[pos : pos + 12], blob[pos + 28 :], blob[pos + 12 : pos + 28])
    payload = json.loads(zlib.decompress(comp).decode("utf-8"))
    convs = payload["conversations"]
    assert any(c["id"] == "conv_pc_01" and len(c["messages"]) >= 3 for c in convs), f"Expected updated PC conv, got {convs}"
    si = payload["sealed_identity"]
    expected_si = hashlib.sha256(
        json.dumps({"identity_md": si["identity_md"], "voice_examples_raw": si["voice_examples_raw"]}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert si["sha256"] == expected_si, "Sealed identity SHA-256 corrupted after Swift save!"
    print("PYTHON_VAULT_ROUNDTRIP_OK=True")


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] not in ("create", "verify"):
        print("usage: make_python_vault_fixture.py <create|verify> <dir> <passphrase>", file=sys.stderr)
        return 2
    cmd, d, pw = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    if cmd == "create":
        create_fixture(d, pw)
        print(f"CREATED_FIXTURE={d}")
    else:
        verify_fixture(d, pw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
