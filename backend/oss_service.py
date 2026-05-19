"""阿里云 OSS — 使用签名直接上传（避免 SDK 依赖冲突）"""
import os
import uuid
import hmac
import hashlib
import base64
from datetime import datetime, timedelta
from email.utils import formatdate
from urllib.parse import quote
import requests
from dotenv import load_dotenv

load_dotenv(override=True)

ACCESS_ID = os.getenv("OSS_ACCESS_KEY_ID", "")
ACCESS_SECRET = os.getenv("OSS_ACCESS_KEY_SECRET", "")
BUCKET = os.getenv("OSS_BUCKET", "")
ENDPOINT = os.getenv("OSS_ENDPOINT", "oss-cn-beijing.aliyuncs.com")

_BASE_URL = f"https://{BUCKET}.{ENDPOINT}"


def _sign(key, msg):
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha1).digest()


def _get_signature(verb, object_key, expire_seconds=3600):
    """生成 OSS 签名（HMAC-SHA1）"""
    expires = int(datetime.now().timestamp()) + expire_seconds
    string_to_sign = f"{verb}\n\n\n{expires}\n/{BUCKET}/{object_key}"
    h = hmac.new(ACCESS_SECRET.encode("utf-8"), string_to_sign.encode("utf-8"), hashlib.sha1)
    signature = base64.b64encode(h.digest()).decode("utf-8")
    return expires, signature


def upload_image(local_path: str, object_key: str) -> str:
    """上传图片到 OSS — 使用签名 PUT"""
    content_type = "image/png"
    date = formatdate(usegmt=True)

    # 签名
    string_to_sign = f"PUT\n\n{content_type}\n{date}\n/{BUCKET}/{object_key}"
    h = hmac.new(ACCESS_SECRET.encode("utf-8"), string_to_sign.encode("utf-8"), hashlib.sha1)
    signature = base64.b64encode(h.digest()).decode("utf-8")

    with open(local_path, "rb") as f:
        data = f.read()

    headers = {
        "Content-Type": content_type,
        "Date": date,
        "Authorization": f"OSS {ACCESS_ID}:{signature}",
    }
    url = f"{_BASE_URL}/{quote(object_key, safe='/')}"
    resp = requests.put(url, data=data, headers=headers, timeout=60)
    if resp.status_code >= 400:
        raise Exception(f"OSS upload failed: {resp.status_code} {resp.text[:200]}")
    return object_key


def get_presigned_url(object_key: str, expires: int = 3600) -> str:
    """生成预签名 GET URL"""
    expires_ts, sig = _get_signature("GET", object_key, expires)
    return (
        f"{_BASE_URL}/{quote(object_key, safe='/')}"
        f"?OSSAccessKeyId={ACCESS_ID}"
        f"&Expires={expires_ts}"
        f"&Signature={quote(sig, safe='')}"
    )


def generate_image_key(filename_stem: str) -> str:
    """生成 OSS key"""
    stem = filename_stem.rsplit(".", 1)[0] if "." in filename_stem else filename_stem
    return f"rag_image/{stem}/{uuid.uuid4().hex[:8]}.png"


def delete_by_prefix(prefix: str) -> int:
    """删除指定前缀下所有对象，返回删除数量"""
    import xml.etree.ElementTree as ET
    count = 0
    marker = ""
    while True:
        params = f"prefix={quote(prefix, safe='')}&max-keys=100"
        if marker:
            params += f"&marker={quote(marker, safe='')}"
        url = f"{_BASE_URL}/?{params}"
        date = formatdate(usegmt=True)
        string_to_sign = f"GET\n\n\n{date}\n/{BUCKET}/"
        h = hmac.new(ACCESS_SECRET.encode("utf-8"), string_to_sign.encode("utf-8"), hashlib.sha1)
        sig = base64.b64encode(h.digest()).decode("utf-8")
        resp = requests.get(url, headers={
            "Date": date,
            "Authorization": f"OSS {ACCESS_ID}:{sig}",
        }, timeout=30)
        if resp.status_code != 200:
            print(f"[OSS] list failed: {resp.status_code} {resp.text[:200]}")
            break
        root = ET.fromstring(resp.text)
        keys = [c.text for c in root.iter() if c.tag.endswith("Key")]
        if not keys:
            break
        count += len(keys)
        for k in keys:
            try:
                expires_ts, del_sig = _get_signature("DELETE", k, 300)
                del_url = (
                    f"{_BASE_URL}/{quote(k, safe='/')}"
                    f"?OSSAccessKeyId={ACCESS_ID}"
                    f"&Expires={expires_ts}"
                    f"&Signature={quote(del_sig, safe='')}"
                )
                resp2 = requests.delete(del_url, timeout=30)
                if resp2.status_code >= 400:
                    print(f"[OSS] delete failed: {k} {resp2.status_code}")
            except Exception as e:
                print(f"[OSS] delete error: {k} {e}")
        if len(keys) < 100:
            break
        marker = keys[-1]
    return count
