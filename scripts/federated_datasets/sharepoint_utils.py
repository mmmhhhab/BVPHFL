#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SharePoint 公共分享链接下载工具（仅用于公开数据下载）。
"""

from __future__ import annotations

import os
import urllib.parse
from typing import Optional

import requests


def _derive_base_url_from_final(final_url: str) -> str:
    """
    例如:
      https://xxx.sharepoint.com/personal/user/_layouts/15/onedrive.aspx?id=...
    -> https://xxx.sharepoint.com/personal/user
    """
    parsed = urllib.parse.urlparse(final_url)
    prefix = parsed.path.split("/_layouts/")[0].strip("/")
    return f"{parsed.scheme}://{parsed.netloc}/{prefix}"


def download_sharepoint_file(
    share_url: str,
    server_relative_path: str,
    output_path: str,
    timeout_sec: int = 120,
    chunk_size: int = 1024 * 1024,
) -> str:
    """
    通过公开 share_url 获取匿名 cookie 后，下载指定 server_relative_path 文件。

    参数:
      share_url: SharePoint 公共分享链接
      server_relative_path: 例如 /personal/<user>/Documents/xxx.csv
      output_path: 本地输出路径
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    session = requests.Session()

    landing = session.get(share_url, timeout=timeout_sec, allow_redirects=True)
    landing.raise_for_status()
    base = _derive_base_url_from_final(landing.url)

    quoted = urllib.parse.quote(server_relative_path, safe="/")
    api_url = f"{base}/_api/web/GetFileByServerRelativeUrl('{quoted}')/$value"

    with session.get(api_url, stream=True, timeout=timeout_sec) as resp:
        resp.raise_for_status()
        with open(output_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
    return output_path

