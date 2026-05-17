"""小米 MiMo LLM 客户端封装。

MiMo 提供 OpenAI 兼容接口，因此直接复用 openai SDK，仅替换 base_url。
封装内容：凭证检查、自动重试、限速、JSON 输出解析。

所有 LLM 任务（体裁分类、评论过滤、6 维编码）共用本客户端。
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

from common.io_utils import ROOT, get_logger

load_dotenv(ROOT / ".env")
log = get_logger("llm_client")


class MissingCredentials(RuntimeError):
    """未配置 API 凭证时抛出，附带操作指引。"""


class MiMoClient:
    """MiMo 文本模型的轻量封装。

    用法：
        client = MiMoClient()              # 自动从 .env 读取凭证
        text = client.chat("系统提示", "用户输入")
        obj = client.chat_json("系统提示", "用户输入")  # 解析 JSON
    """

    def __init__(self, temperature: float = 0.0, min_interval: float = 0.5):
        self.api_key = os.getenv("MIMO_API_KEY", "").strip()
        self.base_url = os.getenv(
            "MIMO_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1")
        self.model = os.getenv("MIMO_MODEL", "MiMo-7B-RL")
        self.temperature = temperature
        self.min_interval = min_interval  # 相邻请求最小间隔（秒），简单限速
        self._last_call = 0.0
        self._client = None

    def _ensure(self):
        """惰性初始化底层 openai 客户端，并检查凭证。"""
        if not self.api_key:
            raise MissingCredentials(
                "未找到 MIMO_API_KEY。请复制 .env.example 为 .env 并填入密钥。"
            )
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def _throttle(self):
        elapsed = time.time() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.time()

    @retry(stop=stop_after_attempt(4),
           wait=wait_exponential(multiplier=1, min=2, max=30))
    def chat(self, system: str, user: str,
             temperature: float | None = None) -> str:
        """单轮对话，返回纯文本。失败自动指数退避重试。"""
        client = self._ensure()
        self._throttle()
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.temperature if temperature is None else temperature,
        )
        return resp.choices[0].message.content.strip()

    def chat_json(self, system: str, user: str,
                  temperature: float | None = None) -> dict[str, Any]:
        """单轮对话并把回复解析为 JSON 对象。

        宽容处理模型在 JSON 前后附带的解释文字 / ```json 代码块。
        """
        raw = self.chat(system, user, temperature)
        return _extract_json(raw)


def _extract_json(text: str) -> dict[str, Any]:
    """从模型回复中提取第一个 JSON 对象。"""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if not brace:
        raise ValueError(f"模型回复中未找到 JSON：{text[:200]}")
    return json.loads(brace.group(0))


if __name__ == "__main__":
    # 冒烟测试：验证凭证是否就绪，不消耗额度则仅打印状态。
    client = MiMoClient()
    if not client.api_key:
        print("✗ 未配置 MIMO_API_KEY —— 请在 .env 中填写后再运行 LLM 步骤。")
    else:
        print(f"✓ 凭证就绪，模型={client.model}，端点={client.base_url}")
        print("回复样例：", client.chat("你只回复 OK。", "测试"))
