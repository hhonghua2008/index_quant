#!/usr/bin/env python3
"""
Pipeline 执行结果通知脚本
支持钉钉、企业微信、个人微信（PushPlus），执行完成后发送成功/失败消息。

用法:
  python scripts/notify.py start "启动消息"      # 执行前发送
  python scripts/notify.py success "可选的成功详情"
  python scripts/notify.py failure "可选的失败原因"
  python scripts/notify.py trade_result <json_path>  # 发送交易结构化结果（股票、目标仓位、实际仓位）

环境变量（由 run_pipeline_daily.sh 从 .env 加载）:
  DINGTALK_WEBHOOK   - 钉钉机器人 webhook URL（含 access_token）
  DINGTALK_SECRET    - 钉钉加签密钥（可选，若机器人开启了加签则必填）
  WECOM_WEBHOOK      - 企业微信群机器人 webhook URL（含 key）
  PUSHPLUS_TOKEN     - PushPlus token，推送到个人微信（https://www.pushplus.plus 注册获取）
  NOTIFY_TITLE       - 通知标题前缀（可选，默认 "Pipeline"）
"""

import os
import sys
import json
import time
import hmac
import base64
import hashlib
import urllib.request
import urllib.parse


def _dingtalk_sign(secret):
    """钉钉加签：返回 (timestamp, sign)"""
    timestamp = str(round(time.time() * 1000))
    secret_enc = secret.encode('utf-8')
    string_to_sign = f'{timestamp}\n{secret}'
    string_to_sign_enc = string_to_sign.encode('utf-8')
    hmac_code = hmac.new(secret_enc, string_to_sign_enc, digestmod=hashlib.sha256).digest()
    sign = urllib.parse.quote(base64.b64encode(hmac_code))
    return timestamp, sign


def send_dingtalk(content: str, webhook: str, secret=None) -> bool:
    """发送钉钉消息"""
    url = webhook
    if secret:
        ts, sign = _dingtalk_sign(secret)
        sep = '&' if '?' in url else '?'
        url = f'{url}{sep}timestamp={ts}&sign={sign}'

    data = json.dumps({
        'msgtype': 'text',
        'text': {'content': content}
    }).encode('utf-8')

    req = urllib.request.Request(url, data=data, method='POST')
    req.add_header('Content-Type', 'application/json; charset=utf-8')

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read().decode())
            if result.get('errcode') == 0:
                return True
            print(f"钉钉返回错误: {result}", file=sys.stderr)
            return False
    except Exception as e:
        print(f"钉钉发送失败: {e}", file=sys.stderr)
        return False


def send_wecom(content: str, webhook: str) -> bool:
    """发送企业微信消息"""
    data = json.dumps({
        'msgtype': 'text',
        'text': {'content': content}
    }).encode('utf-8')

    req = urllib.request.Request(webhook, data=data, method='POST')
    req.add_header('Content-Type', 'application/json; charset=utf-8')

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read().decode())
            if result.get('errcode') == 0:
                return True
            print(f"企业微信返回错误: {result}", file=sys.stderr)
            return False
    except Exception as e:
        print(f"企业微信发送失败: {e}", file=sys.stderr)
        return False


def send_pushplus(token: str, title: str, content: str) -> bool:
    """通过 PushPlus 推送到个人微信（需关注 pushplus 公众号）"""
    url = 'https://www.pushplus.plus/send'
    data = json.dumps({
        'token': token,
        'title': title,
        'content': content,
        'template': 'txt',
    }).encode('utf-8')

    req = urllib.request.Request(url, data=data, method='POST')
    req.add_header('Content-Type', 'application/json; charset=utf-8')

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read().decode())
            if result.get('code') == 200:
                return True
            print(f"PushPlus 返回错误: {result}", file=sys.stderr)
            return False
    except Exception as e:
        print(f"PushPlus 发送失败: {e}", file=sys.stderr)
        return False


def _send_trade_result(json_path):
    """读取交易结果 JSON，格式化为表格并发送"""
    if not json_path or not os.path.exists(json_path):
        print(f"文件不存在: {json_path}", file=sys.stderr)
        sys.exit(1)
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"读取 JSON 失败: {e}", file=sys.stderr)
        sys.exit(1)
    if not isinstance(data, list):
        data = [data]
    # 格式化为表格
    lines = ["股票代码 | 目标仓位 | 实际仓位", "-" * 30]
    for row in data:
        code = row.get("stock_code", row.get("股票", "-"))
        target = row.get("target", row.get("目标", "-"))
        actual = row.get("actual", row.get("实际", "-"))
        lines.append(f"{code} | {target} | {actual}")
    content = "\n".join(lines)
    content = f"Trader 交易结果\n{content}\n日期: {time.strftime('%Y-%m-%d %H:%M')}"
    pushplus_title = "Trader 交易结果"
    sent = False
    dingtalk = os.environ.get('DINGTALK_WEBHOOK')
    dingtalk_secret = os.environ.get('DINGTALK_SECRET') or None
    wecom = os.environ.get('WECOM_WEBHOOK')
    pushplus = os.environ.get('PUSHPLUS_TOKEN')
    if dingtalk:
        if send_dingtalk(content, dingtalk, dingtalk_secret):
            sent = True
    if wecom:
        if send_wecom(content, wecom):
            sent = True
    if pushplus:
        if send_pushplus(pushplus, pushplus_title, content):
            sent = True
    if not sent and not (dingtalk or wecom or pushplus):
        print("未配置通知渠道，跳过", file=sys.stderr)
    elif not sent:
        print("通知发送失败", file=sys.stderr)
        sys.exit(1)


def _load_env():
    """从项目根目录或当前工作目录加载 .env"""
    try:
        from dotenv import load_dotenv
        from pathlib import Path
        # 1) 项目根目录（scripts 的上级）
        project_root = Path(__file__).resolve().parent.parent
        for env_path in [project_root / '.env', Path.cwd() / '.env']:
            if env_path.exists():
                load_dotenv(env_path)
                break
    except ImportError:
        pass


def main():
    _load_env()

    if len(sys.argv) < 2:
        print("用法: notify.py <start|success|failure|trade_result> [详情消息]", file=sys.stderr)
        sys.exit(1)

    status = sys.argv[1].lower()
    detail = sys.argv[2] if len(sys.argv) > 2 else ""
    if status == 'trade_result':
        _send_trade_result(detail)
        return
    if status == 'start':
        detail = f"{os.environ.get('NOTIFY_TITLE', 'Pipeline')} 启动，执行中"
    title = os.environ.get('NOTIFY_TITLE', 'Pipeline')

    if status == 'start':
        emoji = '🚀'
        content = f"{emoji} {detail}\n日期: {time.strftime('%Y-%m-%d %H:%M')}"
        pushplus_title = detail
    elif status == 'success':
        emoji = '✅'
        status_cn = '执行成功'
        content = f"{emoji} {title} {status_cn}\n日期: {time.strftime('%Y-%m-%d %H:%M')}"
        pushplus_title = f"{title} {status_cn}"
        if detail:
            content += f"\n详情: {detail}"
    elif status == 'failure':
        emoji = '❌'
        status_cn = '执行失败'
        content = f"{emoji} {title} {status_cn}\n日期: {time.strftime('%Y-%m-%d %H:%M')}"
        pushplus_title = f"{title} {status_cn}"
        if detail:
            content += f"\n详情: {detail}"
    else:
        print(f"未知状态: {status}，应为 start、success、failure 或 trade_result", file=sys.stderr)
        sys.exit(1)

    sent = False
    dingtalk = os.environ.get('DINGTALK_WEBHOOK')
    dingtalk_secret = os.environ.get('DINGTALK_SECRET') or None
    wecom = os.environ.get('WECOM_WEBHOOK')
    pushplus = os.environ.get('PUSHPLUS_TOKEN')

    if dingtalk:
        if send_dingtalk(content, dingtalk, dingtalk_secret):
            sent = True
    if wecom:
        if send_wecom(content, wecom):
            sent = True
    if pushplus:
        if send_pushplus(pushplus, pushplus_title, content):
            sent = True

    if not sent and not (dingtalk or wecom or pushplus):
        print("未配置 DINGTALK_WEBHOOK、WECOM_WEBHOOK 或 PUSHPLUS_TOKEN，跳过通知", file=sys.stderr)
    elif not sent:
        print("通知发送失败", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
