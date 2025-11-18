import os
import requests
from datetime import datetime, timedelta, timezone

SCAN_BASE_URL = os.getenv("LZSCAN_BASE_URL", "https://scan.layerzero-api.com/v1")


def get_wallet_messages(address: str, limit: int = 50):
    """Fetch recent messages initiated by a wallet using the official Scan API."""
    url = f"{SCAN_BASE_URL}/messages/wallet/{address}"
    params = {"limit": limit}
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    data = r.json().get("data", [])
    return data


def summarize_wallet(address: str, limit: int = 100) -> str:
    """Return a simple human summary of a wallet's LayerZero usage."""
    try:
        msgs = get_wallet_messages(address, limit=limit)
    except Exception:
        return "I could not fetch data for that address from LayerZero Scan."

    if not msgs:
        return "This address has no recent LayerZero messages (or none visible with the current limits)."

    total = len(msgs)
    by_status = {}
    by_path = {}

    for m in msgs:
        status = (m.get("status", {}) or {}).get("name", "UNKNOWN")
        by_status[status] = by_status.get(status, 0) + 1

        p = m.get("pathway", {}) or {}
        src = p.get("srcEid")
        dst = p.get("dstEid")
        key = f"{src}->{dst}"
        by_path[key] = by_path.get(key, 0) + 1

    lines = []
    lines.append(f"Address {address} recent LayerZero activity:")
    lines.append(f"- Total messages scanned: {total}")

    if by_status:
        top = ", ".join([f"{k}: {v}" for k, v in by_status.items()])
        lines.append(f"- Status breakdown: {top}")

    if by_path:
        top_paths = sorted(by_path.items(), key=lambda x: x[1], reverse=True)[:5]
        pretty = ", ".join([f"{k} ({v})" for k, v in top_paths])
        lines.append(f"- Most common pathways: {pretty}")

    return "\n".join(lines)


# def get_message_count_last_1d() -> str:
#     """Very simple MVP: count messages in last 30 days using /messages/latest pagination."""
#     try:
#         now = datetime.now(timezone.utc)
#         start_time = now - timedelta(days=30)
#         start_iso = start_time.isoformat()
#         end_iso = now.isoformat()

#         url = f"{SCAN_BASE_URL}/messages/latest"
#         params = {
#             "start": start_iso,
#             "end": end_iso,
#             "limit": 100,
#         }

#         total = 0
#         next_token = None

#         while True:
#             if next_token:
#                 params["nextToken"] = next_token

#             r = requests.get(url, params=params, timeout=10)
#             r.raise_for_status()
#             body = r.json()
#             data = body.get("data", [])
#             total += len(data)

#             next_token = body.get("nextToken")
#             if not next_token:
#                 break

#         return f"In the last 30 days, there were roughly {total} LayerZero messages observed via Scan."
#     except Exception:
#         return "I could not fetch recent LayerZero volume from Scan right now."
