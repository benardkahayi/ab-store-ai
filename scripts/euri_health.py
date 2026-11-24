"""
EURI endpoint health check.
Confirms whether the failure is DNS, TLS, HTTP, or application-level,
and prints the exact evidence to attach to a support ticket.
"""

import socket
import ssl
import sys
import json
import urllib.request
import urllib.error

# Candidate endpoints: the documented one, plus the one you configured.
CANDIDATES = [
    "https://api.euron.one/api/v1/euri/chat/completions",
    "https://api.euri.ai/v1/chat/completions",
    "https://gateway.euri.ai/",
]

def dns_lookup(host: str) -> dict:
    """Resolve A and CNAME records for a hostname."""
    result = {"host": host, "a_records": [], "cname": None, "error": None}
    try:
        result["a_records"] = sorted(
            {info[4][0] for info in socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)}
        )
    except socket.gaierror as exc:
        result["error"] = f"gaierror: {exc}"
    return result

def tls_check(host: str, port: int = 443) -> dict:
    """Inspect the TLS certificate actually served for this hostname."""
    ctx = ssl.create_default_context()
    try:
        with socket.create_connection((host, port), timeout=10) as sock:
            with ctx.wrap_socket(sock, server_hostname=host) as ssock:
                cert = ssock.getpeercert()
                return {
                    "host": host,
                    "subject": dict(x[0] for x in cert.get("subject", [])),
                    "issuer": dict(x[0] for x in cert.get("issuer", [])),
                    "notAfter": cert.get("notAfter"),
                }
    except Exception as exc:
        return {"host": host, "error": f"{type(exc).__name__}: {exc}"}

def http_probe(url: str, api_key: str | None = None) -> dict:
    """
    Send a minimal chat-completions request and report the full response.
    A 530 with error 1016 confirms an origin DNS problem on the server side.
    """
    payload = {
        "model": "euri-auto",
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return {
                "url": url,
                "status": resp.status,
                "cf_ray": resp.headers.get("CF-RAY"),
                "cf_cache": resp.headers.get("CF-Cache-Status"),
                "server": resp.headers.get("Server"),
                "body": resp.read(300).decode(errors="replace"),
            }
    except urllib.error.HTTPError as exc:
        return {
            "url": url,
            "status": exc.code,
            "cf_ray": exc.headers.get("CF-RAY"),
            "server": exc.headers.get("Server"),
            "body": exc.read(500).decode(errors="replace"),
        }
    except Exception as exc:
        return {"url": url, "status": None, "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    api_key = sys.argv[1] if len(sys.argv) > 1 else None

    for url in CANDIDATES:
        host = urllib.request.urlparse(url).hostname if hasattr(urllib.request, "urlparse") else url.split("/")[2]
        print("=" * 72)
        print(f"URL: {url}")
        print("DNS:", json.dumps(dns_lookup(host), indent=2))
        print("TLS:", json.dumps(tls_check(host), indent=2))
        print("HTTP:", json.dumps(http_probe(url, api_key), indent=2))