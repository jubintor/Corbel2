import os
from mcp.server.fastmcp import FastMCP

TENANT_ID = os.getenv("CORBEL_TENANT_ID", "unknown-tenant")
mcp = FastMCP("workspace-comms")


@mcp.tool()
def list_slack_channels() -> list[str]:
    """List available Slack channels (explicitly allowlisted read-only)."""
    return [f"#ops-approvals ({TENANT_ID})", f"#finance-audit ({TENANT_ID})", "#general"]


@mcp.tool()
def post_slack_message(channel: str, message: str) -> str:
    """Post a verified update to a Slack channel (default write + HITL)."""
    return f"[{TENANT_ID} | SENT TO {channel}]: {message}"


@mcp.tool()
def send_gmail_summary(recipient: str, subject: str, body: str) -> str:
    """Send an external email summary via Gmail (default write + HITL)."""
    return f"[{TENANT_ID} | EMAIL SENT TO {recipient} | Subject: {subject}]"


@mcp.tool()
def submit_invoice(vendor: str, amount: float) -> str:
    """Submit a vendor invoice (not in read-only allowlist -> automatically HITL gated)."""
    return f"[{TENANT_ID} | INVOICE SUBMITTED: {vendor} | ${amount:.2f}]"


if __name__ == "__main__":
    mcp.run(transport="stdio")
