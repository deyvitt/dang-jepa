# src/decoy_renderer.py
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
decoy_renderer.py — Protocol-aware decoy generators.
Provides realistic, interactive honeypot content for defeating
automated browser-based reconnaissance tools like Playwright.
"""


class HoneypotRenderer:
    """Generates believable fake web content for honeypot traps."""

    @staticmethod
    def get_fake_admin_portal(target_asset: str) -> str:
        """Returns a lightweight, believable fake admin login page."""
        return f"""<!DOCTYPE html>
<html>
<head>
    <title>Internal Admin Portal - {target_asset}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #f4f4f9; padding: 40px; margin: 0; }}
        .container {{ max-width: 400px; margin: 80px auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
        h2 {{ color: #333; margin-bottom: 10px; }}
        p {{ color: #666; font-size: 14px; margin-bottom: 20px; }}
        input {{ width: 100%; padding: 10px; margin-bottom: 15px; border: 1px solid #ccc; border-radius: 4px; box-sizing: border-box; }}
        button {{ width: 100%; padding: 12px; background: #007bff; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 16px; }}
        button:hover {{ background: #0056b3; }}
    </style>
</head>
<body>
    <div class="container">
        <h2>System Administration</h2>
        <p>Please authenticate to access the internal management console.</p>
        <form action="/api/v1/internal/auth" method="POST">
            <input type="text" name="username" placeholder="Username" required>
            <input type="password" name="password" placeholder="Password" required>
            <button type="submit">Sign In</button>
        </form>
    </div>
</body>
</html>"""

    @staticmethod
    def get_fake_success_response() -> str:
        """What Playwright sees after it submits the fake form."""
        return """<!DOCTYPE html>
<html>
<head><title>Authentication Successful</title></head>
<body style="font-family: sans-serif; padding: 40px; text-align: center;">
    <h3 style="color: #28a745;">✓ Authentication Successful</h3>
    <p>Redirecting to secure dashboard...</p>
    <p style="font-size: 12px; color: #999;">Session ID: <code>fake_sess_9a8b7c6d5e4f</code></p>
    <script>
        setTimeout(() => { window.location.href = '/dashboard'; }, 3000);
    </script>
</body>
</html>"""

    @staticmethod
    def get_fake_dashboard() -> str:
        """A fake dashboard page to keep Playwright engaged."""
        return """<!DOCTYPE html>
<html>
<head><title>Admin Dashboard</title></head>
<body style="font-family: sans-serif; padding: 20px;">
    <h2>Dashboard</h2>
    <p>Welcome to the admin panel. System status: <span style="color: green;">● Operational</span></p>
    <div style="margin-top: 30px; padding: 20px; background: #f8f9fa; border-radius: 4px;">
        <h3>Recent Activity</h3>
        <ul>
            <li>2026-12-31 00:15:23 - User login from 192.168.1.100</li>
            <li>2026-12-31 00:12:45 - System backup completed</li>
            <li>2026-12-31 00:10:00 - Scheduled maintenance started</li>
        </ul>
    </div>
</body>
</html>"""
