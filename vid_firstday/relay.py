"""Receive project result files from act-env2 into the workstation inbox."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import subprocess
from pathlib import Path
from project_config import CLUSTER_EGRESS, LOCAL_INBOX, RELAY_HOST, RELAY_PORT, REPO


class Transfer(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.client_address[0] != CLUSTER_EGRESS or self.path != '/code':
            return self.send_error(403)
        archive = subprocess.check_output(['git', '-C', str(REPO), 'archive', 'HEAD'])
        self.send_response(200)
        self.send_header('Content-Length', str(len(archive)))
        self.end_headers()
        self.wfile.write(archive)

    def do_PUT(self):
        name = self.path.lstrip('/')
        size = int(self.headers.get('Content-Length', -1))
        if (self.client_address[0] != CLUSTER_EGRESS or name != Path(name).name
                or not name.startswith('v6_') or not 0 <= size <= 300_000_000):
            return self.send_error(403)
        tmp = LOCAL_INBOX / ('.' + name + '.incoming')
        with tmp.open('wb') as output:
            remaining = size
            while remaining:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    return self.send_error(400)
                output.write(chunk)
                remaining -= len(chunk)
        os.replace(tmp, LOCAL_INBOX / name)
        self.send_response(200)
        self.send_header('Content-Length', '0')
        self.end_headers()


if __name__ == '__main__':
    LOCAL_INBOX.mkdir(exist_ok=True, parents=True)
    ThreadingHTTPServer((RELAY_HOST, RELAY_PORT), Transfer).serve_forever()
