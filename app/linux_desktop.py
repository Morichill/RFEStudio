"""Start the Linux desktop or run its offline installation check."""
import argparse
import os
import subprocess
import sys

import server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=43861)
    args = parser.parse_args()
    if args.self_test:
        result = server.api('selftest', {})
        print(result['log'])
        return 0 if result['ok'] else 1
    with server.ThreadingHTTPServer(('127.0.0.1', args.port), server.Handler) as http:
        url = f"http://127.0.0.1:{http.server_port}/"
        print(url, " · Ctrl+C для остановки сервера", flush=True)
        if not args.no_browser:
            env = os.environ.copy()
            env.pop("LD_LIBRARY_PATH", None)
            try:
                subprocess.Popen(["xdg-open", url], env=env)
            except OSError:
                print("Откройте адрес вручную в браузере.", file=sys.stderr)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
    return 0


if __name__ == '__main__':
    sys.exit(main())
