#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, sys
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=2000)
    args = ap.parse_args()
    try:
        import carla
    except Exception as e:
        print("import carla failed:", repr(e)); sys.exit(1)
    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(3.0)
        print("server:", client.get_server_version())
        w = client.get_world()
        print("map:", w.get_map().name)
        print("OK")
    except Exception as e:
        print("connect failed:", repr(e)); sys.exit(2)
if __name__ == "__main__":
    main()
