import os, json, math, argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

def parse_csv(s, cast=str):
    if s is None or s == "":
        return []
    return [cast(x.strip()) for x in s.split(",")]

def parse_range(s):
    a,b = s.split(",")
    return float(a), float(b)

def parse_frames_spec(spec, default_frames, num_first=0):
    if num_first and not spec:
        return default_frames[:num_first]
    if not spec:
        return default_frames
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:  # 0-11
            a,b = part.split("-")
            a,b = int(a), int(b)
            step = 1 if b >= a else -1
            out.extend(list(range(a, b + step, step)))
        elif ":" in part:  # 0:12[:step]
            seg = part.split(":")
            a = int(seg[0]) if seg[0] != "" else 0
            b = int(seg[1])
            step = int(seg[2]) if len(seg) > 2 and seg[2] != "" else 1
            out.extend(list(range(a, b, step)))
        else:
            out.append(int(part))
    # 去重并排序
    return sorted(set(out))

def box_corners_bev(x,y,dx,dy,yaw):
    c,s = math.cos(yaw), math.sin(yaw)
    pts = [(+dx/2,+dy/2),(+dx/2,-dy/2),(-dx/2,-dy/2),(-dx/2,+dy/2)]
    return [(x + c*px - s*py, y + s*px + c*py) for (px,py) in pts]

def load_weather_map(infos_pkl):
    if not infos_pkl:
        return None
    import pickle
    infos = pickle.load(open(infos_pkl,"rb"))
    return {i: {"weather": d.get("weather","Unknown"), "scene": d.get("scene","")} for i,d in enumerate(infos)}

def corner_xy(meta_loc):
    # 轴域坐标系位置
    mapping = {
        "upper left":  (0.01, 0.99, "top",  "left"),
        "upper right": (0.99, 0.99, "top",  "right"),
        "lower left":  (0.01, 0.01, "bottom","left"),
        "lower right": (0.99, 0.01, "bottom","right"),
    }
    return mapping.get(meta_loc, mapping["upper left"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump_dir", required=True, help="offline_infer_dump.py 的输出目录")
    ap.add_argument("--infos_pkl", default="", help="infos_val.pkl；若提供，标题角落会显示 weather/scene")
    ap.add_argument("--frames", default="", help="帧列表，可用 0,2,7 或 0-11 或 0:12[:step]")
    ap.add_argument("--num", type=int, default=0, help="未指定 --frames 时，取前 N 帧（例如 12）")
    ap.add_argument("--score_th", type=float, default=0.3)
    ap.add_argument("--class_names", default="Car,Pedestrian", help="逗号分隔，按 label id=1..N 映射")
    ap.add_argument("--xlim", default="0,70.4")
    ap.add_argument("--ylim", default="-40,40")
    ap.add_argument("--out_dir", default="", help="输出目录，默认 <dump_dir>/viz_bev")
    ap.add_argument("--dpi", type=int, default=160)
    ap.add_argument("--legend_all", action="store_true", help="图例显示所有类别（即使本帧未出现）")
    ap.add_argument("--legend_loc", default="upper right")
    ap.add_argument("--meta_loc", default="upper left", help="信息框位置（upper/lower left/right）")
    args = ap.parse_args()

    dump = Path(args.dump_dir)
    frames_dir = dump / "frames"
    assert frames_dir.is_dir(), f"Not found: {frames_dir}"

    cls_names = parse_csv(args.class_names, str)
    palette = ["tab:blue","tab:orange","tab:green","tab:red","tab:purple","tab:brown","tab:pink","tab:gray","tab:olive","tab:cyan"]
    cls_colors = {i+1: palette[i % len(palette)] for i in range(len(cls_names))}

    all_frames_sorted = sorted(int(p.stem) for p in frames_dir.glob("*.json"))
    default_list = all_frames_sorted[:12]  # “默认 12 帧”
    frames = parse_frames_spec(args.frames, default_list, num_first=args.num)

    xlim = parse_range(args.xlim)
    ylim = parse_range(args.ylim)

    out_dir = Path(args.out_dir) if args.out_dir else (dump / "viz_bev")
    out_dir.mkdir(parents=True, exist_ok=True)

    weather_map = load_weather_map(args.infos_pkl)
    mx, my, va, ha = corner_xy(args.meta_loc)

    for fi in frames:
        fpath = frames_dir / f"{fi}.json"
        data = json.loads(fpath.read_text(encoding="utf-8"))

        boxes = data.get("boxes_lidar", [])
        scores = data.get("scores", [])
        labels = data.get("labels", [])

        keep = [i for i,(s,l) in enumerate(zip(scores,labels)) if (s is None or s >= args.score_th)]
        boxes = [boxes[i] for i in keep]
        scores = [scores[i] for i in keep]
        labels = [labels[i] for i in keep]

        fig, ax = plt.subplots(figsize=(6,6), dpi=args.dpi)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.grid(True, ls="--", alpha=0.3)

        for (x,y,z,dx,dy,dz,yaw), lab, sc in zip(boxes, labels, scores):
            poly = Polygon(box_corners_bev(x,y,dx,dy,yaw), closed=True, fill=False,
                           lw=2, ec=cls_colors.get(lab,"k"), alpha=0.9)
            ax.add_patch(poly)
            ax.plot([x],[y], marker=".", ms=3, color=cls_colors.get(lab,"k"))

        # 标题简洁
        ax.set_title(f"Frame {fi}  (th={args.score_th})")

        # 角落信息框：weather / scene
        if weather_map and fi in weather_map:
            w = weather_map[fi].get("weather","Unknown")
            scn = weather_map[fi].get("scene","")
            lines = [f"weather: {w}"]
            if scn: lines.append(f"scene: {scn}")
            ax.text(mx, my, "\n".join(lines), transform=ax.transAxes,
                    va=va, ha=ha, fontsize=9,
                    bbox=dict(boxstyle="round", fc="w", alpha=0.85, lw=0.5))

        # 图例
        handles, labels_txt = [], []
        classes_for_legend = range(1, len(cls_names)+1) if args.legend_all else sorted(set(labels))
        for lid in classes_for_legend:
            if 1 <= lid <= len(cls_names):
                h = plt.Line2D([0],[0], color=cls_colors.get(lid,"k"), lw=3)
                handles.append(h)
                labels_txt.append(cls_names[lid-1])
        if handles:
            ax.legend(handles, labels_txt, loc=args.legend_loc, framealpha=0.9)

        out = out_dir / f"bev_{fi:04d}.png"
        fig.tight_layout(); fig.savefig(out); plt.close(fig)
        print(f"Wrote {out}")

if __name__ == "__main__":
    main()
