"""Phase windows for the identity / action split.

Each action window is one motion inside an existing clip, and its caption
names only that motion. Identity windows are the three turnaround sheets
plus short standing holds. Scale-changing walks are left out.

Timings come from the repeated cycles visible in the 12s and 5s clips:
a gesture and its return about every six seconds, a crouch and stand
about every four seconds. Starts are aligned to multiples of four frames.
"""

import json
import subprocess
from pathlib import Path

CLIPS = Path("/home/yi.yang/src/videoGenV2/project/deepseek/video_data_raw/clips")
OUT = CLIPS / "phases_f49f.jsonl"
FFPROBE = "/home/yi.yang/miniforge3/envs/videogen-v2/bin/ffprobe"
PREFIX = "蓝色长发蓝眼睛的鲸鱼娘，女仆装，围裙上有鲸鱼图案，赛璐璐动画。"

# 12s clips whose person grows or shrinks. A phase there would teach scale change.
SKIP = {
    "act_walk_hall_01.mp4",
    "act_walk_back_01.mp4",
    "act_walk_back_short_01.mp4",
    "ref_walk_back_01.mp4",
    "ref_walk_back_02.mp4",
    "ref_back_01.mp4",
    "ref_side_01.mp4",
}


def probe(path):
    raw = subprocess.check_output([
        FFPROBE, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate,nb_frames,duration",
        "-of", "json", str(path),
    ], text=True)
    stream = json.loads(raw)["streams"][0]
    num, den = stream["avg_frame_rate"].split("/")
    fps = float(num) / float(den)
    frames = stream.get("nb_frames")
    if frames and frames != "N/A":
        count = int(frames)
    else:
        count = int(float(stream["duration"]) * fps)
    return fps, count


def aligned(sec, fps, nframes, length):
    start = int(sec * fps)
    start -= start % 4
    if start < 0 or start + length > nframes:
        return None
    return start


def main():
    meta = {}
    rows = []
    skipped = []

    def add(source, file, sec, length, role, view, body, weight=1.0):
        if file in SKIP:
            return
        if source == "sheet":
            start = 0
            fps = 0.0
        else:
            if file not in meta:
                fps, count = probe(CLIPS / file)
                meta[file] = (fps, count)
            fps, count = meta[file]
            start = aligned(sec, fps, count, length)
            if start is None:
                skipped.append("%s@%.2f len %s" % (file, sec, length))
                return
        rows.append({
            "id": "%s_%s_%s" % (Path(file).stem if source == "clip" else file, role, len(rows)),
            "source": source,
            "file": file,
            "start": start,
            "frames": length,
            "role": role,
            "view": view,
            "caption": PREFIX + body,
            "sample_weight": weight,
            "fps": fps,
            "tier": role,
        })

    stand = "站立，双脚不迈步。镜头固定，全身从头发到鞋子都留在画面里。"
    add("sheet", "正面", 0, 17, "identity", "正面", "正面全身，" + stand, 4.0)
    add("sheet", "侧面", 0, 17, "identity", "侧面", "左侧面全身，" + stand, 4.0)
    add("sheet", "背面或转身", 0, 17, "identity", "背面或转身", "背面全身，看不见脸。" + stand, 4.0)

    # Standing holds between the two repetitions of a 12s clip, and the standing
    # tail of the 5s back crouch. Caption names the stance, not the gesture.
    for file, view, body in (
        ("act_point_lamp_01.mp4", "正面", "正面全身，站立，双手在身侧。镜头固定，全身从头发到鞋子都留在画面里。"),
        ("act_wave_room_01.mp4", "正面", "正面全身，站立，双手在身侧。镜头固定，全身从头发到鞋子都留在画面里。"),
        ("act_bow_front_01.mp4", "正面", "正面全身，站立，双手在身侧。镜头固定，全身从头发到鞋子都留在画面里。"),
        ("act_arms_front_01.mp4", "正面", "正面全身，站立，双手在身侧。镜头固定，全身从头发到鞋子都留在画面里。"),
        ("ref_stand_01.mp4", "正面", "正面全身，站立，双手在身前。镜头固定，全身从头发到鞋子都留在画面里。"),
        ("act_raise_side_01.mp4", "侧面", "左侧面全身，站立，手在身侧。镜头固定，全身从头发到鞋子都留在画面里。"),
        ("act_crouch_back_01.mp4", "背面或转身", "背面全身，站立，双手在身侧。镜头固定，全身从头发到鞋子都留在画面里。"),
        ("act_clasp_back_01.mp4", "背面或转身", "背面全身，站立，双手在身侧。镜头固定，全身从头发到鞋子都留在画面里。"),
    ):
        times = (8.5,) if file.startswith("ref_") else ((4.0,) if file == "act_crouch_back_01.mp4" else (5.2, 11.0))
        for sec in times:
            add("clip", file, sec, 17, "identity", view, body)

    # (file, view, do_body, return_body). Two cycles, six seconds apart.
    gesture = [
        ("act_point_lamp_01.mp4", "正面",
         "正面全身，右手抬起指向头顶。双脚不移动。镜头固定。",
         "正面全身，抬起的右手放下，站直。镜头固定。"),
        ("act_wave_room_01.mp4", "正面",
         "正面全身，右手抬到肩高挥动。双脚不迈步。镜头固定。",
         "正面全身，挥动的右手放下，站直。镜头固定。"),
        ("act_wave_balcony_01.mp4", "正面",
         "正面全身，右手抬到肩高挥动。双脚不迈步。镜头固定。",
         "正面全身，挥动的右手放下，站直。镜头固定。"),
        ("act_arms_front_01.mp4", "正面",
         "正面全身，双手抬到胸前伸直，掌心向下。双脚不迈步。镜头固定。",
         "正面全身，胸前的双手放下，站直。镜头固定。"),
        ("act_cup_front_01.mp4", "正面",
         "正面全身，右手拿起杯子举到胸前。镜头固定。",
         "正面全身，右手把杯子放回桌上。镜头固定。"),
        ("act_bow_front_01.mp4", "正面",
         "正面全身，向前鞠躬，双手沿身侧向下。双脚不移动。镜头固定。",
         "正面全身，从鞠躬站直。镜头固定。"),
        ("act_look_window_01.mp4", "正面",
         "正面全身，抬头看上方，双手留在身侧。镜头固定。",
         "正面全身，把头低下，站直。镜头固定。"),
        ("act_raise_side_01.mp4", "侧面",
         "左侧面全身，把手抬到肩高，五指分开。镜头固定。",
         "左侧面全身，抬起的手放下。镜头固定。"),
        ("act_apple_side_01.mp4", "侧面",
         "左侧面全身，用手拿起桌上的苹果。保持侧面。镜头固定。",
         "左侧面全身，把苹果放回桌上。保持侧面。镜头固定。"),
        ("act_bend_side_01.mp4", "侧面",
         "左侧面全身，向身前弯腰，双手伸到桌面上方。镜头固定。",
         "左侧面全身，从弯腰站直。镜头固定。"),
        ("act_clasp_back_01.mp4", "背面或转身",
         "背面全身，双手绕到身前交握，肘向两侧。不回头。镜头固定。",
         "背面全身，交握的双手放回身侧。不回头。镜头固定。"),
    ]
    for file, view, do_body, ret_body in gesture:
        for cycle in (0.0, 6.0):
            add("clip", file, 1.0 + cycle, 49, "action", view, do_body)
            add("clip", file, 4.0 + cycle, 33, "action", view, ret_body)
    # The later half of this clip turns toward the camera, so only the first cycle.
    add("clip", "act_wave_right_01.mp4", 1.0, 49, "action", "侧面",
        "右侧面全身，抬手挥动。镜头固定。")
    add("clip", "act_wave_right_01.mp4", 4.0, 33, "action", "侧面",
        "右侧面全身，挥动的手放下。镜头固定。")

    # Crouch or sit, three times across 12s.
    crouch = [
        ("act_crouch_ball_01.mp4", "正面",
         "正面全身，蹲下，双手把球捧在身前。镜头固定。",
         "正面全身，从蹲姿站直，双手和球留在身前。镜头固定。"),
        ("act_crouch_side_01.mp4", "侧面",
         "左侧面全身，蹲下，双手留在身前。镜头固定。",
         "左侧面全身，从蹲姿站直，双手留在身前。镜头固定。"),
        ("act_sit_chair_01.mp4", "正面",
         "正面全身，坐到椅子上，双手放在膝上。镜头固定。",
         "正面全身，从椅子上站起来。镜头固定。"),
        ("act_sit_side_01.mp4", "侧面",
         "左侧面全身，坐到长椅上。保持侧面。镜头固定。",
         "左侧面全身，从长椅上站起来。保持侧面。镜头固定。"),
    ]
    for file, view, down, up in crouch:
        for cycle in (0.0, 4.0, 8.0):
            add("clip", file, 0.3 + cycle, 33, "action", view, down)
            add("clip", file, 2.2 + cycle, 33, "action", view, up)

    gait = [
        ("act_walk_side_01.mp4", "侧面", "左侧面全身，向画面左侧走，前后脚分开，不转向镜头。镜头固定。"),
        ("act_walk_right_01.mp4", "侧面", "右侧面全身，向画面右侧走，前后脚分开。镜头固定。"),
        ("act_march_class_01.mp4", "正面", "正面全身，左右脚轮流抬起，两脚不交叉。镜头固定。"),
        ("act_lift_feet_01.mp4", "正面", "正面全身，左右脚交替抬离地面再放下，两脚不交叉。镜头固定。"),
        ("act_swing_arms_01.mp4", "侧面", "左侧面全身，站住，双臂沿身体前后摆动，脚不迈步。镜头固定。"),
        ("act_jog_side_01.mp4", "侧面", "左侧面全身，向左小跑，前后脚分开。镜头固定。"),
    ]
    for file, view, body in gait:
        for sec in (1.0, 7.0):
            add("clip", file, sec, 49, "action", view, body)

    # One pass, about five seconds.
    add("clip", "act_crouch_back_01.mp4", 0.2, 49, "action", "背面或转身",
        "背面全身，蹲下，双手在身前抱着球，肘向两侧。镜头固定。")
    add("clip", "act_crouch_back_01.mp4", 2.8, 33, "action", "背面或转身",
        "背面全身，从蹲姿站直，双手留在身前。镜头固定。")
    add("clip", "act_raise_back_01.mp4", 0.6, 33, "action", "背面或转身",
        "背面全身，右手从身侧抬到肩高，肘向外侧弯。不回头。镜头固定。")
    add("clip", "act_raise_back_01.mp4", 2.6, 33, "action", "背面或转身",
        "背面全身，抬起的右手放下。不回头。镜头固定。")
    add("clip", "act_cup_back_01.mp4", 0.6, 33, "action", "背面或转身",
        "背面全身，右手伸到身前拿起杯子，肘留在身侧。镜头固定。")
    add("clip", "act_cup_back_01.mp4", 2.6, 33, "action", "背面或转身",
        "背面全身，右手把杯子放回。镜头固定。")
    add("clip", "act_bow_back_01.mp4", 0.6, 33, "action", "背面或转身",
        "背面全身，向前鞠躬，双手沿身侧向下。不回头。镜头固定。")
    add("clip", "act_bow_back_01.mp4", 2.6, 33, "action", "背面或转身",
        "背面全身，从鞠躬站直。不回头。镜头固定。")
    add("clip", "act_push_door_01.mp4", 0.8, 33, "action", "背面或转身",
        "背面全身，双手放到身前的门上向前推。不回头。镜头固定。")
    add("clip", "act_push_door_01.mp4", 2.8, 33, "action", "背面或转身",
        "背面全身，推门的双手放下。不回头。镜头固定。")
    add("clip", "act_pole_front_01.mp4", 1.0, 49, "action", "正面",
        "正面全身，双手握住身前一根竖着的木棍。镜头固定。")
    add("clip", "act_box_front_01.mp4", 1.0, 49, "action", "正面",
        "正面全身，双手把盒子抱在胸口。镜头固定。")
    add("clip", "act_box_front_01.mp4", 7.0, 49, "action", "正面",
        "正面全身，双手把盒子抱在胸口。镜头固定。")

    # Reference-to-video clips are 30fps and about 10s. One window on the
    # action, without a guessed return, so the caption stays inside the frames.
    refs = [
        ("ref_point_lamp_01.mp4", "正面", "正面全身，右手抬起指向头顶。双脚不移动。镜头固定。"),
        ("ref_raise_room_01.mp4", "正面", "正面全身，一只手抬到头的高度。双脚不移动。镜头固定。"),
        ("ref_wave_balcony_01.mp4", "正面", "正面全身，抬手挥动。镜头固定。"),
        ("ref_march_class_01.mp4", "正面", "正面全身，左右脚轮流抬起。镜头固定。"),
        ("ref_crouch_ball_01.mp4", "正面", "正面全身，蹲下，双手把球捧在身前。镜头固定。"),
        ("ref_box_front_01.mp4", "正面", "正面全身，双手把盒子抱在胸口。镜头固定。"),
        ("ref_sit_chair_01.mp4", "正面", "正面全身，坐到椅子上。镜头固定。"),
        ("ref_cup_front_01.mp4", "正面", "正面全身，右手拿起桌上的杯子。镜头固定。"),
        ("ref_walk_side_01.mp4", "侧面", "左侧面全身，向画面左侧走，前后脚分开。镜头固定。"),
        ("ref_bow_side_01.mp4", "侧面", "左侧面全身，向前鞠躬。镜头固定。"),
        ("ref_raise_side_01.mp4", "侧面", "左侧面全身，把手抬到肩高。镜头固定。"),
        ("ref_apple_side_01.mp4", "侧面", "左侧面全身，拿起桌上的苹果。保持侧面。镜头固定。"),
        ("ref_bend_side_01.mp4", "侧面", "左侧面全身，向身前弯腰。镜头固定。"),
        ("ref_jog_side_01.mp4", "侧面", "左侧面全身，向左小跑，前后脚分开。镜头固定。"),
        ("ref_swing_side_01.mp4", "侧面", "左侧面全身，站住，双臂前后摆动。镜头固定。"),
        ("ref_clasp_front_01.mp4", "正面", "正面全身，双手在身前交握。镜头固定。"),
        ("ref_cup_back_01.mp4", "背面或转身", "背面全身，右手伸到身前拿起杯子，肘留在身侧。镜头固定。"),
    ]
    for file, view, body in refs:
        for sec in (1.5, 6.0):
            add("clip", file, sec, 41, "action", view, body)

    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    ident = [r for r in rows if r["role"] == "identity"]
    action = [r for r in rows if r["role"] == "action"]
    print("PHASES %s identity %s action %s captions %s" % (
        len(rows), len(ident), len(action), len({r["caption"] for r in rows})))
    print("SKIPPED %s" % (len(skipped)))
    for item in skipped:
        print("SKIP", item)


if __name__ == "__main__":
    main()
