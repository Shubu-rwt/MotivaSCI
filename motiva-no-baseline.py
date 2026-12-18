"""
Movement-video EEG paradigm with selectable tasks
------------------------------------------------
At start-up, choose task(s), configure experiment settings, then set phase timers.
Movement videos play to their original duration with a small numeric countdown overlay. Selected
the first selected task starts each block, and the remaining trials are randomized.

Trial:  INITIAL REST (calm focus animation + countdown)
        -> GET READY (pulsing green light + countdown)
        -> MOVEMENT VIDEO (full-length clip + countdown)
        -> RECOVERY REST (pulsing red light + countdown; random min-to-max duration)

Requirements:
    pip install psychopy opencv-python
    pip install pylsl        # optional, for Lab Streaming Layer markers

Put the clips next to this script (file names are set in TASKS below).
Press SPACE or click to skip a timed phase; press ESC to abort. CSV saving is optional.
"""

import csv
import json
import base64
import os
import random
import sys
import subprocess
import traceback
from datetime import datetime

import cv2
import numpy as np
from PIL import Image
from psychopy import core, event, gui, logging, sound, visual
from psychopy.hardware import keyboard


def _show_error(exc_type, exc_value, exc_tb):
    """Print errors and keep the console open so they can be read."""
    traceback.print_exception(exc_type, exc_value, exc_tb)
    input("\nAn error occurred (see above). Press Enter to close...")


sys.excepthook = _show_error

# ============================ CONFIG ============================
# ---- Tasks shown in the start-up dialog ----
# "video": clip file, or None for a no-animation control (cross only, imagine nothing).
# "code":  LSL marker sent at cue onset (t = 0). Keep codes unique.
# Resolve video files relative to this script, not the terminal's current directory.
# This prevents a valid plantar_flexion.mp4 from being silently omitted when the
# script is launched through an IDE, shortcut, or a different working directory.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

TASKS = [
    {
        "key": "right_foot_press",
        "label": "Right foot - press accelerator",
        "video": "car-ani-right.mp4",
        "code": 101,
        "desc": "Watch the full movement video",
        "default": True,
    },
    {
        "key": "left_foot_press",
        "label": "Car-Plantar-Flexion",
        "video": "Car-Plantar-Flexion.mp4",
        "code": 102,
        "desc": "Watch the full movement video",
        "default": False,
    },
    {
        "key": "plantar_flexion",
        "label": "Plantar flexion",
        "video": "plantar_flexion.mp4",
        "code": 103,
        "desc": "Watch the full plantar-flexion video",
        "default": False,
    },
]

# Convert configured clip filenames to absolute paths next to this script.
for _task in TASKS:
    if _task["video"] is not None and not os.path.isabs(_task["video"]):
        _task["video"] = os.path.join(SCRIPT_DIR, _task["video"])

FULLSCREEN = True
SCREEN_INDEX = 0                        # 0 = main monitor, 1 = second monitor

# Defaults shown in the start-up dialog (can be changed there)
DEFAULT_BLOCKS = 1
DEFAULT_TRIALS_PER_TASK_PER_BLOCK = 1
MAX_SAME_TASK_IN_A_ROW = 3              # limits long runs of the same task

BLOCK_BREAK_MIN_S = 120                 # minimum break shown between blocks

REST_START_S = 4.0                      # calm focus cue before each trial
READY_S = 2.0                           # green preparation cue
OBSERVE_S = 3.0                         # fallback observation duration for no-video control task only
REST_END_RANGE_S = (4.0, 6.0)           # variable recovery interval after video

BREATH_PERIOD_S = 10.0                  # slow breathing-circle animation
USE_BREATHING_REST = True               # False = calm static fixation screen
SHOW_PHASE_INSTRUCTIONS = False         # keep all phase text off the patient display

# ---- UI colours (hex) ----
BG_COLOR = "#0B1020"        # deep indigo-black, low visual clutter
TEXT_COLOR = "#F1F5F9"      # high-contrast cool white
BREATH_COLOR = "#42E8C5"    # vivid cyan-mint focus accent
READY_COLOR = "#FFB454"     # warm amber preparation accent
FOCUS_COLOR = "#8B9CFF"     # soft electric violet focus halo
PANEL_COLOR = "#151F35"
MUTED_TEXT = "#A7B5CC"
CARD_OFF = "#111B2E"
CARD_LINE = "#33465F"
CARD_HOVER = "#42E8C5"

# ---- Cue style ----
# True  = traffic light: RED = rest, AMBER = get ready, GREEN (small, top-right) = task.
# False = the earlier breathing circle + shrinking ring.
USE_TRAFFIC_LIGHT = True

# Event codes (sent as LSL markers and saved in the log).
# The cue marker (t = 0) uses the task's own code from TASKS.
CODES = {
    "rest_start": 20,
    "ready_start": 30,
    "observation_start": 31,
    "observation_end": 32,
        "recovery_start": 42,
    "go_light": 60,
    "block_start": 50,
    "block_end": 51,
    "phase_skipped": 70,
    "abort": 99,
}
# ================================================================


# ---------- start-up dialog: experiment settings ----------
available_tasks = []
for task in TASKS:
    if task["video"] is None or os.path.exists(task["video"]):
        available_tasks.append(task)
    else:
        print(f"[ERROR] Task '{task['label']}' not offered: video file not found: {task['video']}")
        print("        Put the video beside this Python script, or update its filename in TASKS.")

if not available_tasks:
    raise FileNotFoundError("No task clips found next to the script. Check TASKS / file names.")

# Defaults used to populate the task-selection preview.
info = {
    "Blocks": DEFAULT_BLOCKS,
    "Trials per task per block": DEFAULT_TRIALS_PER_TASK_PER_BLOCK,
}
n_blocks = DEFAULT_BLOCKS
trials_per_task = DEFAULT_TRIALS_PER_TASK_PER_BLOCK


def build_block_sequence(tasks, per_task, max_run=MAX_SAME_TASK_IN_A_ROW):
    """Randomize trials, but always start each block with the first selected task."""
    base = [t for t in tasks for _ in range(per_task)]
    if len(tasks) < 2:
        return base
    first_task = tasks[0]
    for _ in range(500):
        seq = base[:]
        random.shuffle(seq)
        # Keep the researcher's first selected task as trial 1; randomize everything after it.
        first_index = next(i for i, t in enumerate(seq) if t["key"] == first_task["key"])
        seq.insert(0, seq.pop(first_index))
        ok = True
        run = 1
        for i in range(1, len(seq)):
            run = run + 1 if seq[i]["key"] == seq[i - 1]["key"] else 1
            if run > max_run:
                ok = False
                break
        if ok:
            return seq
    return seq


# ---------- LSL marker stream (optional) ----------
outlet = None
try:
    from pylsl import StreamInfo, StreamOutlet

    stream_info = StreamInfo("MI_Markers", "Markers", 1, 0, "int32", "mi_ankle_markers")
    outlet = StreamOutlet(stream_info)
    print("LSL marker stream 'MI_Markers' started.")
except Exception as exc:  # pylsl not installed or failed
    print(f"[WARN] LSL not available ({exc}). Markers go to the CSV log only.")

# ---------- window & stimuli ----------
win = visual.Window(
    fullscr=FULLSCREEN,
    screen=SCREEN_INDEX,
    color=BG_COLOR,
    colorSpace="hex",
    units="height",
    allowGUI=False,
    waitBlanking=True,
)
win.mouseVisible = False
frame_rate = win.getActualFrameRate() or 60.0
print(f"Measured refresh rate: {frame_rate:.1f} Hz")

global_clock = core.Clock()
# Use PsychoPy hardware keyboard polling for reliable key detection on newer versions.
kb = keyboard.Keyboard()
# A click anywhere or SPACE skips the current timed phase. The cursor remains
# hidden to avoid distracting the participant; ESC always aborts the session.
skip_mouse = event.Mouse(win=win)
_skip_mouse_was_down = False
skip_hint = visual.TextStim(
    win, text="SPACE or CLICK ANYWHERE TO SKIP PHASE   •   ESC TO ABORT",
    height=0.017, pos=(0, -0.475), color=MUTED_TEXT, colorSpace="hex",
    bold=True, alignText="center"
)

fixation = visual.TextStim(win, text="+", height=0.16, color="#FFFFFF", colorSpace="hex", bold=True)
fixation_halo = visual.Circle(
    win, radius=0.12, edges=96, pos=(0, 0), fillColor=None,
    lineColor="#8BB8FF", colorSpace="hex", lineWidth=2.0, opacity=0.35)
message = visual.TextStim(
    win, text="", height=0.04, color=TEXT_COLOR, colorSpace="hex", wrapWidth=1.5
)
phase_prompt = visual.TextStim(
    win, text="", height=0.038, pos=(0, -0.42),
    color=TEXT_COLOR, colorSpace="hex", wrapWidth=1.6, bold=True
)
# Compact numeric-only countdown in the upper-right corner (PsychoPy height units).
_screen_w = win.size[0] / win.size[1]
_TIMER_W, _TIMER_H = 0.14, 0.060
_TIMER_RIGHT = _screen_w / 2 - 0.035
_TIMER_X = _TIMER_RIGHT - _TIMER_W / 2
_TIMER_Y = 0.455
timer_panel = visual.Rect(
    win, width=_TIMER_W, height=_TIMER_H, pos=(_TIMER_X, _TIMER_Y),
    fillColor="#111B2E", lineColor=BREATH_COLOR, lineWidth=1.2,
    colorSpace="hex"
)
phase_timer = visual.TextStim(
    win, text="0.0", height=0.034, pos=(_TIMER_X, _TIMER_Y),
    color="#FFFFFF", colorSpace="hex", bold=True,
    alignText="center", anchorHoriz="center", anchorVert="center"
)

def draw_countdown(clock, duration_s, phase_name=None):
    """Draw a high-contrast numeric-only countdown in the upper-right corner."""
    remaining = max(0.0, duration_s - clock.getTime())
    phase_timer.text = f"{remaining:.1f}"
    timer_panel.draw()
    phase_timer.draw()
focus_halo = visual.Circle(
    win, radius=0.16, edges=96, fillColor=None, lineColor=FOCUS_COLOR,
    colorSpace="hex", lineWidth=3, opacity=0.6,
)
breath_circle = visual.Circle(
    win, radius=0.1, edges=128, fillColor=BREATH_COLOR, lineColor=None,
    colorSpace="hex", opacity=0.85,
)
ready_ring = visual.Circle(
    win, radius=0.25, edges=128, fillColor=None, lineColor=READY_COLOR,
    colorSpace="hex", lineWidth=6,
)

def rounded_rect(w, h, r, n=10):
    """Vertices of a rounded rectangle centred on (0, 0)."""
    pts = []
    corners = [(w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90),
               (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)]
    for cx, cy, a0 in corners:
        for i in range(n + 1):
            a = np.radians(a0 + 90.0 * i / n)
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return pts


class TrafficLight:
    """Three-lamp traffic light. draw('red' | 'amber' | 'green', glow=0..1)."""

    LAMPS = [  # name, lit colour, dim colour, vertical offset (height units at scale 1)
        ("red", "#FF496C", "#482039", 0.19),
        ("amber", "#FFC857", "#514125", 0.0),
        ("green", "#35F2A3", "#17443D", -0.19),
    ]

    def __init__(self, win, pos=(0.0, 0.0), scale=1.0):
        self.scale = scale
        self.pos = pos
        self.radius = 0.075 * scale
        self.body = visual.ShapeStim(
            win, vertices=rounded_rect(0.22 * scale, 0.60 * scale, 0.06 * scale), pos=pos,
            closeShape=True, fillColor="#172236", lineColor="#33435B",
            lineWidth=max(2, 5 * scale), colorSpace="hex",
        )
        self.lamp, self.glow, self.shine, self.rings = {}, {}, {}, {}
        for name, lit, dim, off in self.LAMPS:
            lp = (pos[0], pos[1] + off * scale)
            self.lamp[name] = visual.Circle(win, radius=self.radius, edges=96, pos=lp,
                                            fillColor=dim, lineColor=None, colorSpace="hex")
            self.glow[name] = visual.Circle(win, radius=self.radius * 2.0, edges=96, pos=lp,
                                            fillColor=lit, lineColor=None, colorSpace="hex",
                                            opacity=0.20)
            # A soft expanding outline creates a polished pulse without flashing.
            self.rings[name] = visual.Circle(
                win, radius=self.radius * 1.5, edges=96, pos=lp, fillColor=None,
                lineColor=lit, colorSpace="hex", lineWidth=max(1.2, 2.0 * scale), opacity=0.2)
            self.shine[name] = visual.Circle(
                win, radius=self.radius * 0.28, edges=32, colorSpace="hex",
                pos=(lp[0] - self.radius * 0.32, lp[1] + self.radius * 0.34),
                fillColor="#FFFFFF", lineColor=None, opacity=0.35)

    def lamp_pos(self, name):
        return self.lamp[name].pos

    def draw(self, state, glow=1.0):
        self.body.draw()
        for name, lit, dim, _ in self.LAMPS:
            lamp = self.lamp[name]
            if name == state:
                # glow is driven by a smooth cosine pulse in the phase loop.
                pulse = max(0.0, min(1.0, float(glow)))
                self.rings[name].radius = self.radius * (1.45 + 0.75 * pulse)
                self.rings[name].opacity = 0.08 + 0.24 * (1.0 - pulse)
                self.rings[name].draw()
                self.glow[name].radius = self.radius * (1.8 + 1.1 * pulse)
                self.glow[name].opacity = 0.10 + 0.24 * pulse
                self.glow[name].draw()
                lamp.fillColor = lit
                lamp.draw()
                self.shine[name].draw()
            else:
                lamp.fillColor = dim
                lamp.draw()


_screen_w = win.size[0] / win.size[1]
big_light = TrafficLight(win, pos=(0.0, 0.035), scale=1.42)
small_light = TrafficLight(win, pos=(_screen_w / 2 - 0.075, 0.5 - 0.12), scale=0.28)
light_label = visual.TextStim(win, text="", height=0.047, pos=(0.0, -0.37),
                              color=TEXT_COLOR, colorSpace="hex", bold=True)

# Sounds (soft "get ready" tone, slightly higher cue beep)
try:
    ready_tone = sound.Sound(value=440, secs=0.2, volume=0.25)
    cue_beep = sound.Sound(value=880, secs=0.2, volume=0.35)
except Exception as exc:
    print(f"[WARN] Sound backend problem ({exc}); running without tones.")
    ready_tone = cue_beep = None


# ---------- helpers ----------
event_history = []

def mark(name, block=0, trial=0, code=None, task=""):
    """Send an event marker and log its local presentation timestamp."""
    if code is None:
        code = CODES[name]
    t = global_clock.getTime()
    lsl_sent = outlet is not None
    if outlet is not None:
        outlet.push_sample([code])
    log_writer.writerow([f"{t:.6f}", block, trial, task, name, code])
    log_file.flush()
    event_history.append({
        "time_s": t, "block": block, "trial": trial, "task": task,
        "event": name, "code": code, "lsl_sent": lsl_sent
    })


def record_phase_timing(block, trial, task, phase, target_s, start_t, end_t, frames):
    """Record observed phase duration and rough refresh-frame consistency.

    This checks software/display timing, not the physical EEG amplifier latency.
    """
    measured = max(0.0, end_t - start_t)
    duration_error_ms = (measured - target_s) * 1000.0
    expected_frames = int(round(target_s * frame_rate))
    frame_error = frames - expected_frames
    # A 2-frame/40-ms tolerance is a practical software flag, not a clinical criterion.
    status = "CHECK" if abs(duration_error_ms) > max(40.0, 2 * 1000.0 / frame_rate) else "OK"
    row = {
        "block": block, "trial": trial, "task": task, "phase": phase,
        "target_s": target_s, "measured_s": measured,
        "duration_error_ms": duration_error_ms, "frames": frames,
        "expected_frames": expected_frames, "frame_error": frame_error,
        "status": status
    }
    phase_metrics.append(row)
    timing_writer.writerow([
        block, trial, task, phase, f"{target_s:.4f}", f"{measured:.6f}",
        f"{duration_error_ms:.2f}", frames, expected_frames, frame_error, status
    ])
    timing_file.flush()
    return row


def dashboard_text(block=None):
    """Create a researcher-facing status summary for block breaks and console."""
    recent = [m for m in phase_metrics if block is None or m["block"] == block]
    checked = sum(1 for m in recent if m["status"] == "CHECK")
    mean_abs_error = (
        sum(abs(m["duration_error_ms"]) for m in recent) / len(recent)
        if recent else 0.0
    )
    lsl_status = "CONNECTED (markers sent)" if outlet is not None else "CSV ONLY (LSL unavailable)"
    return (
        f"RESEARCHER DASHBOARD\n\n"
        f"Completed trials: {completed_trials}/{total_trials_planned}\n"
        f"Block: {block if block is not None else '-'} of {n_blocks}\\n"
        f"Display refresh: {frame_rate:.1f} Hz  (~{1000.0/frame_rate:.2f} ms/frame)\n"
        f"Marker output: {lsl_status}\n"
        f"Timing samples: {len(recent)}  |  flagged: {checked}\n"
        f"Mean absolute phase-duration error: {mean_abs_error:.1f} ms\n"
        f"Maximum absolute timing error: {max((abs(m['duration_error_ms']) for m in recent), default=0.0):.1f} ms\n"
        f"Skipped phases: {sum(1 for ev in event_history if ev.get('event') == 'phase_skipped')}\n"
        f"Event records: {len(event_history)}\n\n"
        f"Timing flags are software checks only. Verify EEG alignment with the acquisition system."
    )


def print_dashboard(block=None):
    print("\n" + "=" * 58)
    print(dashboard_text(block))
    print(f"Event log: {log_path}")
    print(f"Timing log: {timing_path}")
    print("=" * 58 + "\\n")


def shutdown():
    try:
        if log_file is not None:
            log_file.close()
        if timing_file is not None:
            timing_file.close()
        win.close()
    except Exception:
        pass
    core.quit()
    sys.exit()


def check_abort():
    if "escape" in event.getKeys(keyList=["escape"]):
        mark("abort")
        shutdown()


def reset_phase_skip_input():
    """Clear stale key/click input at the start of each timed phase."""
    global _skip_mouse_was_down
    event.clearEvents(eventType="keyboard")
    kb.clearEvents()
    _skip_mouse_was_down = bool(skip_mouse.getPressed()[0])


def draw_skip_hint():
    """Keep the skip instruction visible without obscuring the movement."""
    skip_hint.draw()


def phase_skip_requested(block=0, trial=0, task="", phase=""):
    """Return True on SPACE or a fresh left mouse click; ESC remains an abort."""
    global _skip_mouse_was_down
    check_abort()
    keys = [key.name for key in kb.getKeys(keyList=["space", "escape"], waitRelease=False)]
    if "escape" in keys:
        mark("abort", block, trial, task=task)
        shutdown()
    mouse_down = bool(skip_mouse.getPressed()[0])
    clicked = mouse_down and not _skip_mouse_was_down
    _skip_mouse_was_down = mouse_down
    if "space" in keys or clicked:
        mark("phase_skipped", block, trial, code=CODES["phase_skipped"],
             task=f"{task}:{phase}" if phase else task)
        return True
    return False


def show_message(text, wait_key=True, secs=None):
    """Show an instruction screen and reliably wait for SPACE or a mouse click."""
    message.text = text
    if wait_key:
        # Do not use event.waitKeys here: continuously flipping the window keeps
        # PsychoPy's event queue responsive on systems where the window can stall.
        event.clearEvents(eventType="keyboard")
        kb.clearEvents()
        try:
            mouse = skip_mouse
            mouse_was_down = bool(mouse.getPressed()[0])
        except Exception:
            mouse = None
            mouse_was_down = False
        while True:
            message.draw()
            win.flip()
            keys = [key.name for key in kb.getKeys(keyList=["space", "escape"], waitRelease=False)]
            if "escape" in keys:
                mark("abort")
                shutdown()
            mouse_down = bool(mouse.getPressed()[0]) if mouse is not None else False
            clicked = mouse_down and not mouse_was_down
            mouse_was_down = mouse_down
            if "space" in keys or clicked:
                # Prevent the same press from immediately skipping the next phase.
                event.clearEvents(eventType="keyboard")
                kb.clearEvents()
                return
    elif secs:
        message.draw()
        win.flip()
        core.wait(secs)
    else:
        message.draw()
        win.flip()


def draw_researcher_dashboard(block, remaining_s=None, final=False):
    """Draw a compact, high-contrast researcher dashboard between blocks."""
    screen_w = win.size[0] / win.size[1]
    recent = [m for m in phase_metrics if m["block"] == block]
    all_checks = sum(1 for m in phase_metrics if m["status"] == "CHECK")
    block_checks = sum(1 for m in recent if m["status"] == "CHECK")
    mean_error = (sum(abs(m["duration_error_ms"]) for m in recent) / len(recent)) if recent else 0.0
    max_error = max((abs(m["duration_error_ms"]) for m in recent), default=0.0)
    skipped_phases = sum(1 for ev in event_history if ev.get("event") == "phase_skipped")
    marker_ok = outlet is not None
    progress = completed_trials / max(total_trials_planned, 1)
    completion_pct = 100.0 * completed_trials / max(total_trials_planned, 1)
    session_elapsed = global_clock.getTime() if "global_clock" in globals() else 0.0
    expected_markers = sum(1 for ev in event_history if ev.get("event") in ("observation_start", "observation_end", "ready_start", "rest_start", "recovery_start"))

    # Header
    visual.TextStim(win, text="RESEARCHER DASHBOARD", height=0.045,
                    pos=(0, 0.435), color=TEXT_COLOR, colorSpace="hex", bold=True).draw()
    visual.TextStim(win, text=f"Block {block}/{n_blocks}",
                    height=0.023, pos=(0, 0.385), color=MUTED_TEXT,
                    colorSpace="hex").draw()

    # KPI cards
    cards = [
        (-0.39, 0.205, "TRIAL PROGRESS", f"{completed_trials} / {total_trials_planned}", BREATH_COLOR),
        (0.39, 0.205, "EEG MARKERS", "LSL CONNECTED" if marker_ok else "CSV ONLY", "#42E8A5" if marker_ok else "#FFB454"),
        (-0.39, -0.035, "TIMING CHECKS", f"{block_checks} flagged this block", "#FF6B7A" if block_checks else "#42E8A5"),
        (0.39, -0.035, "MEAN ABS. ERROR", f"{mean_error:.1f} ms", TEXT_COLOR),
    ]
    for x, y, label, value, accent in cards:
        panel = visual.Rect(win, width=0.72, height=0.19, pos=(x, y),
                            fillColor=PANEL_COLOR, lineColor=CARD_LINE,
                            colorSpace="hex", lineWidth=1.5)
        panel.draw()
        visual.TextStim(win, text=label, height=0.018, pos=(x, y + 0.045),
                        color=MUTED_TEXT, colorSpace="hex", bold=True).draw()
        visual.TextStim(win, text=value, height=0.027, pos=(x, y - 0.025),
                        color=accent, colorSpace="hex", bold=True, wrapWidth=0.66).draw()

    # Overall progress bar
    bar_y = -0.18
    visual.Rect(win, width=min(1.48, screen_w - 0.25), height=0.018, pos=(0, bar_y),
                fillColor=CARD_OFF, lineColor=CARD_LINE, colorSpace="hex").draw()
    bar_w = min(1.48, screen_w - 0.25) * min(max(progress, 0.0), 1.0)
    if bar_w > 0:
        visual.Rect(win, width=bar_w, height=0.018,
                    pos=(-min(1.48, screen_w - 0.25)/2 + bar_w/2, bar_y),
                    fillColor=BREATH_COLOR, lineColor=BREATH_COLOR,
                    colorSpace="hex").draw()
    visual.TextStim(win, text=f"Overall session completion  •  {progress*100:.0f}%",
                    height=0.019, pos=(0, -0.215), color=MUTED_TEXT,
                    colorSpace="hex").draw()

    # Per-task completed trial counts (based on the event/trial loop progress).
    task_lines = []
    for task in selected_tasks:
        count = sum(1 for ev in event_history if ev.get("task") == task["key"] and ev.get("event") == "recovery_start")
        task_lines.append(f"{task['label']}: {count} completed")
    task_text = "   •   ".join(task_lines) if task_lines else "No selected tasks"
    visual.TextStim(win, text=task_text, height=0.018, pos=(0, -0.275),
                    color=TEXT_COLOR, colorSpace="hex", wrapWidth=screen_w - 0.18).draw()

    # Additional session-quality line: max timing error, skipped phases, and elapsed time.
    quality_line = (f"Max timing error: {max_error:.1f} ms   •   Skipped phases: {skipped_phases}"
                    f"   •   Elapsed: {session_elapsed/60:.1f} min   •   Complete: {completion_pct:.0f}%")
    visual.TextStim(win, text=quality_line, height=0.017, pos=(0, -0.335),
                    color=TEXT_COLOR, colorSpace="hex", wrapWidth=screen_w - 0.16).draw()
    note = (f"Timing flags: {all_checks} total   •   Event records: {len(event_history)}"
            "   •   Software timing only; verify EEG alignment separately.")
    visual.TextStim(win, text=note, height=0.014, pos=(0, -0.365),
                    color=MUTED_TEXT, colorSpace="hex", wrapWidth=screen_w - 0.2).draw()
    if final:
        footer = "SESSION COMPLETE  •  Press SPACE to close dashboard  •  ESC to abort"
    elif remaining_s is not None:
        footer = f"Next block in {remaining_s} s   •   SPACE = continue now   •   ESC = stop"
    else:
        footer = "SPACE = continue   •   ESC = stop"
    visual.TextStim(win, text=footer, height=0.022, pos=(0, -0.425),
                    color=BREATH_COLOR, colorSpace="hex", bold=True).draw()


def block_break(duration_s, block):
    """Inter-block break with a calm breathing halo and visible countdown."""
    clk = core.Clock()
    reset_phase_skip_input()
    while clk.getTime() < duration_s:
        elapsed = clk.getTime()
        pulse = 0.5 - 0.5 * np.cos(2 * np.pi * elapsed / 4.0)
        fixation_halo.radius = 0.11 + 0.035 * pulse
        fixation_halo.opacity = 0.16 + 0.22 * (1.0 - pulse)
        fixation_halo.draw()
        fixation.draw()
        draw_countdown(clk, duration_s, "BLOCK BREAK")
        win.flip()
        if phase_skip_requested(block, 0, "", "block_break"):
            break
        core.wait(0.01)


def final_researcher_dashboard(block):
    """Leave the final dashboard on screen so the researcher can review it."""
    while True:
        draw_researcher_dashboard(block, final=True)
        win.flip()
        keys = [key.name for key in kb.getKeys(keyList=["space", "escape"], waitRelease=False)]
        if "space" in keys:
            break
        if "escape" in keys:
            mark("abort", block, 0)
            shutdown()
        core.wait(0.05)


# ---------- video loading ----------
def read_raw_frames(path, max_width=1280):
    """Read all frames (BGR uint8, resized only if wider than max_width). Colours are untouched."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if w > max_width:
            scale = max_width / w
            frame = cv2.resize(frame, (max_width, int(h * scale)),
                               interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"Video has no frames: {path}")
    return frames, fps


def to_texture(bgr):
    """BGR uint8 frame -> upright 8-bit RGB PIL image.
    PsychoPy loads these exactly like picture files (no float conversion, no flipping)."""
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def fit_size(vw, vh):
    """Size (height units) that fits the clip on screen, keeping its shape."""
    screen_aspect = win.size[0] / win.size[1]
    vid_aspect = vw / vh
    fit = min(1.0, screen_aspect / vid_aspect)
    return (vid_aspect * fit, 1.0 * fit)


# ---------- graphical task-selection screen ----------
CARD_OFF = "#111B2E"
CARD_ON = "#203B55"
CARD_LINE = "#33465F"
CARD_HOVER = "#42E8C5"
MUTED_TEXT = "#A7B5CC"
PANEL_COLOR = "#151F35"


def get_thumbnail(path, width=640):
    """One representative frame of a clip (middle frame) as a PsychoPy texture."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    h, w = frame.shape[:2]
    if w > width:
        frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    return to_texture(frame)


def select_tasks_screen():
    """Cards with a preview for each task. Click (or press 1, 2, 3...) to select,
    then click START or press ENTER. Returns the chosen tasks in TASKS order."""
    screen_w = win.size[0] / win.size[1]          # width in height units
    n = len(available_tasks)
    gap = 0.05
    card_w = min(0.5, (screen_w - 0.16 - gap * (n - 1)) / n)
    sc = card_w / 0.5                              # scale for everything inside a card
    card_h = 0.60 * sc
    cy = 0.02

    header = visual.TextStim(win, text="Choose the task(s) for this session", height=0.055,
                             pos=(0, 0.435), color=TEXT_COLOR, colorSpace="hex", bold=True)
    sub = visual.TextStim(
        win,
        text=(f"{n_blocks} blocks  |  {trials_per_task} trials per task per block\n"
              "Choose movement tasks first. Experiment settings come next."),
        height=0.024, pos=(0, 0.37), color=MUTED_TEXT, colorSpace="hex", wrapWidth=1.6,
    )
    summary = visual.TextStim(win, text="", height=0.026, pos=(0, -0.345),
                              color=TEXT_COLOR, colorSpace="hex", wrapWidth=1.6)
    button = visual.Rect(win, width=0.56, height=0.08, pos=(0, -0.43), colorSpace="hex",
                         fillColor=BREATH_COLOR, lineColor=None)
    button_txt = visual.TextStim(win, text="CONTINUE TO SETTINGS  (Enter)", height=0.028,
                                 pos=(0, -0.43), colorSpace="hex", color="#101827", bold=True)

    cards = []
    for i, task in enumerate(available_tasks):
        cx = (i - (n - 1) / 2) * (card_w + gap)
        card = {"task": task, "selected": bool(task["default"]), "cx": cx}
        card["rect"] = visual.Rect(win, width=card_w, height=card_h, pos=(cx, cy),
                                   colorSpace="hex", fillColor=CARD_OFF, lineColor=CARD_LINE,
                                   lineWidth=2)
        thumb_pos = (cx, cy + 0.12 * sc)
        max_w, max_h = 0.42 * sc, 0.24 * sc
        tex = get_thumbnail(task["video"]) if task["video"] else None
        if tex is not None:
            aspect = tex.size[0] / tex.size[1]
            tw = max_w
            th = tw / aspect
            if th > max_h:
                th = max_h
                tw = th * aspect
            card["thumb"] = visual.ImageStim(win, image=tex, pos=thumb_pos, size=(tw, th))
            card["panel"] = None
            card["plus"] = None
        else:   # no-animation task: draw a placeholder panel with a cross
            card["thumb"] = None
            card["panel"] = visual.Rect(win, width=max_w, height=max_h, pos=thumb_pos,
                                        colorSpace="hex", fillColor=PANEL_COLOR, lineColor=None)
            card["plus"] = visual.TextStim(win, text="+", height=0.10 * sc, pos=thumb_pos,
                                           colorSpace="hex", color=MUTED_TEXT)
        card["title"] = visual.TextStim(win, text=task["label"], height=0.030 * sc,
                                        pos=(cx, cy - 0.09 * sc), colorSpace="hex",
                                        color=TEXT_COLOR, wrapWidth=0.44 * sc, bold=True)
        card["desc"] = visual.TextStim(win, text=task.get("desc", ""), height=0.022 * sc,
                                       pos=(cx, cy - 0.18 * sc), colorSpace="hex",
                                       color=MUTED_TEXT, wrapWidth=0.42 * sc)
        card["tag"] = visual.TextStim(win, text=f"marker {task['code']}", height=0.018 * sc,
                                      pos=(cx, cy - 0.26 * sc), colorSpace="hex",
                                      color=MUTED_TEXT)
        card["num"] = visual.TextStim(win, text=str(i + 1), height=0.026 * sc,
                                      pos=(cx - card_w / 2 + 0.04 * sc, cy + card_h / 2 - 0.04 * sc),
                                      colorSpace="hex", color=MUTED_TEXT, bold=True)
        box_pos = (cx + card_w / 2 - 0.045 * sc, cy + card_h / 2 - 0.045 * sc)
        card["box"] = visual.Circle(win, radius=0.026 * sc, edges=64, pos=box_pos,
                                    colorSpace="hex", fillColor=None, lineColor=CARD_HOVER,
                                    lineWidth=2)
        k = 0.012 * sc
        card["tick"] = visual.ShapeStim(
            win, vertices=[(-k, 0.0), (-0.25 * k, -0.9 * k), (1.3 * k, 1.1 * k)],
            closeShape=False, pos=box_pos, lineWidth=4, lineColor="#1B2631",
            colorSpace="hex", fillColor=None,
        )
        cards.append(card)

    trial_s = REST_START_S + READY_S + OBSERVE_S + sum(REST_END_RANGE_S) / 2
    mouse = event.Mouse(win=win)
    win.mouseVisible = True
    event.clearEvents()
    was_pressed = False

    while True:
        chosen = [c for c in cards if c["selected"]]
        any_sel = len(chosen) > 0

        # ---- draw ----
        header.draw()
        sub.draw()
        for c in cards:
            sel = c["selected"]
            hover = c["rect"].contains(mouse)
            c["rect"].fillColor = CARD_ON if sel else CARD_OFF
            c["rect"].lineColor = READY_COLOR if sel else (CARD_HOVER if hover else CARD_LINE)
            c["rect"].lineWidth = 4 if sel else 2
            c["rect"].draw()
            if c["thumb"] is not None:
                c["thumb"].opacity = 1.0 if sel else 0.55
                c["thumb"].draw()
            else:
                c["panel"].draw()
                c["plus"].color = TEXT_COLOR if sel else MUTED_TEXT
                c["plus"].draw()
            c["title"].draw()
            c["desc"].draw()
            c["tag"].draw()
            c["num"].draw()
            c["box"].fillColor = BREATH_COLOR if sel else None
            c["box"].lineColor = BREATH_COLOR if sel else CARD_HOVER
            c["box"].draw()
            if sel:
                c["tick"].draw()

        if any_sel:
            per_block = len(chosen) * trials_per_task
            block_min = per_block * trial_s / 60.0
            total_min = (block_min * n_blocks
                         + (n_blocks - 1) * BLOCK_BREAK_MIN_S / 60.0
                         )
            summary.text = (f"{len(chosen)} task(s)  |  {per_block} trials per block  |  "
                            f"about {block_min:.0f} min per block  |  "
                            f"about {total_min:.0f} min in total")
        else:
            summary.text = "Select at least one task"
        summary.draw()

        btn_hover = any_sel and button.contains(mouse)
        button.fillColor = ("#8AF2D7" if btn_hover else BREATH_COLOR) if any_sel else "#344258"
        button_txt.color = "#101827" if any_sel else "#A8B5C8"
        button.draw()
        button_txt.draw()
        win.flip()

        # ---- input ----
        pressed = mouse.getPressed()[0]
        if pressed and not was_pressed:
            if any_sel and button.contains(mouse):
                break
            for c in cards:
                if c["rect"].contains(mouse):
                    c["selected"] = not c["selected"]
        was_pressed = pressed

        for key in event.getKeys():
            if key == "escape":
                shutdown()
            elif key in ("return", "enter", "num_enter") and any_sel:
                win.mouseVisible = False
                return [c["task"] for c in cards if c["selected"]]
            elif key.isdigit() and 1 <= int(key) <= n:
                cards[int(key) - 1]["selected"] = not cards[int(key) - 1]["selected"]

    win.mouseVisible = False
    return [c["task"] for c in cards if c["selected"]]


# Restart configuration is passed in the command line, not written to disk.
_restart_payload = None
for _arg in sys.argv:
    if _arg.startswith("--restart-config="):
        try:
            _restart_payload = json.loads(base64.urlsafe_b64decode(_arg.split("=", 1)[1].encode()).decode())
        except Exception:
            _restart_payload = None
            print("[WARNING] Restart settings could not be read; opening setup normally.")

selected_tasks = None
if _restart_payload and _restart_payload.get("task_keys"):
    _saved_keys = set(_restart_payload["task_keys"])
    selected_tasks = [t for t in available_tasks if t["key"] in _saved_keys]
if not selected_tasks:
    selected_tasks = select_tasks_screen()

# Close the fullscreen experiment window before opening native settings dialogs.
# This prevents PsychoPy's fullscreen window from being minimized/resized behind
# the small Windows dialog and leaves the experiment window to be created cleanly
# at the original fullscreen size after configuration is complete.
win.close()

# ---------- simplified one-page experiment setup ----------
# No settings are saved to disk. Restart reuses this session's values in memory
# via a temporary command-line payload; Main Menu starts with fresh defaults.
setup_info = {
    "Blocks": DEFAULT_BLOCKS,
    "Trials per task per block": DEFAULT_TRIALS_PER_TASK_PER_BLOCK,
    "Initial rest (sec)": REST_START_S,
    "Ready screen (sec)": READY_S,
    "Recovery rest min (sec)": REST_END_RANGE_S[0],
    "Recovery rest max (sec)": REST_END_RANGE_S[1],
    "Block break (sec)": BLOCK_BREAK_MIN_S,
}
if _restart_payload and isinstance(_restart_payload.get("settings"), dict):
    for _key in setup_info:
        if _key in _restart_payload["settings"]:
            setup_info[_key] = _restart_payload["settings"][_key]

setup_order = [
    "Blocks", "Trials per task per block",
    "Initial rest (sec)", "Ready screen (sec)", "Recovery rest min (sec)",
    "Recovery rest max (sec)", "Block break (sec)",
]
if not _restart_payload:
    setup_dlg = gui.DlgFromDict(
        setup_info,
        title="Experiment Setup — review defaults, then click OK",
        order=setup_order,
    )
    if not setup_dlg.OK:
        core.quit()
        sys.exit()

n_blocks = int(float(setup_info["Blocks"]))
trials_per_task = int(float(setup_info["Trials per task per block"]))
REST_START_S = float(setup_info["Initial rest (sec)"])
READY_S = float(setup_info["Ready screen (sec)"])
REST_END_RANGE_S = (
    float(setup_info["Recovery rest min (sec)"]),
    float(setup_info["Recovery rest max (sec)"]),
)
BLOCK_BREAK_MIN_S = int(float(setup_info["Block break (sec)"]))

if n_blocks < 1 or trials_per_task < 1:
    raise ValueError("Blocks and trials per task must be at least 1.")
if min(REST_START_S, READY_S, *REST_END_RANGE_S) < 0:
    raise ValueError("Phase durations cannot be negative.")
if REST_END_RANGE_S[1] < REST_END_RANGE_S[0]:
    raise ValueError("Recovery rest max must be >= min.")
if BLOCK_BREAK_MIN_S < 0:
    raise ValueError("Block break duration cannot be negative.")

# Recreate the experiment window only after all native dialogs have closed.
# This restores the requested full-screen size and rebuilds every stimulus tied
# to the old window handle.
win = visual.Window(
    fullscr=FULLSCREEN,
    screen=SCREEN_INDEX,
    color=BG_COLOR,
    colorSpace="hex",
    units="height",
    allowGUI=False,
    waitBlanking=True,
)
win.mouseVisible = False
frame_rate = win.getActualFrameRate() or 60.0
print(f"Measured refresh rate: {frame_rate:.1f} Hz")
global_clock = core.Clock()

# IMPORTANT: the native setup dialogs force the experiment window to be
# recreated. Rebind keyboard/mouse input and rebuild the skip hint against
# this final window; handlers created for the earlier window can stop working.
kb = keyboard.Keyboard()
skip_mouse = event.Mouse(win=win)
_skip_mouse_was_down = False
skip_hint = visual.TextStim(
    win, text="SPACE or CLICK ANYWHERE TO SKIP PHASE   •   ESC TO ABORT",
    height=0.017, pos=(0, -0.475), color=MUTED_TEXT, colorSpace="hex",
    bold=True, alignText="center"
)

fixation = visual.TextStim(win, text="+", height=0.16, color="#FFFFFF", colorSpace="hex", bold=True)
fixation_halo = visual.Circle(
    win, radius=0.12, edges=96, pos=(0, 0), fillColor=None,
    lineColor="#8BB8FF", colorSpace="hex", lineWidth=2.0, opacity=0.35)
message = visual.TextStim(
    win, text="", height=0.04, color=TEXT_COLOR, colorSpace="hex", wrapWidth=1.5
)
phase_prompt = visual.TextStim(
    win, text="", height=0.038, pos=(0, -0.42),
    color=TEXT_COLOR, colorSpace="hex", wrapWidth=1.6, bold=True
)
# Rebuild the same compact upper-right countdown after recreating the window.
_screen_w = win.size[0] / win.size[1]
_TIMER_W, _TIMER_H = 0.14, 0.060
_TIMER_RIGHT = _screen_w / 2 - 0.035
_TIMER_X = _TIMER_RIGHT - _TIMER_W / 2
_TIMER_Y = 0.455
timer_panel = visual.Rect(
    win, width=_TIMER_W, height=_TIMER_H, pos=(_TIMER_X, _TIMER_Y),
    fillColor="#111B2E", lineColor=BREATH_COLOR, lineWidth=1.2,
    colorSpace="hex"
)
phase_timer = visual.TextStim(
    win, text="0.0", height=0.034, pos=(_TIMER_X, _TIMER_Y),
    color="#FFFFFF", colorSpace="hex", bold=True,
    alignText="center", anchorHoriz="center", anchorVert="center"
)
focus_halo = visual.Circle(
    win, radius=0.16, edges=96, fillColor=None, lineColor=FOCUS_COLOR,
    colorSpace="hex", lineWidth=3, opacity=0.6,
)
breath_circle = visual.Circle(
    win, radius=0.1, edges=128, fillColor=BREATH_COLOR, lineColor=None,
    colorSpace="hex", opacity=0.85,
)
ready_ring = visual.Circle(
    win, radius=0.25, edges=128, fillColor=None, lineColor=READY_COLOR,
    colorSpace="hex", lineWidth=6,
)
_screen_w = win.size[0] / win.size[1]
big_light = TrafficLight(win, pos=(0.0, 0.035), scale=1.42)
small_light = TrafficLight(win, pos=(_screen_w / 2 - 0.075, 0.5 - 0.12), scale=0.28)
light_label = visual.TextStim(win, text="", height=0.047, pos=(0.0, -0.37),
                              color=TEXT_COLOR, colorSpace="hex", bold=True)

# Create event and timing CSV files automatically after setup is confirmed.
# Store logs in a writable per-user folder (important when installed under Program Files).
APP_DATA_DIR = os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
    "MotivaSCI", "data"
)
os.makedirs(APP_DATA_DIR, exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path = os.path.join(APP_DATA_DIR, f"events_{stamp}.csv")
log_file = open(log_path, "w", newline="", encoding="utf-8")
log_writer = csv.writer(log_file)
log_writer.writerow(["time_s", "block", "trial", "task", "event", "code"])

timing_path = os.path.join(
    APP_DATA_DIR, f"timing_{stamp}.csv"
)
timing_file = open(timing_path, "w", newline="", encoding="utf-8")
timing_writer = csv.writer(timing_file)
timing_writer.writerow([
    "block", "trial", "task", "phase", "target_s", "measured_s",
    "duration_error_ms", "frames", "expected_frames", "frame_error",
    "status"
])
phase_metrics = []
completed_trials = 0
total_trials_planned = n_blocks * trials_per_task * len(selected_tasks)
print("Selected tasks:", ", ".join(t["label"] for t in selected_tasks))
print(f"{n_blocks} blocks x {trials_per_task * len(selected_tasks)} trials "
      f"({trials_per_task} per task per block)")
total_trials_planned = n_blocks * trials_per_task * len(selected_tasks)

video_tasks = [t for t in selected_tasks if t["video"] is not None]
raw_media = {}   # task key -> {"frames": [...BGR...], "fps": float}
for task in video_tasks:
    print(f"Loading video for '{task['label']}'...")
    frames, fps = read_raw_frames(task["video"])
    vh, vw = frames[0].shape[:2]
    print(f"  {len(frames)} frames at {fps:.1f} fps ({len(frames) / fps:.2f} s), {vw}x{vh}")
    clip_duration = len(frames) / fps
    print(f"  Video will play for its full original duration: {clip_duration:.2f} s")
    raw_media[task["key"]] = {"frames": frames, "fps": fps, "duration": clip_duration}

media = {}   # task key -> per-task frames, duration, size, and its own ImageStim
movies = {}
for key, item in raw_media.items():
    h, w = item["frames"][0].shape[:2]
    textures = [to_texture(f) for f in item["frames"]]
    size = fit_size(w, h)
    media[key] = {
        "frames": textures,
        "fps": item["fps"],
        "duration": item["duration"],
        "size": size,
    }
    # Keep an independent PsychoPy ImageStim for each selected video. This avoids
    # texture/size state leaking between clips when multiple tasks are selected.
    movies[key] = visual.ImageStim(
        win, image=textures[0], size=size, interpolate=True,
        color=(1, 1, 1), colorSpace="rgb", contrast=1.0,
    )
del raw_media


# ---------- trial phases ----------
def breathing_rest(duration_s, start_event, block=0, trial=0, task=""):
    """Animated initial/recovery rest with a visible phase countdown."""
    code = CODES.get(start_event, CODES["rest_start"])
    mark(start_event, block, trial, code=code, task=task)
    clk = core.Clock()
    reset_phase_skip_input()
    is_recovery = start_event != "rest_start"
    while clk.getTime() < duration_s:
        elapsed = clk.getTime()
        if is_recovery:
            # Smooth pulse; the compact countdown remains at the top of the display.
            pulse = 0.40 + 0.60 * (0.5 - 0.5 * np.cos(2 * np.pi * elapsed / 2.6))
            big_light.draw("red", glow=pulse)
        else:
            # Calm focus animation: the halo expands and fades slowly around the cross.
            pulse = 0.5 - 0.5 * np.cos(2 * np.pi * elapsed / 2.8)
            fixation_halo.radius = 0.105 + 0.045 * pulse
            fixation_halo.opacity = 0.18 + 0.30 * (1.0 - pulse)
            fixation_halo.draw()
            fixation.draw()
        draw_countdown(clk, duration_s, "RECOVERY REST" if is_recovery else "INITIAL REST")
        win.flip()
        if phase_skip_requested(block, trial, task,
                                "recovery_rest" if is_recovery else "initial_rest"):
            break


def get_ready(duration_s, block=0, trial=0, task=""):
    """Animated green traffic light immediately before the movement task."""
    mark("ready_start", block, trial, task=task)
    clk = core.Clock()
    reset_phase_skip_input()
    duration = max(float(duration_s), 0.001)
    while clk.getTime() < duration_s:
        # A slow, smooth pulse communicates readiness without adding text.
        pulse = 0.42 + 0.58 * (0.5 - 0.5 * np.cos(
            2 * np.pi * clk.getTime() / max(duration, 1.4)))
        big_light.draw("green", glow=pulse)
        draw_countdown(clk, duration_s, "GET READY")
        win.flip()
        if phase_skip_requested(block, trial, task, "get_ready"):
            break


def run_task(task, block=0, trial=0):
    """Show the full movement video with a small countdown banner."""
    key = task["key"]
    item = media.get(key)
    observe_s = item["duration"] if item is not None else OBSERVE_S
    clk = core.Clock()
    first_observation_frame = True
    observation_frames = 0
    observation_start_t = None
    last_frame_idx = -1
    movie_stim = movies.get(key)
    reset_phase_skip_input()

    while clk.getTime() < observe_s:
        idx = 0
        if item is not None:
            idx = min(int(clk.getTime() * item["fps"]), len(item["frames"]) - 1)
            # Update the GPU texture only when the source video frame changes.
            if idx != last_frame_idx:
                movie_stim.image = item["frames"][idx]
                last_frame_idx = idx
            movie_stim.draw()
        else:
            fixation.draw()
        draw_countdown(clk, observe_s, "MOVEMENT VIDEO")

        if first_observation_frame:
            win.callOnFlip(mark, "observation_start", block, trial,
                           code=task["code"], task=key)
            first_observation_frame = False
        win.flip()
        if observation_start_t is None:
            observation_start_t = global_clock.getTime()
        observation_frames += 1
        if phase_skip_requested(block, trial, key, "video_observation"):
            break

    observation_end_t = global_clock.getTime()
    win.callOnFlip(mark, "observation_end", block, trial, task=key)
    fixation.draw()
    win.flip()
    record_phase_timing(
        block, trial, key, "observation", observe_s,
        observation_start_t if observation_start_t is not None else observation_end_t,
        observation_end_t, observation_frames
    )


def launch_again(mode):
    """Restart quickly with the current setup, or return to a fresh task menu."""
    if mode == "restart":
        payload = {
            "task_keys": [t["key"] for t in selected_tasks],
            "settings": setup_info,
        }
        encoded = base64.urlsafe_b64encode(
            json.dumps(payload, ensure_ascii=False).encode()
        ).decode()
        mode_args = [f"--restart-config={encoded}"]
    else:
        mode_args = []
    if getattr(sys, "frozen", False):
        command = [sys.executable, *mode_args]
    else:
        command = [sys.executable, os.path.abspath(__file__), *mode_args]
    subprocess.Popen(command, cwd=SCRIPT_DIR)
    shutdown()


def end_session_menu():
    """Show Restart and Main Menu buttons after all trials have finished."""
    screen_w = win.size[0] / win.size[1]
    title = visual.TextStim(
        win, text="SESSION COMPLETE", height=0.060, pos=(0, 0.22),
        color=TEXT_COLOR, colorSpace="hex", bold=True
    )
    subtitle = visual.TextStim(
        win, text="What would you like to do next?",
        height=0.028, pos=(0, 0.10), color=MUTED_TEXT, colorSpace="hex",
        wrapWidth=screen_w - 0.2
    )
    button_y = -0.08
    button_w, button_h = 0.62, 0.11
    restart_rect = visual.Rect(
        win, width=button_w, height=button_h, pos=(0, button_y + 0.11),
        fillColor=BREATH_COLOR, lineColor=BREATH_COLOR, colorSpace="hex"
    )
    restart_text = visual.TextStim(
        win, text="RESTART SAME TASKS", height=0.028, pos=(0, button_y + 0.11),
        color="#101827", colorSpace="hex", bold=True
    )
    menu_rect = visual.Rect(
        win, width=button_w, height=button_h, pos=(0, button_y - 0.04),
        fillColor=PANEL_COLOR, lineColor=CARD_HOVER, colorSpace="hex", lineWidth=2
    )
    menu_text = visual.TextStim(
        win, text="MAIN MENU — CHOOSE TASKS", height=0.026, pos=(0, button_y - 0.04),
        color=TEXT_COLOR, colorSpace="hex", bold=True
    )
    exit_text = visual.TextStim(
        win, text="ESC = EXIT", height=0.020, pos=(0, -0.34),
        color=MUTED_TEXT, colorSpace="hex"
    )
    mouse = event.Mouse(win=win)
    win.mouseVisible = True
    event.clearEvents()
    was_pressed = False
    while True:
        title.draw()
        subtitle.draw()
        restart_rect.draw()
        restart_text.draw()
        menu_rect.draw()
        menu_text.draw()
        exit_text.draw()
        win.flip()
        pressed = mouse.getPressed()[0]
        if pressed and not was_pressed:
            if restart_rect.contains(mouse):
                launch_again("restart")
            elif menu_rect.contains(mouse):
                launch_again("menu")
        was_pressed = pressed
        keys = [key.name for key in kb.getKeys(keyList=["escape"], waitRelease=False)]
        if "escape" in keys:
            shutdown()
        core.wait(0.02)


# ---------- experiment flow ----------
try:
    intro = (
        "Watch each movement video.\n\n"
        "Keep your body still and follow the movement with your attention.\n\n"
        "During rest, relax. A small ring means the next video is approaching.\n\n"
        "Press SPACE to begin."
    )
    show_message(intro)

    trial_counter = 0
    for block in range(1, n_blocks + 1):
        sequence = build_block_sequence(selected_tasks, trials_per_task)
        show_message(
            f"Block {block} of {n_blocks}\n\n"
            f"{len(sequence)} trials\n\nPress SPACE when you are ready to start."
        )
        mark("block_start", block, 0)

        for task in sequence:
            trial_counter += 1
            breathing_rest(REST_START_S, "rest_start", block, trial_counter, task["key"])
            get_ready(READY_S, block, trial_counter, task["key"])
            run_task(task, block, trial_counter)
            rest_end = random.uniform(*REST_END_RANGE_S)
            breathing_rest(rest_end, "recovery_start", block, trial_counter, task["key"])
            completed_trials += 1

        mark("block_end", block, 0)

        if block < n_blocks:
            block_break(BLOCK_BREAK_MIN_S, block)

    end_session_menu()

except Exception:
    traceback.print_exc()
    input("\nAn error occurred (see above). Press Enter to close...")

finally:
    try:
        if log_file is not None:
            log_file.close()
        if timing_file is not None:
            timing_file.close()
        win.close()
    except Exception:
        pass