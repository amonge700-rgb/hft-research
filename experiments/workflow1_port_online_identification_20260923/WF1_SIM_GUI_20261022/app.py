"""Local GUI for the archived WF1 COMSOL-matrix + DAB closed-loop simulation."""
from __future__ import annotations

import hashlib
import json
import locale
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "LAB33_CLOSEDLOOP_4T_20261020"
RUNS = HERE / "runs"
MATLAB = Path(r"F:\Matlab\bin\matlab.exe")
MATRICES = (("LAB30_L56_100KHZ_20261020.csv", 56, "L"),
            ("LAB30_R56_100KHZ_20261020.csv", 56, "R"),
            ("LAB29_CNODE_IW56_20261020.csv", 58, "C"))
MODELS = ("DAB_PowerCircuit.slx", "DualActiveBridgePlant_CurrentCnt.slx", "DAB_DesignSheet.mlx",
          "FullBridge.slx", "GateDriver.slx", "PulseGenerator.slx", "wf1iw_lib.slx",
          "run_closedloop_once.m", "export_closedloop_ports.m")
COMPONENTS = ("coupled_inductor_fullL_56.ssc", "matrix_capacitance_58.ssc")
ARCHIVE = SOURCE / "closedloop_80us_5ns_ports_nodes.csv"


def check_matrix(path: Path, size: int, kind: str) -> dict:
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise ValueError(f"{kind}: 请选择现有 CSV 文件")
    a = np.loadtxt(path, delimiter=",")
    if a.shape != (size, size) or not np.isfinite(a).all():
        raise ValueError(f"{kind}: 需要有限数值的 {size}×{size} 矩阵")
    symmetry_error = np.linalg.norm(a - a.T) / max(np.linalg.norm(a), 1e-300)
    if symmetry_error > 1e-5:
        raise ValueError(f"{kind}: 不对称，残差 {symmetry_error:.3g}")
    minimum = float(np.linalg.eigvalsh((a + a.T) / 2).min())
    if kind in ("L", "R") and minimum <= 0:
        raise ValueError(f"{kind}: 非被动，最小特征值 {minimum:.3g}")
    if kind == "C" and minimum < -1e-10 * max(float(np.linalg.norm(a, 2)), 1e-30):
        raise ValueError(f"C: 非被动，最小特征值 {minimum:.3g}")
    return {"shape": list(a.shape), "relative_symmetry_error": symmetry_error,
            "minimum_eigenvalue_SI": minimum,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_waveform(path: Path) -> np.ndarray:
    a = np.loadtxt(path, delimiter=",")
    if a.ndim != 2 or a.shape[1] != 5 or len(a) < 2:
        raise ValueError("端口 CSV 应有 5 列：t,vp,vs,ip,is")
    if not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError("端口 CSV 有非有限数值或时间不递增")
    return a


def read_terminals(path: Path, port: np.ndarray) -> np.ndarray:
    a = np.loadtxt(path, delimiter=",")
    if a.ndim != 2 or a.shape != port.shape or not np.isfinite(a).all():
        raise ValueError("四端点 CSV 应与端口波形同为 N×5 有限数据")
    if np.max(np.abs(a[:, 0] - port[:, 0])) > 1e-12:
        raise ValueError("四端点与端口的时间轴没有对齐")
    return a


def validate(paths: tuple[Path, Path, Path], stop_us: int, step_ns: int) -> dict:
    if stop_us not in range(10, 81, 10) or step_ns not in (1, 5):
        raise ValueError("仅支持 10–80 µs（整周期）和已试运行的 1/5 ns 步长")
    return {name: check_matrix(path, n, kind)
            for path, (name, n, kind) in zip(paths, MATRICES)}


def prepare_run(paths: tuple[Path, Path, Path], stop_us: int, step_ns: int):
    checks = validate(paths, stop_us, step_ns)
    if not MATLAB.is_file():
        raise FileNotFoundError(f"没有找到 MATLAB：{MATLAB}")
    run = RUNS / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6])
    run.mkdir(parents=True, exist_ok=False)
    for name in MODELS:
        shutil.copy2(SOURCE / name, run / name)
    (run / "+wf1iw").mkdir()
    for name in COMPONENTS:
        shutil.copy2(SOURCE / "+wf1iw" / name, run / "+wf1iw" / name)
    for path, (name, _, _) in zip(paths, MATRICES):
        shutil.copy2(path, run / name)
    mat_name = f"closedloop_{stop_us}us_{step_ns}ns_ports_nodes.mat"
    script = (f"wf1_stop_s={stop_us}e-6;wf1_local_dt={step_ns}e-9;"
              f"wf1_export_nodes=true;run_closedloop_once;"
              f"wf1_input_mat='{mat_name}';export_closedloop_ports")
    command = [str(MATLAB), "-batch", script]
    manifest = {"status": "prepared", "teacher": "IW-only 56-turn C, 100-kHz R/L",
                "switching_frequency_Hz": 100000, "stop_us": stop_us,
                "step_ns": step_ns, "four_terminal_export": True,
                "input_sources": {name: str(path) for path, (name, _, _) in zip(paths, MATRICES)},
                "matrix_checks": checks, "command": command,
                "expected_csv": mat_name.replace(".mat", ".csv")}
    (run / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return run, command, run / manifest["expected_csv"]


def self_test():
    checks = validate(tuple(SOURCE / name for name, _, _ in MATRICES), 80, 5)
    data = read_waveform(ARCHIVE)
    terminals = read_terminals(SOURCE / "closedloop_80us_5ns_ports_nodes_vterm.csv", data)
    assert len(checks) == 3 and data[-1, 0] >= 80e-6 - 1e-12 and MATLAB.is_file()
    print(f"SELF_TEST_OK matrices=3 archived_samples={len(data)} terminals={len(terminals)} matlab={MATLAB}")


def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    root = tk.Tk()
    root.title("WF1 · COMSOL 分布网络 + DAB 联合仿真")
    root.geometry("1250x850")
    events = queue.Queue()
    paths = [tk.StringVar(value=str(SOURCE / name)) for name, _, _ in MATRICES]
    stop_us, step_ns = tk.IntVar(value=80), tk.IntVar(value=5)
    window = tk.StringVar(value="最后周期")
    status = tk.StringVar(value="就绪｜显示归档结果不等于重新仿真")
    stage = tk.StringVar(value="阶段：等待启动")
    state = {"process": None, "running": False, "start": 0.0,
             "waveform": None, "node_csv": None, "run": None, "aborted": False}

    shell = ttk.Frame(root, padding=12)
    shell.pack(fill="both", expand=True)
    ttk.Label(shell, text="WF1｜分布式高频变压器—DAB 联合仿真",
              font=("Microsoft YaHei UI", 17, "bold")).pack(anchor="w")
    ttk.Label(shell, text="这是固定模型的数值闭环，不代表实物三电容已经辨准。",
              foreground="#8a4e00").pack(anchor="w", pady=(3, 10))
    tabs = ttk.Notebook(shell)
    tabs.pack(fill="both", expand=True)
    input_tab, log_tab, plot_tab = (ttk.Frame(tabs, padding=12) for _ in range(3))
    for panel, title in ((input_tab, "① 输入与启动"), (log_tab, "② 仿真过程"), (plot_tab, "③ 波形与结果")):
        tabs.add(panel, text=title)
    ttk.Label(shell, textvariable=status, foreground="#135a80").pack(anchor="w", pady=(8, 0))

    ttk.Label(input_tab, text="正向老师的矩阵 CSV（选择本机文件，原文件不修改）",
              font=("Microsoft YaHei UI", 11, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")
    ttk.Label(input_tab, text="L：56×56，单位 H；R：56×56，单位 Ω；C：58×58，单位 F。默认是实验室 IW-only 导出。\n"
              "可换同定义的矩阵；.mph 不能直接上传，因为源扫、单位和端子映射需要单独审计。",
              justify="left", wraplength=950).grid(row=1, column=0, columnspan=3, sticky="w", pady=10)
    for row, (label, variable) in enumerate(zip(("磁电感 L", "绕组电阻 R", "节点电容 C"), paths), 2):
        ttk.Label(input_tab, text=label).grid(row=row, column=0, sticky="w", pady=6)
        ttk.Entry(input_tab, textvariable=variable, width=95).grid(row=row, column=1, sticky="ew", padx=8)
        def browse(v=variable):
            selected = filedialog.askopenfilename(filetypes=[("CSV matrices", "*.csv")])
            if selected:
                v.set(selected)
        ttk.Button(input_tab, text="选择 CSV", command=browse).grid(row=row, column=2)
    ttk.Separator(input_tab).grid(row=5, column=0, columnspan=3, sticky="ew", pady=14)
    ttk.Label(input_tab, text="直接输入的运行设置", font=("Microsoft YaHei UI", 11, "bold")).grid(row=6, column=0, sticky="w")
    for row, label, variable, values in ((7, "仿真时长（µs）", stop_us, list(range(10, 81, 10))),
                                          (8, "本地后向欧拉步长（ns）", step_ns, [1, 5])):
        ttk.Label(input_tab, text=label).grid(row=row, column=0, sticky="w", pady=8)
        ttk.Combobox(input_tab, textvariable=variable, values=values, width=10,
                     state="readonly").grid(row=row, column=1, sticky="w")
    ttk.Label(input_tab, text="固定工况：100 kHz；沿用已归档桥、驱动和外串电感。母线、相移及器件暂不在界面里随意改变。",
              wraplength=950, foreground="#8a4e00").grid(row=9, column=0, columnspan=3, sticky="w", pady=12)
    buttons = ttk.Frame(input_tab)
    buttons.grid(row=10, column=0, columnspan=3, sticky="w", pady=12)
    input_tab.columnconfigure(1, weight=1)

    ttk.Label(log_tab, text="实时显示 MATLAB 输出；求解器期间可能长时间沉默，界面不虚构进度百分比。",
              wraplength=950).pack(anchor="w")
    progress = ttk.Progressbar(log_tab, mode="indeterminate")
    progress.pack(fill="x", pady=8)
    elapsed = ttk.Label(log_tab, text="未启动")
    elapsed.pack(anchor="w")
    ttk.Label(log_tab, textvariable=stage, foreground="#135a80").pack(anchor="w", pady=(3, 0))
    log = scrolledtext.ScrolledText(log_tab, font=("Consolas", 9), wrap="word")
    log.pack(fill="both", expand=True, pady=8)
    log.insert("end", "输入矩阵 → 独立运行目录 → MATLAB 加载/求解 → 导出 CSV → 绘制波形。\n")
    def append(line):
        log.insert("end", line.rstrip() + "\n")
        log.see("end")

    controls = ttk.Frame(plot_tab)
    controls.pack(fill="x")
    ttk.Label(controls, text="显示范围").pack(side="left")
    ttk.Combobox(controls, textvariable=window, values=["最后周期", "全程"],
                 width=12, state="readonly").pack(side="left", padx=8)
    plot_label = ttk.Label(plot_tab, text="尚未加载波形。可先看已归档结果，或启动新仿真。")
    plot_label.pack(anchor="w", pady=8)
    figure = Figure(figsize=(10, 7), dpi=100)
    axes = figure.subplots(3, 1, sharex=True)
    canvas = FigureCanvasTkAgg(figure, master=plot_tab)
    canvas.get_tk_widget().pack(fill="both", expand=True)

    def draw():
        wave = state["waveform"]
        if wave is None:
            return
        shown = wave[wave[:, 0] >= wave[-1, 0] - 10e-6] if window.get() == "最后周期" else wave
        shown = shown[::max(1, len(shown) // 3000)]
        t = shown[:, 0] * 1e6
        for ax in axes:
            ax.clear()
            ax.grid(alpha=0.25)
        for j, label in ((1, "primary bridge voltage"), (2, "secondary bridge voltage")):
            axes[0].plot(t, shown[:, j], label=label, linewidth=1)
        for j, label in ((3, "primary current"), (4, "secondary current")):
            axes[1].plot(t, shown[:, j], label=label, linewidth=1)
        node_path = state["node_csv"]
        if node_path and node_path.is_file():
            nodes = read_terminals(node_path, wave)
            if nodes.ndim == 2 and nodes.shape[1] == 5:
                if window.get() == "最后周期":
                    nodes = nodes[nodes[:, 0] >= wave[-1, 0] - 10e-6]
                nodes = nodes[::max(1, len(nodes) // 3000)]
                for j, label in enumerate(("p+", "p−", "s+", "s−"), 1):
                    axes[2].plot(nodes[:, 0] * 1e6, nodes[:, j], label=label, linewidth=0.9)
        axes[0].set_ylabel("Bridge voltage (V)")
        axes[1].set_ylabel("Current (A)")
        axes[2].set_ylabel("Terminal voltage (V)")
        axes[2].set_xlabel("Time (µs)")
        for ax in axes:
            ax.legend(loc="upper right", fontsize=8)
        figure.tight_layout()
        canvas.draw_idle()
        plot_label.config(text=f"{len(wave)} 样本；显示{window.get()}。上图为桥电压；下图四端点相对同一参考。原边绕组电压须扣除外串 35 µH 压降。")
    ttk.Button(controls, text="刷新图", command=draw).pack(side="left")

    def load_archive():
        try:
            state["waveform"] = read_waveform(ARCHIVE)
            state["node_csv"] = SOURCE / "closedloop_80us_5ns_ports_nodes_vterm.csv"
            read_terminals(state["node_csv"], state["waveform"])
            draw()
            status.set("显示 2026-10-20 已归档波形；没有重跑")
            tabs.select(plot_tab)
        except Exception as exc:
            messagebox.showerror("归档读取失败", str(exc))

    def worker(run, command, csv_path):
        try:
            with (run / "matlab.log").open("w", encoding="utf-8") as output:
                proc = subprocess.Popen(command, cwd=run, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True,
                                        encoding=locale.getpreferredencoding(False), errors="replace")
                state["process"] = proc
                for line in proc.stdout:
                    output.write(line)
                    output.flush()
                    events.put(("line", line))
                code = proc.wait()
            events.put(("done", run, csv_path, code))
        except Exception as exc:
            events.put(("error", run, str(exc)))
        finally:
            state["process"] = None

    def start():
        if state["running"]:
            return
        try:
            run, command, csv_path = prepare_run(tuple(Path(v.get()) for v in paths),
                                                 stop_us.get(), step_ns.get())
        except Exception as exc:
            messagebox.showerror("输入检查未通过", str(exc))
            return
        state.update(running=True, start=time.monotonic(), run=run, aborted=False)
        start_button.config(state="disabled")
        stop_button.config(state="normal")
        progress.start(12)
        tabs.select(log_tab)
        status.set(f"运行中：{run.name}｜新数据尚未产生")
        stage.set("阶段：MATLAB 启动与模型加载")
        append(f"\nRUN_DIR {run}\n矩阵检查通过，启动 MATLAB……")
        threading.Thread(target=worker, args=(run, command, csv_path), daemon=True).start()

    def settle():
        state["running"] = False
        progress.stop()
        start_button.config(state="normal")
        stop_button.config(state="disabled")

    def finish(run, csv_path, code):
        settle()
        text = (run / "matlab.log").read_text(encoding="utf-8", errors="replace")
        accepted = False
        try:
            if state["aborted"]:
                raise ValueError("用户终止本次运行，结果不验收")
            if ("WF1_CLOSEDLOOP_OK" not in text or "WF1_EXPORT_OK" not in text
                    or "WF1_TERMINAL_CSV_OK" not in text or not csv_path.is_file()):
                raise ValueError("缺少求解/导出成功标记或 CSV；请查看 matlab.log")
            state["waveform"] = read_waveform(csv_path)
            state["node_csv"] = csv_path.with_name(csv_path.stem + "_vterm.csv")
            read_terminals(state["node_csv"], state["waveform"])
            draw()
            accepted = True
            status.set(f"完成：{run.name}｜{len(state['waveform'])} 样本｜MATLAB 退出码 {code}")
            stage.set("阶段：CSV 已核验，波形可查看")
            append(f"GUI_CSV_VALID n={len(state['waveform'])} exit={code} path={csv_path}")
            tabs.select(plot_tab)
        except Exception as exc:
            status.set(f"未通过：{run.name}｜{exc}｜退出码 {code}")
            stage.set("阶段：运行未通过")
            append(f"GUI_RUN_NOT_ACCEPTED {exc} exit={code}")
        manifest_file = run / "manifest.json"
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest.update(status="csv_valid" if accepted else "failed", matlab_exit_code=code,
                        finished_at=datetime.now().isoformat())
        manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def poll():
        try:
            while True:
                item = events.get_nowait()
                if item[0] == "line":
                    append(item[1])
                    for marker, label in (("WF1_LOCAL_SOLVER", "本地求解器已设置"),
                                          ("WF1_CLOSEDLOOP_START", "Simscape 正在积分，等待返回"),
                                          ("WF1_SOLVER_RETURNED", "求解完成，正在读取端口日志"),
                                          ("WF1_NODE_EXPORT", "四端点数据已取出"),
                                          ("WF1_EXPORT_OK", "CSV 已写出，等待进程退出")):
                        if marker in item[1]:
                            stage.set("阶段：" + label)
                elif item[0] == "done":
                    finish(*item[1:])
                else:
                    settle()
                    status.set(f"运行失败：{item[2]}｜目录 {item[1]}")
                    stage.set("阶段：启动或读取失败")
                    append("GUI_ERROR " + item[2])
        except queue.Empty:
            pass
        if state["running"]:
            elapsed.config(text=f"运行中 {time.monotonic() - state['start']:.0f} s；无虚构进度百分比")
        root.after(100, poll)

    def stop():
        proc = state["process"]
        if proc and messagebox.askyesno("确认终止", "只终止本界面启动的 MATLAB；未完成数据不会验收。继续吗？"):
            state["aborted"] = True
            proc.terminate()
            append("USER_ABORT 请求终止本次 MATLAB；日志和运行目录保留。")

    start_button = ttk.Button(buttons, text="开始新仿真", command=start)
    start_button.pack(side="left", padx=(0, 8))
    stop_button = ttk.Button(buttons, text="终止本次 MATLAB", command=stop, state="disabled")
    stop_button.pack(side="left", padx=(0, 8))
    ttk.Button(buttons, text="先看已归档 80 µs 波形（不重跑）", command=load_archive).pack(side="left")
    root.after(100, poll)
    root.mainloop()


if __name__ == "__main__":
    self_test() if "--self-test" in sys.argv else main()
